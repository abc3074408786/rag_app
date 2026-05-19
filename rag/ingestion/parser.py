"""
多格式文档解析器（Ingestion 阶段）。

主要职责：
- 扫描目录并解析多种文件格式为 LangChain Document；
- 对表格类内容尽量保留结构（转换为 Markdown）；
- 对扫描版 PDF / 图片在满足条件时追加 OCR 识别结果；
- 统一补齐 metadata（source/page/content_type 等），便于后续分块、索引与溯源。
"""

from __future__ import annotations # 启用类型提示

from dataclasses import dataclass #导入数据类装饰器
from pathlib import Path # 导入路径对象
import json
import os
import shutil # 导入文件操作模块
import subprocess # 导入子进程模块
import tempfile # 导入临时文件模块

import pandas as pd
from langchain_core.documents import Document

from rag.utils.logger import get_logger # 导入日志记录器
from rag.utils.text import normalize_whitespace, safe_read_text, table_to_markdown # 导入文本处理函数

# 可选依赖：按需导入，缺失时置为 None
try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:  # pragma: no cover
    DocxDocument = None

try:
    from pptx import Presentation
except ImportError:  # pragma: no cover
    Presentation = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


@dataclass
class ParseStats:
    """解析统计信息（用于索引阶段展示扫描/跳过文件数量）。"""
    scanned_files: int
    skipped_files: int


class MultiFormatParser:
    """
    多格式文档解析器。

    输入：目录/文件路径
    输出：Document 列表（包含可追溯来源的 metadata）
    """

    # 支持解析的文件扩展名集合
    SUPPORTED_EXTENSIONS = {
        ".txt",
        ".md",
        ".csv",
        ".json",
        ".jsonl",
        ".html",
        ".htm",
        ".pdf",
        ".doc",
        ".docx",
        ".pptx",
        ".xlsx",
        ".xls",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    }

    def __init__(
        self,
        enable_ocr: bool = True,
        ocr_lang: str = "chi_sim+eng",
        tesseract_cmd: str | None = None,
        tessdata_prefix: str | None = None,
        vl_image_dir: str | Path | None = None,
        vl_image_dpi: int = 200,
    ) -> None:
        self.enable_ocr = enable_ocr
        self.ocr_lang = ocr_lang
        self.logger = get_logger(__name__)
        self.vl_image_dir = Path(vl_image_dir) if vl_image_dir else None
        self.vl_image_dpi = vl_image_dpi

        # 配置 Tesseract 可执行路径
        if enable_ocr and pytesseract is not None and tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        # 设置 Tesseract 语言数据目录
        if enable_ocr and tessdata_prefix:
            os.environ["TESSDATA_PREFIX"] = tessdata_prefix

        # 探测 OCR 是否可用
        self.ocr_available = self._probe_ocr()

    def discover_input_files(self, source_dir: str | Path) -> list[Path]:
        """发现需要参与解析的输入文件。

        若目录下存在 `cleaned_dataset.jsonl`，优先使用该清洗结果作为唯一文本入口，
        避免与同目录 Markdown 文件重复入库。
        """
        root = Path(source_dir).resolve()
        dataset_file = root / "cleaned_dataset.jsonl"
        if dataset_file.is_file():
            return [dataset_file]

        files: list[Path] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if self._should_ignore_path(path):
                continue
            if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue
            files.append(path)
        return files

    def load_directory(self, source_dir: str | Path) -> tuple[list[Document], ParseStats]:
        """扫描目录并解析支持的文件，返回 Document 列表与统计信息。"""
        root = Path(source_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"源目录不存在: {root}")

        documents: list[Document] = []
        input_files = self.discover_input_files(root)
        scanned_files = len(input_files)
        skipped_files = 0

        for path in input_files:
            try:
                parsed = self.parse_file(path, root)
                documents.extend(parsed)
            except Exception as exc:  # pragma: no cover - depends on source files
                skipped_files += 1
                self.logger.warning("无法解析文件 %s: %s", path, exc)

        return documents, ParseStats(scanned_files=scanned_files, skipped_files=skipped_files)

    def parse_file(self, file_path: Path, source_root: Path | None = None) -> list[Document]:
        """按文件后缀分派到对应解析方法。"""
        extension = file_path.suffix.lower()
        source_root = source_root or file_path.parent

        if extension == ".md":
            return self._parse_markdown(file_path, source_root)
        if extension in {".txt", ".html", ".htm"}:
            return self._parse_plain_text(file_path, source_root)
        if extension in {".json", ".jsonl"}:
            return self._parse_structured_dataset(file_path, source_root)
        if extension == ".csv":
            return self._parse_csv(file_path, source_root)
        if extension in {".xlsx", ".xls"}:
            return self._parse_excel(file_path, source_root)
        if extension == ".pdf":
            return self._parse_pdf(file_path, source_root)
        if extension == ".docx":
            return self._parse_docx(file_path, source_root)
        if extension == ".doc":
            return self._parse_doc(file_path, source_root)
        if extension == ".pptx":
            return self._parse_pptx(file_path, source_root)
        if extension in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            return self._parse_image(file_path, source_root)

        return []

    def _should_ignore_path(self, file_path: Path) -> bool:
        """跳过测试目录中的文件，避免误把测试数据当知识库。"""
        return any(part.lower() in {"test", "tests"} for part in file_path.parts)

    def _base_metadata(self, file_path: Path, source_root: Path) -> dict[str, str]:
        """生成文件的基础 metadata（来源、相对路径、文件名、扩展名）。"""
        return {
            "source": str(file_path.resolve()),
            "relative_path": str(file_path.resolve().relative_to(source_root.resolve())),
            "file_name": file_path.name,
            "extension": file_path.suffix.lower(),
        }

    # ---- 纯文本解析 ----

    def _parse_plain_text(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析纯文本文件（txt / html / htm）。"""
        text = safe_read_text(file_path)
        content = normalize_whitespace(text)
        if not content:
            return []

        metadata = self._base_metadata(file_path, source_root)
        metadata["content_type"] = "text"
        metadata["page"] = "1"
        return [Document(page_content=content, metadata=metadata)]

    def _parse_markdown(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 Markdown 文件，保留原始换行和标题结构供分块器使用。"""
        text = safe_read_text(file_path)
        if not text.strip():
            return []

        metadata = self._base_metadata(file_path, source_root)
        metadata["content_type"] = "markdown"
        metadata["page"] = "1"
        return [Document(page_content=text, metadata=metadata)]

    # ---- 结构化 JSON / JSONL 解析 ----

    def _parse_structured_dataset(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析包含 `content` 字段的 JSON / JSONL 记录。"""
        records = self._load_structured_records(file_path)
        docs: list[Document] = []

        for record in records:
            raw_content = str(record.get("content", ""))
            if not raw_content.strip():
                continue

            source_path = self._resolve_record_source_path(record.get("source"), source_root)
            # 根据源文件扩展名判断内容类型，.md 文件走 markdown 分块策略
            ext = source_path.suffix.lower() if source_path else ""
            is_markdown = ext == ".md"

            # Markdown 内容保留原始换行和标题结构，仅做 strip
            # 非 Markdown 内容走标准空白字符标准化
            content = raw_content.strip() if is_markdown else normalize_whitespace(raw_content)
            if not content:
                continue

            metadata = self._base_metadata(source_path, source_root)
            metadata["content_type"] = "markdown" if is_markdown else "text"
            metadata["page"] = "1"
            metadata["dataset_file"] = str(file_path.resolve())

            if (record_id := record.get("id")) is not None:
                metadata["record_id"] = str(record_id)
            if (quality_score := record.get("quality_score")) is not None:
                metadata["quality_score"] = str(quality_score)
            if (char_count := record.get("char_count")) is not None:
                metadata["char_count"] = str(char_count)
            if (image_count := record.get("image_count")) is not None:
                metadata["image_count"] = str(image_count)
            if (is_valid := record.get("is_valid")) is not None:
                metadata["is_valid"] = str(is_valid)
            if (clean_version := record.get("clean_version")) is not None:
                metadata["clean_version"] = str(clean_version)
            if (timestamp := record.get("timestamp")) is not None:
                metadata["timestamp"] = str(timestamp)

            image_paths = record.get("image_paths")
            if isinstance(image_paths, list) and image_paths:
                normalized_paths = [str(path) for path in image_paths if isinstance(path, str) and path.strip()]
                if normalized_paths:
                    metadata["image_paths_json"] = json.dumps(normalized_paths, ensure_ascii=False)
                    first_image = source_root / normalized_paths[0]
                    metadata["vl_image_path"] = str(first_image.resolve())

            docs.append(Document(page_content=content, metadata=metadata))

        return docs

    def _load_structured_records(self, file_path: Path) -> list[dict]:
        """从 JSON / JSONL 中提取包含 `content` 字段的记录列表。"""
        extension = file_path.suffix.lower()
        records: list[dict] = []

        if extension == ".jsonl":
            text = safe_read_text(file_path)
            for line in text.splitlines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                if isinstance(payload, dict) and "content" in payload:
                    records.append(payload)
            return records

        payload = json.loads(safe_read_text(file_path))
        if isinstance(payload, dict) and "content" in payload:
            return [payload]
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict) and "content" in item]
        return []

    def _resolve_record_source_path(self, record_source: object, source_root: Path) -> Path:
        """将结构化数据中的来源路径标准化为磁盘上的 Markdown 路径。"""
        if isinstance(record_source, str) and record_source.strip():
            source_path = Path(record_source)
        else:
            source_path = Path("unknown.md")

        if source_path.suffix.lower() in {".doc", ".docx"}:
            source_path = source_path.with_suffix(".md")

        if source_path.is_absolute():
            return source_path
        return (source_root / source_path).resolve()

    # ---- CSV 解析 ----

    def _parse_csv(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 CSV 文件，尝试多种编码，转为 Markdown 表格。"""
        df: pd.DataFrame | None = None
        # 依次尝试常见中文编码
        for encoding in ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"):
            try:
                df = pd.read_csv(file_path, dtype=str, keep_default_na=False, encoding=encoding)
                break
            except Exception:
                continue

        if df is None:
            raise ValueError(f"无法使用可用的编码读取 CSV 文件: {file_path}")

        # 将表头与数据行合并，最多取前 201 行转 Markdown
        rows = [df.columns.astype(str).tolist()] + df.fillna("").astype(str).values.tolist()
        markdown = table_to_markdown(rows[:201])

        metadata = self._base_metadata(file_path, source_root)
        metadata["content_type"] = "table"
        metadata["page"] = "1"
        metadata["row_count"] = str(len(df))
        metadata["column_count"] = str(len(df.columns))
        return [Document(page_content=markdown, metadata=metadata)]

    # ---- Excel 解析 ----

    def _parse_excel(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 Excel 文件，每个 sheet 生成一个 Document。"""
        workbook = pd.ExcelFile(file_path)
        docs: list[Document] = []

        for sheet_name in workbook.sheet_names:
            try:
                df = pd.read_excel(file_path, sheet_name=sheet_name, dtype=str)
            except Exception as exc:
                self.logger.warning("跳过工作表 %s（文件 %s）: %s", sheet_name, file_path, exc)
                continue

            df = df.fillna("").astype(str)
            if df.empty and not len(df.columns):
                continue

            rows = [df.columns.astype(str).tolist()] + df.values.tolist()
            markdown = table_to_markdown(rows[:201])
            metadata = self._base_metadata(file_path, source_root)
            metadata["content_type"] = "table"
            metadata["page"] = sheet_name
            metadata["sheet_name"] = sheet_name
            metadata["row_count"] = str(len(df))
            metadata["column_count"] = str(len(df.columns))

            docs.append(Document(page_content=markdown, metadata=metadata))

        return docs

    # ---- DOC 格式转换与解析 ----

    def _parse_doc(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析旧版 .doc 文件：先转换为 .docx，再复用 docx 解析逻辑。"""
        if DocxDocument is None:
            raise ImportError("要通过转换来解析.doc 文件，需要 python - docx 库")

        temp_dir = Path(tempfile.mkdtemp(prefix="rag_doc_convert_"))
        try:
            converted_path = self._convert_doc_to_docx(file_path, temp_dir)
            if converted_path is None:
                raise RuntimeError(
                    "无法解析 .doc 文件。请安装 LibreOffice（soffice）或 Microsoft Word。, "
                    "或者手动将此文件转换为.docx 格式."
                )

            parsed_docs = self._parse_docx(converted_path, converted_path.parent)
            # 将转换后的 metadata 替换为原始文件路径信息
            normalized_docs: list[Document] = []
            base_meta = self._base_metadata(file_path, source_root)
            skip_keys = {"source", "relative_path", "file_name", "extension"}

            for item in parsed_docs:
                metadata = dict(base_meta)
                for key, value in item.metadata.items():
                    if key not in skip_keys:
                        metadata[key] = value
                metadata["conversion"] = "doc_to_docx"
                normalized_docs.append(Document(page_content=item.page_content, metadata=metadata))

            return normalized_docs
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _convert_doc_to_docx(self, file_path: Path, output_dir: Path) -> Path | None:
        """尝试使用 LibreOffice 或 Word COM 将 .doc 转换为 .docx。"""
        converted = self._convert_doc_with_soffice(file_path, output_dir)
        if converted is not None:
            return converted

        converted = self._convert_doc_with_word_com(file_path, output_dir)
        if converted is not None:
            return converted

        return None

    def _convert_doc_with_soffice(self, file_path: Path, output_dir: Path) -> Path | None:
        """使用 LibreOffice 命令行进行 .doc -> .docx 转换。"""
        soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice_bin:
            return None

        command = [
            soffice_bin,
            "--headless",
            "--convert-to",
            "docx",
            "--outdir",
            str(output_dir),
            str(file_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except Exception as exc:
            self.logger.warning("LibreOffice 转换失败 %s: %s", file_path, exc)
            return None

        if result.returncode != 0:
            self.logger.warning(
                "LibreOffice 转换返回了非零值 %s: %s",
                file_path,
                result.stderr.strip() if result.stderr else result.stdout.strip(),
            )
            return None

        converted_path = output_dir / f"{file_path.stem}.docx"
        if converted_path.exists():
            return converted_path
        return None

    def _convert_doc_with_word_com(self, file_path: Path, output_dir: Path) -> Path | None:
        """使用 Windows Word COM 接口（PowerShell）进行 .doc -> .docx 转换。"""
        if os.name != "nt":
            return None

        converted_path = output_dir / f"{file_path.stem}.docx"
        input_path = str(file_path.resolve()).replace("'", "''")
        output_path = str(converted_path.resolve()).replace("'", "''")
        powershell_script = (
            "$ErrorActionPreference = 'Stop'; "
            "$word = $null; "
            "$doc = $null; "
            "try { "
            "$word = New-Object -ComObject Word.Application; "
            "$word.Visible = $false; "
            f"$doc = $word.Documents.Open('{input_path}'); "
            f"$doc.SaveAs([ref] '{output_path}', [ref] 16); "
            "} finally { "
            "if ($doc -ne $null) { $doc.Close() }; "
            "if ($word -ne $null) { $word.Quit() } "
            "}"
        )

        command = ["powershell", "-NoProfile", "-NonInteractive", "-Command", powershell_script]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except Exception as exc:
            self.logger.warning("Word COM 转换失败 %s: %s", file_path, exc)
            return None

        if result.returncode != 0:
            self.logger.warning(
                "Word COM 转换返回非零值 %s: %s",
                file_path,
                result.stderr.strip() if result.stderr else result.stdout.strip(),
            )
            return None

        if converted_path.exists():
            return converted_path
        return None

    # ---- DOCX 解析 ----

    def _parse_docx(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 .docx 文件，提取段落文本和表格。"""
        if DocxDocument is None:
            raise ImportError("解析 .docx 文件需要安装 python-docx 库")

        doc = DocxDocument(str(file_path))
        docs: list[Document] = []

        # 提取段落文本
        paragraphs = [normalize_whitespace(p.text) for p in doc.paragraphs if p.text and p.text.strip()]
        if paragraphs:
            metadata = self._base_metadata(file_path, source_root)
            metadata["content_type"] = "text"
            metadata["page"] = "1"
            docs.append(Document(page_content="\n".join(paragraphs), metadata=metadata))

        # 提取表格，每个表格生成独立的 Document
        for index, table in enumerate(doc.tables, start=1):
            rows: list[list[str]] = []
            for row in table.rows:
                rows.append([normalize_whitespace(cell.text) for cell in row.cells])

            markdown = table_to_markdown(rows)
            if not markdown:
                continue

            metadata = self._base_metadata(file_path, source_root)
            metadata["content_type"] = "table"
            metadata["page"] = f"table-{index}"
            metadata["table_index"] = str(index)
            docs.append(Document(page_content=markdown, metadata=metadata))

        return docs

    # ---- PPTX 解析 ----

    def _parse_pptx(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 .pptx 文件，按幻灯片提取文本和表格。"""
        if Presentation is None:
            raise ImportError("解析 .pptx 文件需要安装 python-pptx 库")

        prs = Presentation(str(file_path))
        docs: list[Document] = []

        for slide_number, slide in enumerate(prs.slides, start=1):
            text_parts: list[str] = []

            for shape in slide.shapes:
                # 提取文本框内容
                if getattr(shape, "has_text_frame", False):
                    text = normalize_whitespace(getattr(shape, "text", ""))
                    if text:
                        text_parts.append(text)

                # 提取表格内容
                if getattr(shape, "has_table", False):
                    rows: list[list[str]] = []
                    table = shape.table
                    for row in table.rows:
                        rows.append([normalize_whitespace(cell.text) for cell in row.cells])
                    markdown = table_to_markdown(rows)
                    if markdown:
                        table_meta = self._base_metadata(file_path, source_root)
                        table_meta["content_type"] = "table"
                        table_meta["page"] = str(slide_number)
                        table_meta["slide"] = str(slide_number)
                        docs.append(Document(page_content=markdown, metadata=table_meta))

            # 合并当前幻灯片的所有文本
            merged_text = "\n".join([part for part in text_parts if part]).strip()
            if merged_text:
                metadata = self._base_metadata(file_path, source_root)
                metadata["content_type"] = "text"
                metadata["page"] = str(slide_number)
                metadata["slide"] = str(slide_number)
                docs.append(Document(page_content=merged_text, metadata=metadata))

        return docs

    # ---- PDF 解析 ----

    def _parse_pdf(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析 PDF 文件，优先使用 pdfplumber，回退到 pypdf。"""
        if pdfplumber is None and PdfReader is None:
            raise ImportError("请安装 pdfplumber 或 pypdf 以解析 PDF 文件")

        if pdfplumber is not None:
            return self._parse_pdf_with_pdfplumber(file_path, source_root)
        return self._parse_pdf_with_pypdf(file_path, source_root)

    def _parse_pdf_with_pdfplumber(self, file_path: Path, source_root: Path) -> list[Document]:
        """使用 pdfplumber 解析 PDF，逐页提取文本、表格，并在需要时追加 OCR 结果。"""
        docs: list[Document] = []

        with pdfplumber.open(str(file_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                # 提取页面文本
                page_text = normalize_whitespace(page.extract_text() or "")

                if page_text:
                    text_meta = self._base_metadata(file_path, source_root)
                    text_meta["content_type"] = "text"
                    text_meta["page"] = str(page_idx)
                    docs.append(Document(page_content=page_text, metadata=text_meta))

                # 提取页面中的表格
                try:
                    tables = page.extract_tables() or []
                except Exception:  # pragma: no cover - data dependent
                    tables = []

                for table_idx, table in enumerate(tables, start=1):
                    if not table:
                        continue
                    rows = [[cell or "" for cell in row] for row in table if row is not None]
                    markdown = table_to_markdown(rows)
                    if not markdown:
                        continue
                    table_meta = self._base_metadata(file_path, source_root)
                    table_meta["content_type"] = "table"
                    table_meta["page"] = str(page_idx)
                    table_meta["table_index"] = str(table_idx)
                    docs.append(Document(page_content=markdown, metadata=table_meta))

                # 对文本量极少的页面（可能是扫描件）追加 OCR 识别
                if self._should_apply_ocr(page_text):
                    ocr_text = self._ocr_pdf_page(page)
                    if ocr_text:
                        ocr_meta = self._base_metadata(file_path, source_root)
                        ocr_meta["content_type"] = "ocr"
                        ocr_meta["page"] = str(page_idx)
                        docs.append(Document(page_content=ocr_text, metadata=ocr_meta))

                # 保存页面截图供 VL 模型使用
                if self.vl_image_dir:
                    vl_image_path = self._save_page_image(
                        page, file_path, page_idx
                    )
                    if vl_image_path:
                        # 为该页面的所有已有 Document 添加 vl_image_path
                        for doc in docs:
                            if doc.metadata.get("page") == str(page_idx):
                                doc.metadata["vl_image_path"] = str(vl_image_path)

        return docs

    def _parse_pdf_with_pypdf(self, file_path: Path, source_root: Path) -> list[Document]:
        """使用 pypdf 作为 PDF 解析的回退方案，仅提取文本。"""
        if PdfReader is None:
            raise ImportError("PDF 解析回退方案需要安装 pypdf 库")

        reader = PdfReader(str(file_path))
        docs: list[Document] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            text = normalize_whitespace(page.extract_text() or "")
            if not text:
                continue

            metadata = self._base_metadata(file_path, source_root)
            metadata["content_type"] = "text"
            metadata["page"] = str(page_idx)
            docs.append(Document(page_content=text, metadata=metadata))

        return docs

    # ---- VL 图片保存 ----

    def _save_page_image(self, page: object, file_path: Path, page_idx: int) -> Path | None:
        """将 PDF 页面渲染为图片并保存，供 VL Embedding/Reranker 使用。

        Args:
            page: pdfplumber Page 对象。
            file_path: 原始 PDF 文件路径。
            page_idx: 页码（从 1 开始）。

        Returns:
            保存的图片路径，失败时返回 None。
        """
        if not self.vl_image_dir:
            return None

        try:
            self.vl_image_dir.mkdir(parents=True, exist_ok=True)
            image = page.to_image(resolution=self.vl_image_dpi).original
            # 使用文件名+页码生成唯一图片名
            stem = file_path.stem
            image_filename = f"{stem}_page_{page_idx:04d}.png"
            image_path = self.vl_image_dir / image_filename
            image.save(str(image_path), format="PNG")
            return image_path
        except Exception as exc:
            self.logger.warning("保存 VL 页面图片失败 %s 第 %s 页: %s", file_path, page_idx, exc)
            return None

    # ---- 图片解析（OCR） ----

    def _parse_image(self, file_path: Path, source_root: Path) -> list[Document]:
        """解析图片文件，通过 OCR 提取文本。"""
        if not self.ocr_available:
            self.logger.warning("OCR 不可用，跳过图片文件: %s", file_path)
            return []

        text = self._ocr_image(file_path)
        if not text:
            return []

        metadata = self._base_metadata(file_path, source_root)
        metadata["content_type"] = "ocr"
        metadata["page"] = "1"
        return [Document(page_content=text, metadata=metadata)]

    # ---- OCR 辅助方法 ----

    def _ocr_image(self, image_path: Path) -> str:
        """对图片文件执行 OCR 识别，返回提取的文本。"""
        if not self.ocr_available or Image is None or pytesseract is None:
            return ""

        image = Image.open(str(image_path))
        text = pytesseract.image_to_string(image, lang=self.ocr_lang)
        return normalize_whitespace(text)

    def _ocr_pdf_page(self, page: object) -> str:
        """对 PDF 单页（pdfplumber Page 对象）执行 OCR 识别。"""
        if not self.ocr_available or pytesseract is None:
            return ""

        try:
            image = page.to_image(resolution=300).original
            text = pytesseract.image_to_string(image, lang=self.ocr_lang)
            return normalize_whitespace(text)
        except Exception as exc:  # pragma: no cover - data dependent
            self.logger.warning("PDF OCR 识别失败: %s", exc)
            return ""

    def _should_apply_ocr(self, extracted_text: str) -> bool:
        """判断是否需要对当前页面追加 OCR：文本少于 40 字符时认为是扫描件。"""
        if not self.enable_ocr:
            return False
        if not self.ocr_available:
            return False
        return len(extracted_text.strip()) < 40

    def _probe_ocr(self) -> bool:
        """探测 Tesseract 是否已安装且可用。"""
        if not self.enable_ocr:
            return False
        if pytesseract is None or Image is None:
            self.logger.warning("光学字符识别功能已禁用.")
            return False

        try:
            _ = pytesseract.get_tesseract_version()
            return True
        except Exception as exc:  # pragma: no cover - environment dependent
            self.logger.warning("Tesseract 尚未准备好: %s", exc)
            return False


__all__ = ["MultiFormatParser", "ParseStats"]
