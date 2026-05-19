"""Adaptive document chunking with semantic-aware splitting.

Supports:
- Markdown header-aware chunking (sections as hard boundaries)
- Enhanced Chinese punctuation separators
- Table-specific chunk size
- Header chain injection into chunk metadata
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.utils.text import build_chunk_id, build_parent_chunk_id

# Markdown heading pattern: # or ## (at line start)
_MD_HEADING_RE = re.compile(r"^(#{1,2})\s+(.+)$", re.MULTILINE)
_DATE_LIKE_RE = re.compile(r"(\d{4}[./年-]\d{1,2}(?:[./月-]\d{1,2})?|(?:19|20)\d{2}/\d{1,2})")
_CHAPTER_RE = re.compile(r"^(第[一二三四五六七八九十百千万0-9]+[章节篇部卷]\s*.+|Chapter\s+\d+[:：\s].+)$", re.I)
_PAPER_MARKER_RE = re.compile(
    r"\b(Abstract|Keywords?|Introduction|Related Work|Methods?|Methodology|Experiments?|Results?|Discussion|Conclusion|References?)\b"
    r"|摘要|关键词|引言|相关工作|方法|实验|结果|讨论|结论|参考文献"
)
_REFERENCE_HEADING_RE = re.compile(r"^(references?|bibliography|参考文献|参考资料)\b", re.I)
_PAPER_SECTION_TYPES: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"^(abstract|摘要)\b", re.I)),
    ("keywords", re.compile(r"^(keywords?|关键词)\b", re.I)),
    ("introduction", re.compile(r"^(introduction|引言|绪论)\b", re.I)),
    ("related_work", re.compile(r"^(related work|background|文献综述|相关工作|研究现状)\b", re.I)),
    ("method", re.compile(r"^(methods?|methodology|approach|model|算法|方法|研究方法|模型)\b", re.I)),
    ("experiment", re.compile(r"^(experiments?|evaluation|实验|评估|验证)\b", re.I)),
    ("result", re.compile(r"^(results?|结果|实验结果)\b", re.I)),
    ("discussion", re.compile(r"^(discussion|讨论|分析)\b", re.I)),
    ("conclusion", re.compile(r"^(conclusions?|结论|总结)\b", re.I)),
    ("reference", _REFERENCE_HEADING_RE),
    ("appendix", re.compile(r"^(appendix|附录)\b", re.I)),
]


class AdaptiveChunker:
    """Split LangChain documents while preserving source metadata.

    Detects content_type and routes to the appropriate splitting strategy:
    - markdown: header-aware splitting with header chain metadata
    - table: table-specific separators and larger chunk size
    - text (default): enhanced Chinese punctuation separators
    """

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        table_chunk_size: int = 1800,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = min(max(0, chunk_overlap), max(0, chunk_size - 1))
        self.table_chunk_size = table_chunk_size
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n", "\n",
                "。", "！", "？",
                ";", "；",
                "，", "：",
                "……", "——", "、", "）",
                ".", " ", "",
            ],
        )
        self.table_splitter = RecursiveCharacterTextSplitter(
            chunk_size=table_chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n", "|", " ", ""],
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:
        chunks: list[Document] = []
        for document in documents:
            chunks.extend(self._split_document(document))
        return chunks

    def _split_document(self, document: Document) -> list[Document]:
        text = document.page_content or ""
        metadata = dict(document.metadata or {})
        if not text.strip():
            return []

        metadata.setdefault("doc_type", self._infer_doc_type(metadata, text))
        document = Document(page_content=text, metadata=metadata)
        content_type = str(metadata.get("content_type", "text")).lower()

        if content_type == "table":
            return self._split_by_splitter(document, self.table_splitter, "table")
        if content_type == "markdown":
            return self._split_markdown(document)

        return self._split_by_splitter(document, self.text_splitter, "adaptive")

    def _split_by_splitter(
        self,
        document: Document,
        splitter: RecursiveCharacterTextSplitter,
        method: str,
    ) -> list[Document]:
        text = document.page_content or ""
        metadata = dict(document.metadata or {})
        parts = splitter.split_text(text)
        if not parts:
            parts = [text]

        source = metadata.get("source", "unknown")
        page = metadata.get("page", "na")
        output: list[Document] = []
        for index, part in enumerate(parts):
            if not part.strip():
                continue
            chunk_metadata = dict(metadata)
            chunk_metadata["chunk_index"] = index
            chunk_metadata["chunk_id"] = build_chunk_id(source, page, index, part)
            chunk_metadata["chunking_method"] = method
            self._enrich_chunk_metadata(chunk_metadata, part, "")
            output.append(Document(page_content=part, metadata=chunk_metadata))
        return output

    def _split_markdown(self, document: Document) -> list[Document]:
        """Split Markdown by heading sections, preserving header chain in metadata."""
        text = document.page_content or ""
        metadata = dict(document.metadata or {})
        if not text.strip():
            return []

        sections = self._split_by_headings(text)

        source = metadata.get("source", "unknown")
        page = metadata.get("page", "na")
        output: list[Document] = []
        chunk_index = 0

        for header_chain, section_text in sections:
            if not section_text.strip():
                continue

            # If section fits within chunk_size, use as-is
            if len(section_text) <= self.chunk_size:
                if self._should_skip_section(metadata, section_text, header_chain):
                    continue
                chunk_metadata = dict(metadata)
                chunk_metadata["chunk_index"] = chunk_index
                chunk_metadata["chunk_id"] = build_chunk_id(source, page, chunk_index, section_text)
                chunk_metadata["chunking_method"] = "markdown_header"
                if header_chain:
                    chunk_metadata["header_chain"] = header_chain
                self._enrich_chunk_metadata(chunk_metadata, section_text, header_chain)
                output.append(Document(page_content=section_text, metadata=chunk_metadata))
                chunk_index += 1
            else:
                # Section too large — split with text splitter, keep header chain
                parts = self.text_splitter.split_text(section_text)
                for part in parts:
                    if not part.strip():
                        continue
                    if self._should_skip_section(metadata, part, header_chain):
                        continue
                    chunk_metadata = dict(metadata)
                    chunk_metadata["chunk_index"] = chunk_index
                    chunk_metadata["chunk_id"] = build_chunk_id(source, page, chunk_index, part)
                    chunk_metadata["chunking_method"] = "markdown_header"
                    if header_chain:
                        chunk_metadata["header_chain"] = header_chain
                    self._enrich_chunk_metadata(chunk_metadata, part, header_chain)
                    output.append(Document(page_content=part, metadata=chunk_metadata))
                    chunk_index += 1

        return output

    def _enrich_chunk_metadata(self, metadata: dict, text: str, header_chain: str) -> None:
        """Attach document-aware metadata used by retrieval and the admin UI."""
        doc_type = str(metadata.get("doc_type") or self._infer_doc_type(metadata, text)).lower()
        chunk_type = "toc" if self._is_toc_like(text) else self._infer_chunk_type(metadata, text)
        chapter, section = self._extract_chapter_section(header_chain, text)
        chunk_title = self._extract_chunk_title(text, section or chapter)

        metadata["doc_type"] = doc_type
        metadata["chunk_type"] = chunk_type
        metadata["chunk_char_count"] = len(text)
        parent_title = self._extract_parent_title(metadata, header_chain, text)
        parent_key = self._build_parent_key(metadata, header_chain, parent_title, doc_type, chunk_type)
        source = str(metadata.get("source", "unknown"))
        page = str(metadata.get("page", "na"))
        metadata["parent_chunk_id"] = build_parent_chunk_id(source, page, parent_key)
        if parent_title:
            metadata["parent_chunk_title"] = parent_title
        if chapter:
            metadata["chapter"] = chapter
        if section:
            metadata["section"] = section
        if chunk_title:
            metadata["chunk_title"] = chunk_title

    def _should_skip_section(self, metadata: dict, text: str, header_chain: str = "") -> bool:
        """Skip obvious table-of-contents chunks for long book-like Markdown."""
        doc_type = str(metadata.get("doc_type") or self._infer_doc_type(metadata, text)).lower()
        if doc_type == "paper" and self._is_reference_like(text, header_chain or str(metadata.get("header_chain", ""))):
            return True
        return doc_type == "book" and self._is_toc_like(text)

    @staticmethod
    def _infer_doc_type(metadata: dict, text: str) -> str:
        content_type = str(metadata.get("content_type", "text")).lower()
        extension = str(metadata.get("extension", "")).lower()
        file_name = str(metadata.get("file_name", "")).lower()

        if content_type == "table" or extension in {".csv", ".xlsx", ".xls"}:
            return "table"
        if extension == ".pdf":
            return "pdf"
        if any(token in file_name for token in ("paper", "论文", "arxiv", "doi", "journal", "conference")):
            return "paper"
        if content_type in {"markdown", "text"} and len(_PAPER_MARKER_RE.findall(text[:12000])) >= 4:
            return "paper"
        if extension == ".pdf" and len(_PAPER_MARKER_RE.findall(text[:12000])) >= 3:
            return "paper"
        if any(token in file_name for token in ("faq", "问答", "qa")):
            return "faq"
        if content_type == "markdown" and (len(text) >= 30000 or any(token in file_name for token in ("书", "稿", "book"))):
            return "book"
        if content_type == "markdown":
            return "article"
        return "document"

    @staticmethod
    def _infer_chunk_type(metadata: dict, text: str) -> str:
        content_type = str(metadata.get("content_type", "text")).lower()
        doc_type = str(metadata.get("doc_type", "")).lower()
        header_chain = str(metadata.get("header_chain", ""))
        if doc_type == "paper":
            return AdaptiveChunker._infer_paper_chunk_type(header_chain, text)
        if content_type == "table":
            return "table"
        if str(metadata.get("page", "")).isdigit() and int(str(metadata.get("page", "0"))) > 1:
            return "page"
        if _CHAPTER_RE.match((text.strip().splitlines() or [""])[0].strip()):
            return "chapter"
        return "body"

    @staticmethod
    def _infer_paper_chunk_type(header_chain: str, text: str) -> str:
        candidate = ""
        if header_chain:
            candidate = header_chain.split(">")[-1].strip()
        if not candidate:
            for line in text.splitlines():
                candidate = line.strip().lstrip("#").strip()
                if candidate:
                    break
        normalized = re.sub(r"^\d+(?:\.\d+)*\s*", "", candidate).strip()
        for chunk_type, pattern in _PAPER_SECTION_TYPES:
            if pattern.search(normalized):
                return chunk_type
        return "body"

    @staticmethod
    def _is_reference_like(text: str, header_chain: str = "") -> bool:
        candidates = [header_chain.split(">")[-1].strip() if header_chain else ""]
        candidates.extend(line.strip().lstrip("#").strip() for line in text.splitlines()[:3])
        return any(candidate and _REFERENCE_HEADING_RE.search(re.sub(r"^\d+(?:\.\d+)*\s*", "", candidate)) for candidate in candidates)

    @staticmethod
    def _extract_chapter_section(header_chain: str, text: str) -> tuple[str, str]:
        if header_chain:
            parts = [part.strip() for part in header_chain.split(">") if part.strip()]
            chapter = parts[0] if parts else ""
            section = parts[1] if len(parts) > 1 else ""
            return chapter, section

        for line in text.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if not stripped:
                continue
            if _CHAPTER_RE.match(stripped):
                return stripped, ""
            break
        return "", ""

    @staticmethod
    def _extract_chunk_title(text: str, fallback: str) -> str:
        for line in text.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                return stripped[:120]
        return fallback[:120] if fallback else ""

    @staticmethod
    def _extract_parent_title(metadata: dict, header_chain: str, text: str) -> str:
        """提取父块标题，用于父子分块展示与聚合。"""
        if header_chain:
            parts = [part.strip() for part in header_chain.split(">") if part.strip()]
            if parts:
                return parts[-1][:120]

        chapter = str(metadata.get("chapter", "")).strip()
        if chapter:
            return chapter[:120]

        section = str(metadata.get("section", "")).strip()
        if section:
            return section[:120]

        chunk_title = str(metadata.get("chunk_title", "")).strip()
        if chunk_title:
            return chunk_title[:120]

        first_line = (text.strip().splitlines() or [""])[0].strip()
        return first_line[:120]

    @staticmethod
    def _build_parent_key(metadata: dict, header_chain: str, parent_title: str, doc_type: str, chunk_type: str) -> str:
        """生成父块分组键，确保同一章节或同一页能被聚合。"""
        source = str(metadata.get("source", "unknown"))
        page = str(metadata.get("page", "na"))
        relative_path = str(metadata.get("relative_path", ""))
        section = str(metadata.get("section", "")).strip()
        chapter = str(metadata.get("chapter", "")).strip()
        header = header_chain.strip()
        return " | ".join(
            [
                source,
                page,
                relative_path,
                doc_type,
                chunk_type,
                chapter,
                section,
                header,
                parent_title.strip(),
            ]
        )

    @staticmethod
    def _is_toc_like(text: str) -> bool:
        lines = [line.strip().lstrip("#").strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 5:
            return False

        short_lines = [line for line in lines if len(line) <= 80]
        date_lines = [line for line in lines if _DATE_LIKE_RE.search(line)]
        very_long_lines = [line for line in lines if len(line) > 140]
        sentence_marks = sum(line.count(mark) for line in lines for mark in "。！？!?")

        short_ratio = len(short_lines) / len(lines)
        date_ratio = len(date_lines) / len(lines)
        avg_len = sum(len(line) for line in lines) / len(lines)

        if date_ratio >= 0.45 and short_ratio >= 0.75:
            return True
        if short_ratio >= 0.85 and avg_len <= 45 and not very_long_lines and sentence_marks <= max(2, len(lines) // 5):
            return True
        return False

    @staticmethod
    def _split_by_headings(text: str) -> list[tuple[str, str]]:
        """Split text into (header_chain, content) pairs by # and ## headings.

        Returns a list of (header_chain, section_text) tuples.
        Header chain format: "H1 > H2" (accumulated from parent headings).
        Sections without any heading get an empty header_chain.
        """
        lines = text.split("\n")
        sections: list[tuple[str, str]] = []

        current_h1 = ""
        current_h2 = ""
        current_lines: list[str] = []

        def _header_chain() -> str:
            parts = [h for h in [current_h1, current_h2] if h]
            return " > ".join(parts)

        def _flush() -> None:
            if current_lines:
                sections.append((_header_chain(), "\n".join(current_lines)))
                current_lines.clear()

        for line in lines:
            m = _MD_HEADING_RE.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()

                _flush()

                if level == 1:
                    current_h1 = title
                    current_h2 = ""
                elif level == 2:
                    current_h2 = title
                # Include the heading line itself in the next section
                current_lines.append(line)
            else:
                current_lines.append(line)

        _flush()
        return sections
