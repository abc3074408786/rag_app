"""
文本处理工具集。

提供文本清洗、安全读取、分词、表格转 Markdown、chunk_id 生成等功能。
支持中英文混合文本处理，优先使用 jieba 分词，无则降级为英文单词+中文字符拆分。
"""

# 文本处理工具集
# 功能：文本清洗、安全读取、分词、表格转Markdown、chunk_id生成

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

# 可选依赖：jieba 中文分词，不存在则降级处理
try:
    import jieba
except ImportError:
    jieba = None


def normalize_whitespace(text: str) -> str:
    """
    标准化空白字符：多个空格/换行/制表符统一为单个空格。

    Args:
        text: 输入文本字符串。

    Returns:
        str: 去除首尾空白后，内部连续空白字符替换为单个空格的文本。
    """
    cleaned = re.sub(r"\s+", " ", text)
    return cleaned.strip()


def safe_read_text(path: Path, encodings: Iterable[str] | None = None) -> str:
    """
    安全读取文本文件，自动尝试多种编码。

    支持：utf-8 / utf-8-sig / gbk / gb2312 / latin-1 等编码格式。

    Args:
        path: 文件路径对象。
        encodings: 可选的编码列表，默认依次尝试 utf-8、utf-8-sig、gbk、gb2312、latin-1。

    Returns:
        str: 成功解码后的文件文本内容。

    Raises:
        Exception: 所有编码均失败时，抛出最后一次遇到的异常。
        RuntimeError: 未记录到异常时抛出的兜底错误。
    """
    encodings = tuple(encodings or ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"))
    last_error: Exception | None = None

    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except Exception as exc:
            last_error = exc

    if last_error:
        raise last_error
    raise RuntimeError(f"Unable to read text file: {path}")


def tokenize_for_bm25(text: str) -> list[str]:
    """
    BM25 专用分词器。

    优先使用 jieba 中文分词，无则降级为英文单词+中文字符拆分。
    返回的小写分词结果可直接用于 BM25 索引。

    Args:
        text: 待分词的原始文本。

    Returns:
        list[str]: 分词后的 token 列表。输入为空时返回空列表。
    """
    text = text.lower().strip()
    if not text:
        return []

    # 中文分词（优先）
    if jieba is not None:
        tokens = [tok.strip() for tok in jieba.cut(text) if tok.strip()]
        if tokens:
            return tokens

    # 降级方案：英文单词 + 中文字符
    tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text)
    return [tok for tok in tokens if tok]


def table_to_markdown(rows: list[list[str]]) -> str:
    """
    将二维表格数据转换为标准 Markdown 表格格式。

    Args:
        rows: 二维字符串列表，第一行作为表头，其余行为表格内容。
              各行列数可以不一致，不足的列会自动补空。

    Returns:
        str: Markdown 格式的表格字符串。输入为空时返回空字符串。
    """
    if not rows:
        return ""

    # 统一列数，补齐空单元格
    max_cols = max(len(row) for row in rows)
    normalized: list[list[str]] = []
    for row in rows:
        fixed = [(cell or "").replace("\n", " ").strip() for cell in row]
        if len(fixed) < max_cols:
            fixed.extend([""] * (max_cols - len(fixed)))
        normalized.append(fixed)

    # 构建 Markdown 表格
    header = normalized[0]
    divider = ["---"] * max_cols
    body = normalized[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(divider) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def build_chunk_id(source: str, page: str, chunk_index: int, content: str) -> str:
    """
    生成唯一的文本块 ID。

    格式：source:page:index:content_hash(10位)
    使用 SHA-1 哈希内容的前 10 位十六进制字符作为唯一标识。

    Args:
        source: 文档来源路径。
        page: 文档页码或位置标识。
        chunk_index: 文本块在文档中的序号（从 0 开始）。
        content: 文本块的实际内容，用于生成哈希。

    Returns:
        str: 格式为 "source:page:chunk_index:hash10" 的唯一标识字符串。
    """
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:10]
    safe_source = source.replace("\\", "/")
    return f"{safe_source}:{page}:{chunk_index}:{digest}"


def prepend_filename_to_chunks(chunks: list) -> int:
    """在每个 chunk 内容前注入文件名作为检索锚点。

    解决"文件名 vs 内容"不匹配的检索盲点：当文档以第一人称撰写
    （如"我与中净这些年-刘明.md"中作者用"我"自称、正文里 0 次出现"刘明"）时，
    向量检索和 BM25 都无法把查询里的作者名与该文档关联起来。

    此函数会把文件名（不含扩展名）以 "【文档：xxx】" 形式拼接到 chunk 内容开头，
    使文件名成为可被检索的内容。同一 chunk 重复调用是幂等的。

    Args:
        chunks: Document 列表，每个元素需具备 ``page_content`` 与 ``metadata`` 属性，
            ``metadata`` 中应包含 ``source`` 字段（绝对或相对路径均可）。

    Returns:
        实际注入前缀的 chunk 数量（不含跳过的 chunk）。
    """
    processed = 0
    for chunk in chunks:
        source = chunk.metadata.get("source", "") if hasattr(chunk, "metadata") else ""
        if not source:
            continue
        filename = Path(str(source)).stem
        if not filename or filename.lower() == "unknown":
            continue
        prefix = f"【文档：{filename}】"
        if chunk.page_content.startswith(prefix):
            continue
        author_hint = ""
        if "-" in filename:
            potential_author = filename.rsplit("-", 1)[-1].strip()
            if 2 <= len(potential_author) <= 6 and potential_author.isalpha():
                author_hint = f"（作者：{potential_author}）"
        chunk.page_content = prefix + author_hint + chunk.page_content
        processed += 1
    return processed


def build_parent_chunk_id(source: str, page: str, parent_key: str) -> str:
    """
    生成父块 ID。

    父块 ID 用于把同一章节、同一页或同一语义组的多个子块归到一起，
    供检索阶段做父子上下文扩展。

    Args:
        source: 文档来源路径。
        page: 文档页码或位置标识。
        parent_key: 用于表示父块语义范围的稳定字符串。

    Returns:
        str: 格式为 "source:page:parent:hash10" 的唯一标识字符串。
    """
    digest = hashlib.sha1(parent_key.encode("utf-8")).hexdigest()[:10]
    safe_source = source.replace("\\", "/")
    return f"{safe_source}:{page}:parent:{digest}"

