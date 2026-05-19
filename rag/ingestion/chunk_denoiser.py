# -*- coding: utf-8 -*-
"""
Chunk 去噪模块

功能：在分块完成后、写入向量库前，过滤掉噪声 chunk，包括：
- 目录页 / 目录列表（TOC）
- 版权页 / 免责声明 / 法律声明等样板文本
- 页眉 / 页脚重复短文本
- 纯页码 / 极短无意义 chunk
- 乱码 / 编码错误 chunk
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from langchain_core.documents import Document

from rag.utils.logger import get_logger

# ---------- 正则 ----------

# 纯页码 chunk（允许带少量装饰：—— 1 ——、- 3 -、Page 12 等）
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:[-—–]+\s*)?\d{1,4}\s*(?:[-—–]+\s*)?$"
    r"|^\s*(?:Page|page|P|p|第)\s*\d{1,4}\s*(?:页)?\s*$",
)

# 版权 / 免责声明 / 法律声明关键词
_COPYRIGHT_RE = re.compile(
    r"(?:©|copyright|版权所有|all rights reserved|未经许可|不得转载|保留所有权利"
    r"|免责声明|disclaimer|confidential|机密|internal use only|仅限内部使用"
    r"|legal notice|法律声明|本文件仅供)",
    re.IGNORECASE,
)

# 目录标题行
_TOC_HEADING_RE = re.compile(
    r"^(?:目\s*录|table\s+of\s+contents|contents|CONTENTS|目\s*次)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# 目录条目典型模式：标题 + 省略号/点线 + 页码
_TOC_ENTRY_RE = re.compile(r"[\.·…]{3,}\s*\d{1,4}\s*$")

# 日期密集行
_DATE_LIKE_RE = re.compile(r"\d{4}[./年-]\d{1,2}(?:[./月-]\d{1,2})?")


class ChunkDenoiser:
    """Chunk 级去噪器：过滤索引阶段产生的噪声分块。"""

    def __init__(
        self,
        *,
        min_meaningful_chars: int = 15,
        header_footer_freq_threshold: int = 3,
        header_footer_max_len: int = 80,
        copyright_max_len: int = 600,
    ) -> None:
        """
        Args:
            min_meaningful_chars: 有效字符数低于此值的 chunk 视为无意义。
            header_footer_freq_threshold: 相同短文本出现次数 >= 此值时判定为页眉/页脚。
            header_footer_max_len: 候选页眉/页脚的最大字符长度。
            copyright_max_len: 版权声明 chunk 的最大字符长度（超过此长度不判定为版权页）。
        """
        self.min_meaningful_chars = min_meaningful_chars
        self.header_footer_freq_threshold = header_footer_freq_threshold
        self.header_footer_max_len = header_footer_max_len
        self.copyright_max_len = copyright_max_len
        self.logger = get_logger(__name__)

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #

    def denoise(self, chunks: list[Document]) -> list[Document]:
        """过滤噪声 chunk，返回清洗后的列表。"""
        if not chunks:
            return chunks

        # 第一轮：收集页眉/页脚指纹
        header_footer_fps = self._detect_header_footer_fingerprints(chunks)

        kept: list[Document] = []
        stats: dict[str, int] = Counter()

        for chunk in chunks:
            text = chunk.page_content or ""
            reason = self._classify_noise(text, header_footer_fps)
            if reason:
                stats[reason] += 1
            else:
                kept.append(chunk)

        total_removed = len(chunks) - len(kept)
        if total_removed:
            detail = ", ".join(f"{k}={v}" for k, v in stats.most_common())
            self.logger.info(
                "chunk 去噪完成: %d -> %d (移除 %d: %s)",
                len(chunks), len(kept), total_removed, detail,
            )
        else:
            self.logger.debug("chunk 去噪: 无噪声 chunk")

        return kept

    # ------------------------------------------------------------------ #
    # 噪声分类（返回 None = 保留，否则返回噪声类型字符串）
    # ------------------------------------------------------------------ #

    def _classify_noise(self, text: str, header_footer_fps: set[str]) -> str | None:
        stripped = text.strip()

        # 1. 空白 / 极短
        if not stripped:
            return "empty"

        meaningful = self._count_meaningful_chars(stripped)
        if meaningful < self.min_meaningful_chars:
            # 但保留表格行和代码片段
            if not self._looks_like_data(stripped):
                return "too_short"

        # 2. 纯页码
        if _PAGE_NUM_RE.match(stripped):
            return "page_number"

        # 3. 页眉/页脚重复短文本
        fp = self._fingerprint(stripped)
        if fp and fp in header_footer_fps:
            return "header_footer"

        # 4. 目录页
        if self._is_toc(stripped):
            return "toc"

        # 5. 版权/免责声明
        if self._is_copyright_boilerplate(stripped):
            return "copyright"

        # 6. 乱码
        if self._is_garbled(stripped):
            return "garbled"

        return None

    # ------------------------------------------------------------------ #
    # 页眉/页脚检测
    # ------------------------------------------------------------------ #

    def _detect_header_footer_fingerprints(self, chunks: list[Document]) -> set[str]:
        """统计高频重复短文本，判定为页眉/页脚。"""
        counter: Counter[str] = Counter()
        for chunk in chunks:
            text = (chunk.page_content or "").strip()
            if not text or len(text) > self.header_footer_max_len:
                continue
            fp = self._fingerprint(text)
            if fp:
                counter[fp] += 1

        return {
            fp for fp, count in counter.items()
            if count >= self.header_footer_freq_threshold
        }

    @staticmethod
    def _fingerprint(text: str) -> str:
        """生成用于页眉/页脚匹配的规范化指纹。"""
        # 去除数字（页码）、空白、常见分隔符后比较
        normalized = re.sub(r"[\d\s\-—–|/\\·.。]+", "", text.strip().lower())
        return normalized if len(normalized) >= 4 else ""

    # ------------------------------------------------------------------ #
    # 目录页检测
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_toc(text: str) -> bool:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return False

        # 明确的目录标题
        if _TOC_HEADING_RE.match(lines[0]):
            return True

        # 目录条目模式：标题 ... 页码
        if len(lines) >= 4:
            toc_lines = sum(1 for line in lines if _TOC_ENTRY_RE.search(line))
            if toc_lines / len(lines) >= 0.5:
                return True

        # 短行密集 + 大量数字结尾（类似目录）
        if len(lines) >= 6:
            short = sum(1 for line in lines if len(line) <= 60)
            num_end = sum(1 for line in lines if re.search(r"\d{1,4}\s*$", line))
            if short / len(lines) >= 0.8 and num_end / len(lines) >= 0.5:
                return True

        return False

    # ------------------------------------------------------------------ #
    # 版权/免责声明检测
    # ------------------------------------------------------------------ #

    def _is_copyright_boilerplate(self, text: str) -> bool:
        if len(text) > self.copyright_max_len:
            return False
        matches = _COPYRIGHT_RE.findall(text)
        # 至少出现 1 个关键词 且 文本较短
        return len(matches) >= 1 and len(text) <= self.copyright_max_len

    # ------------------------------------------------------------------ #
    # 乱码检测
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_garbled(text: str) -> bool:
        total = len(text)
        if total == 0:
            return True

        # 替换字符占比
        if text.count("\ufffd") / total > 0.05:
            return True

        # 控制字符占比
        ctrl = sum(
            1 for ch in text
            if unicodedata.category(ch).startswith("C") and ch not in "\n\r\t"
        )
        if ctrl / total > 0.1:
            return True

        # 经典乱码模式
        for pat in ("锟斤拷", "烫烫烫", "屯屯屯", "\x00"):
            if pat in text:
                return True

        return False

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #

    @staticmethod
    def _count_meaningful_chars(text: str) -> int:
        """统计有意义字符数（中文、字母、数字）。"""
        return sum(
            1 for ch in text
            if ch.isalnum() or unicodedata.category(ch).startswith("Lo")
        )

    @staticmethod
    def _looks_like_data(text: str) -> bool:
        """判断短文本是否像数据（表格行、代码等），不应被过滤。"""
        # 包含管道符（表格行）或大量数字/符号
        if "|" in text and text.count("|") >= 2:
            return True
        # 代码特征
        if any(kw in text for kw in ("def ", "class ", "import ", "return ", "func ", "var ", "const ")):
            return True
        return False
