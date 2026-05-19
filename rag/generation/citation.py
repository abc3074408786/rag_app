# -*- coding: utf-8 -*-
"""
引用追溯器

功能：验证生成答案中的引用标记与检索上下文的对应关系。
确保 RAG 系统生成的答案中的引用标记（如 [1]、[2]）
能够正确追溯到原始检索文档，提高答案的可信度和可验证性。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rag.utils.logger import get_logger


@dataclass
class CitationReport:
    """引用验证报告数据结构。

    Attributes:
        total_citations:  答案中引用标记的总数
        valid_citations:  有效引用的数量（能在上下文中找到对应来源）
        invalid_citations: 无效引用列表，每项包含标记编号和详情
        reference_text:   构建的参考文献列表文本
    """

    total_citations: int = 0
    valid_citations: int = 0
    invalid_citations: list[dict] = field(default_factory=list)
    reference_text: str = ""


class CitationTracker:
    """引用追溯器。

    负责从生成的答案中提取引用标记，
    验证这些引用是否与提供的检索上下文一致，
    并生成结构化的参考文献列表。
    """

    def __init__(self) -> None:
        """初始化引用追溯器。"""
        # 模块级日志记录器
        self.logger = get_logger(__name__)
        # 引用标记的正则表达式模式，匹配 [数字] 格式
        self._citation_pattern = re.compile(r"\[(\d+)\]")
        self._source_pattern = re.compile(r"\[(?:来源|出处|参考|source)[：:]\s*([^\]]+)\]", re.IGNORECASE)
        self._source_inline_pattern = re.compile(r"source=([^\]\n]+?)(?:\s+page=([^\]\n]+))?(?=\]|$)", re.IGNORECASE)

    def extract_citations(self, answer: str) -> list[dict]:
        """从答案中提取引用标记。

        同时识别两类引用：
        - [1] 这种编号引用
        - [来源: xxx] / [source: xxx] 这种 source 引用

        Args:
            answer: LLM 生成的答案文本

        Returns:
            引用信息列表，每项包含：
            - mark: 引用标记文本
            - number: 引用编号（如果有）
            - source: source 文本（如果有）
            - position: 在答案中的字符位置
        """
        if not answer:
            return []

        citations: list[dict] = []

        # 查找所有匹配的编号引用
        for match in self._citation_pattern.finditer(answer):
            citations.append(
                {
                    "mark": match.group(0),
                    "number": int(match.group(1)),
                    "source": None,
                    "position": match.start(),
                }
            )

        # 查找 source 引用
        for match in self._source_pattern.finditer(answer):
            citations.append(
                {
                    "mark": match.group(0),
                    "number": None,
                    "source": match.group(1).strip(),
                    "position": match.start(),
                }
            )

        # 查找 inline source=... page=... 引用
        for match in self._source_inline_pattern.finditer(answer):
            source_text = match.group(1).strip()
            page_text = (match.group(2) or "").strip()
            normalized = f"source={source_text} page={page_text}".strip()
            citations.append(
                {
                    "mark": match.group(0),
                    "number": None,
                    "source": normalized,
                    "position": match.start(),
                }
            )

        self.logger.debug("从答案中提取到 %d 个引用标记", len(citations))
        return citations

    def verify_citations(
        self, answer: str, context_blocks: list
    ) -> CitationReport:
        """验证引用是否有效。

        检查答案中的每个引用标记是否能在提供的上下文块中
        找到对应来源，生成详细的验证报告。

        Args:
            answer:         LLM 生成的答案文本
            context_blocks: 上下文块列表（ContextBlock 或类似结构）

        Returns:
            CitationReport 引用验证报告
        """
        citations = self.extract_citations(answer)

        max_valid_number = len(context_blocks)
        valid_sources = self._build_valid_source_tokens(context_blocks)

        used_numbers = set()
        invalid: list[dict] = []
        valid_count = 0

        for citation in citations:
            number = citation.get("number")
            source_text = citation.get("source")

            if number is not None:
                used_numbers.add(number)
                if 1 <= number <= max_valid_number:
                    valid_count += 1
                else:
                    invalid.append(
                        {
                            "mark": f"[{number}]",
                            "number": number,
                            "reason": (
                                f"引用编号 {number} 超出有效范围 [1, {max_valid_number}]"
                            ),
                        }
                    )
                continue

            if source_text:
                normalized_source = self._normalize_source_token(source_text)
                if normalized_source in valid_sources:
                    valid_count += 1
                else:
                    invalid.append(
                        {
                            "mark": citation.get("mark", ""),
                            "source": source_text,
                            "reason": f"引用 source '{source_text}' 未能在检索上下文中匹配",
                        }
                    )

        reference_text = self.build_reference_list(context_blocks)

        report = CitationReport(
            total_citations=len(citations),
            valid_citations=valid_count,
            invalid_citations=invalid,
            reference_text=reference_text,
        )

        self.logger.info(
            "引用验证完成：总计 %d 个引用，%d 个有效，%d 个无效",
            report.total_citations,
            report.valid_citations,
            len(report.invalid_citations),
        )

        return report

    def build_reference_list(self, context_blocks: list) -> str:
        """构建参考文献列表。

        统一输出 source 风格的引用，便于和生成阶段的格式一致。

        Args:
            context_blocks: 上下文块列表（ContextBlock 或类似结构）

        Returns:
            格式化的参考文献列表字符串
        """
        if not context_blocks:
            return ""

        references: list[str] = []

        for idx, block in enumerate(context_blocks, start=1):
            source, page, relative_path = self._extract_block_metadata(block)
            display_name = relative_path or (Path(source).name if source and source != "unknown" else "未知来源")
            references.append(f"[{idx}] source={display_name} page={page}")

        return "\n".join(references)

    @staticmethod
    def _extract_block_metadata(block: object) -> tuple[str, str, str]:
        if hasattr(block, "source"):
            source = block.source
            page = block.page if hasattr(block, "page") else "na"
            relative_path = getattr(block, "relative_path", "")
        elif hasattr(block, "document"):
            meta = block.document.metadata
            source = meta.get("source", "unknown")
            page = meta.get("page", "na")
            relative_path = meta.get("relative_path", "")
        else:
            source = "unknown"
            page = "na"
            relative_path = ""
        return source, page, relative_path

    def _build_valid_source_tokens(self, context_blocks: list) -> set[str]:
        tokens: set[str] = set()
        for block in context_blocks:
            source, page, relative_path = self._extract_block_metadata(block)
            file_name = Path(source).name if source and source != "unknown" else "unknown"
            display_name = relative_path or file_name
            tokens.add(display_name)
            tokens.add(f"source={display_name} page={page}")
            tokens.add(f"{display_name} (page={page})")
            tokens.add(self._normalize_source_token(f"source={display_name} page={page}"))
        return {t for t in tokens if t}

    @staticmethod
    def _normalize_source_token(token: str) -> str:
        token = token.strip()
        token = re.sub(r"\s+", " ", token)
        return token

