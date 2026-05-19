# -*- coding: utf-8 -*-
"""
文档质量评估器模块

功能：评估解析后文档的质量，过滤低质量内容。
通过多维度评分机制（文本长度、信息密度、特殊字符比例、乱码检测等）
对每个文档进行质量打分，帮助在索引构建前过滤掉无价值的文档块。
"""

from __future__ import annotations

import re
import unicodedata # 导入 Unicode 数据库模块

from langchain_core.documents import Document # 导入 langchain 文档对象

from rag.utils.logger import get_logger # 导入日志记录器函数


class DocumentQualityScorer:
    """文档质量评估器：对解析后的文档进行多维度质量评分。

    评分维度包括：
    - 文本长度是否适中（过短或过长均扣分）
    - 信息密度（中文字符、数字、标点等有效内容的占比）
    - 特殊字符和乱码比例
    - 重复内容检测
    """

    def __init__(self) -> None:
        """初始化文档质量评估器。"""
        self.logger = get_logger(__name__)

    def score(self, document: Document) -> float:
        """评估单个文档的质量得分。

        综合文本质量、乱码检测等多个维度计算最终得分。

        Args:
            document: 待评估的 langchain Document 对象。

        Returns:
            质量得分，范围 0.0 ~ 1.0，越高表示质量越好。
        """
        text = document.page_content

        # 空文档直接返回零分
        if not text or not text.strip():
            return 0.0

        # 检测乱码文本，乱码文档直接返回极低分
        if self._is_garbled(text):
            self.logger.debug("检测到乱码文档，来源: %s", document.metadata.get("source", "unknown"))
            return 0.05

        # 计算文本质量得分
        text_score = self._text_quality(text)

        return text_score

    def score_batch(self, documents: list[Document]) -> list[tuple[Document, float]]:
        """批量评估文档质量。

        Args:
            documents: 待评估的 Document 对象列表。

        Returns:
            元组列表，每个元组包含 (Document, 质量得分)。
        """
        results: list[tuple[Document, float]] = []
        for doc in documents:
            score = self.score(doc)
            results.append((doc, score))
        return results

    def _text_quality(self, text: str) -> float:
        """评估文本质量（多维度综合评分）。

        评分维度：
        1. 长度得分：文本长度是否在合理范围内
        2. 信息密度得分：有效字符（中文、字母、数字）占总字符的比例
        3. 特殊字符惩罚：特殊字符（控制字符、替换字符等）占比过高则扣分
        4. 重复内容惩罚：连续重复内容过多则扣分

        Args:
            text: 待评估的文本字符串。

        Returns:
            综合质量得分，范围 0.0 ~ 1.0。
        """
        total_chars = len(text)
        if total_chars == 0:
            return 0.0

        # ---- 维度1：长度得分 ----
        length_score = self._score_length(total_chars)

        # ---- 维度2：信息密度得分 ----
        density_score = self._score_density(text)

        # ---- 维度3：特殊字符惩罚 ----
        special_penalty = self._score_special_chars(text)

        # ---- 维度4：重复内容惩罚 ----
        repeat_penalty = self._score_repetition(text)

        # 加权综合得分
        final_score = (
            length_score * 0.15
            + density_score * 0.40
            + special_penalty * 0.20
            + repeat_penalty * 0.25
        )

        # 确保得分在 [0, 1] 范围内
        return max(0.0, min(1.0, final_score))

    def _is_garbled(self, text: str) -> bool:
        """检测文本是否为乱码。

        判断标准：
        - 替换字符（U+FFFD）占比过高
        - 连续的不可打印控制字符
        - 常见乱码模式（如 "锟斤拷"、"烫烫烫" 等）

        Args:
            text: 待检测的文本字符串。

        Returns:
            若判定为乱码则返回 True，否则返回 False。
        """
        total = len(text)
        if total == 0:
            return True

        # 检测替换字符占比
        replacement_count = text.count("\ufffd")
        if total > 0 and replacement_count / total > 0.05:
            return True

        # 检测控制字符占比（排除常见的空白字符）
        control_chars = sum(
            1 for ch in text
            if unicodedata.category(ch).startswith("C") and ch not in "\n\r\t"
        )
        if total > 0 and control_chars / total > 0.1:
            return True

        # 检测常见乱码模式
        garbled_patterns = [
            "锟斤拷",    # GBK 编码错误产生的经典乱码
            "烫烫烫",    # 未初始化内存的常见填充值
            "屯屯屯",    # 另一种未初始化内存填充值
            "\x00",      # 空字节
        ]
        for pattern in garbled_patterns:
            if pattern in text:
                return True

        return False

    def filter_by_quality(
        self,
        documents: list[Document],
        threshold: float = 0.3,
    ) -> list[Document]:
        """根据质量阈值过滤低质量文档。

        Args:
            documents: 待过滤的 Document 对象列表。
            threshold: 质量得分阈值，低于此值的文档将被过滤掉，默认 0.3。

        Returns:
            过滤后的高质量 Document 列表。
        """
        filtered: list[Document] = []
        total = len(documents)
        removed = 0

        for doc in documents:
            score = self.score(doc)
            if score >= threshold:
                filtered.append(doc)
            else:
                removed += 1
                self.logger.debug(
                    "过滤低质量文档，得分=%.2f，来源=%s",
                    score,
                    doc.metadata.get("source", "unknown"),
                )

        self.logger.info(
            "文档质量过滤完成：总数=%d，保留=%d，过滤=%d，阈值=%.2f",
            total,
            len(filtered),
            removed,
            threshold,
        )
        return filtered

    @staticmethod
    def _score_length(length: int) -> float:
        """评估文本长度得分。

        理想长度范围为 50 ~ 5000 字符：
        - 在理想范围内得满分
        - 过短（< 20 字符）或过长（> 10000 字符）得低分
        - 中间区域线性过渡

        Args:
            length: 文本字符数。

        Returns:
            长度得分，范围 0.0 ~ 1.0。
        """
        if length < 10:
            return 0.1
        elif length < 50:
            # 10 ~ 50 字符：线性从 0.1 增长到 1.0
            return 0.1 + 0.9 * (length - 10) / 40
        elif length <= 5000:
            # 50 ~ 5000 字符：满分
            return 1.0
        elif length <= 10000:
            # 5000 ~ 10000 字符：线性从 1.0 下降到 0.5
            return 1.0 - 0.5 * (length - 5000) / 5000
        else:
            # 超过 10000 字符：固定低分
            return 0.3

    @staticmethod
    def _score_density(text: str) -> float:
        """评估文本信息密度得分。

        统计有效字符（中文字符、字母、数字、中文标点）占总字符的比例。

        Args:
            text: 待评估的文本字符串。

        Returns:
            信息密度得分，范围 0.0 ~ 1.0。
        """
        total = len(text)
        if total == 0:
            return 0.0

        # 统计有效字符数
        effective = 0
        for ch in text:
            # 中文字符（CJK 统一汉字）
            if "\u4e00" <= ch <= "\u9fff":
                effective += 1
            # 字母和数字
            elif ch.isalnum():
                effective += 1
            # 中文标点符号
            elif ch in "，。！？；：""''【】（）《》、—…·":
                effective += 1
            # 英文标点
            elif ch in ".,!?;:'\"()-[]{}":
                effective += 1
            # 换行和空白（适度空白是正常的）
            elif ch in " \n\r\t":
                effective += 0.2  # 空白字符按 0.2 权重计算

        density = effective / total
        # 信息密度映射到得分：密度 > 0.5 即可认为良好
        return min(1.0, density / 0.6)

    @staticmethod
    def _score_special_chars(text: str) -> float:
        """评估特殊字符惩罚得分。

        统计特殊字符（非打印字符、替换字符等）的占比，
        占比越高得分越低。

        Args:
            text: 待评估的文本字符串。

        Returns:
            特殊字符得分，范围 0.0 ~ 1.0（1.0 表示无特殊字符）。
        """
        total = len(text)
        if total == 0:
            return 1.0

        special_count = 0
        for ch in text:
            # 替换字符
            if ch == "\ufffd":
                special_count += 1
            # 控制字符（排除常见空白）
            elif unicodedata.category(ch).startswith("C") and ch not in "\n\r\t":
                special_count += 1
            # 连续的非常见 Unicode 私有区字符
            elif "\ue000" <= ch <= "\uf8ff":
                special_count += 1

        ratio = special_count / total
        # 特殊字符占比越高，得分越低
        return max(0.0, 1.0 - ratio * 10)

    @staticmethod
    def _score_repetition(text: str) -> float:
        """评估文本重复内容得分。

        检测文本中是否存在大量重复的短语或句子，
        重复内容越多得分越低。

        Args:
            text: 待评估的文本字符串。

        Returns:
            重复内容得分，范围 0.0 ~ 1.0（1.0 表示无重复）。
        """
        if len(text) < 20:
            return 1.0

        # 将文本按标点和空白分割为词元
        tokens = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+|[0-9]+", text)
        if len(tokens) < 3:
            return 1.0

        # 使用滑动窗口检测连续重复的 n-gram（n=3）
        repeat_count = 0
        total_ngrams = 0

        for i in range(len(tokens) - 2):
            ngram = tuple(tokens[i:i + 3])
            total_ngrams += 1

            # 检查该 n-gram 是否在后续位置重复出现
            remaining = tuple(tokens[i + 1:])
            # 在剩余词元中查找相同 n-gram
            for j in range(len(remaining) - 2):
                if remaining[j:j + 3] == ngram:
                    repeat_count += 1
                    break  # 每个 n-gram 只计一次重复

        if total_ngrams == 0:
            return 1.0

        # 重复比例
        repeat_ratio = repeat_count / total_ngrams
        # 重复比例越高，得分越低
        return max(0.0, 1.0 - repeat_ratio * 5)
