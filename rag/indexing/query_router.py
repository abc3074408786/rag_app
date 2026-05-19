# -*- coding: utf-8 -*-
"""
查询路由器

功能：根据查询特征选择最优检索策略（向量/BM25/混合/精确匹配）。
通过分析查询文本的长度、特殊字符、数字、术语数量等特征，
智能决策使用哪种检索策略以获得最佳召回效果。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.config import RagConfig
from rag.utils.logger import get_logger


@dataclass
class QueryFeatures:
    """查询特征提取结果

    Attributes:
        length: 查询文本的字符长度
        has_special_chars: 是否包含特殊字符（如编号、代码片段中的符号）
        has_numbers: 是否包含数字（如编号、版本号等）
        term_count: 分词后的有效词项数量（按空格和中文分词近似）
        is_question: 是否为疑问句（包含问号或疑问词）
    """
    length: int = 0                      # 查询文本长度
    has_special_chars: bool = False       # 是否包含特殊字符
    has_numbers: bool = False             # 是否包含数字
    term_count: int = 0                   # 有效词项数量
    is_question: bool = False             # 是否为疑问句


@dataclass
class RouteDecision:
    """路由决策结果

    Attributes:
        strategy: 选定的检索策略名称，可选值：
                  "vector"（向量检索）、"bm25"（关键词检索）、
                  "hybrid"（混合检索）、"exact"（精确匹配）
        weights: 各检索通道的权重配置，如 {"vector": 0.7, "bm25": 0.3}
        reasoning: 路由决策的理由说明（用于日志和调试）
    """
    strategy: str = "hybrid"                          # 检索策略
    weights: dict[str, float] = field(default_factory=dict)  # 检索权重
    reasoning: str = ""                                # 决策理由


class QueryRouter:
    """查询路由器

    分析用户查询的文本特征，自动选择最合适的检索策略。
    支持以下策略：
    - vector: 向量语义检索，适合自然语言描述类查询
    - bm25: BM25 关键词检索，适合包含特定术语或编号的查询
    - hybrid: 混合检索（向量 + BM25），适合大多数通用查询
    - exact: 精确匹配，适合包含精确编号、代码等标识符的查询
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化查询路由器。

        Args:
            config: RAG 全局配置对象，包含默认的检索权重参数。
        """
        self.config = config
        self.logger = get_logger(__name__)

        # 从配置中获取默认权重
        self.default_vector_weight = config.vector_weight
        self.default_bm25_weight = config.bm25_weight

        self.logger.info("查询路由器初始化完成")

    def route(self, query: str) -> RouteDecision:
        """分析查询并返回路由决策。

        根据查询的文本特征，判断最适合的检索策略，
        并返回对应的权重配置和决策理由。

        Args:
            query: 用户输入的查询文本。

        Returns:
            RouteDecision 路由决策对象，包含策略、权重和理由。
        """
        # 提取查询特征
        features = self._analyze_query(query)
        self.logger.info(
            "查询特征: 长度=%d, 特殊字符=%s, 数字=%s, 词项数=%d, 疑问句=%s",
            features.length,
            features.has_special_chars,
            features.has_numbers,
            features.term_count,
            features.is_question,
        )

        # 依次判断各检索策略的适用性
        if self._should_use_exact(features):
            decision = RouteDecision(
                strategy="exact",
                weights={"vector": 0.2, "bm25": 0.8},
                reasoning="查询包含精确标识符（编号/代码），优先使用精确匹配策略",
            )
        elif self._should_use_hybrid(features):
            decision = RouteDecision(
                strategy="hybrid",
                weights={
                    "vector": self.default_vector_weight,
                    "bm25": self.default_bm25_weight,
                },
                reasoning="查询特征适合混合检索，兼顾语义理解和关键词匹配",
            )
        elif self._should_use_bm25(features):
            decision = RouteDecision(
                strategy="bm25",
                weights={"vector": 0.1, "bm25": 0.9},
                reasoning="查询包含专业术语或关键词，优先使用BM25词法检索",
            )
        elif self._should_use_vector(features):
            decision = RouteDecision(
                strategy="vector",
                weights={"vector": 0.9, "bm25": 0.1},
                reasoning="查询为自然语言描述，优先使用向量语义检索",
            )
        else:
            # 默认使用混合检索
            decision = RouteDecision(
                strategy="hybrid",
                weights={
                    "vector": self.default_vector_weight,
                    "bm25": self.default_bm25_weight,
                },
                reasoning="无法明确判断查询类型，使用默认混合检索策略",
            )

        self.logger.info("路由决策: 策略=%s, 理由=%s", decision.strategy, decision.reasoning)
        return decision

    def _analyze_query(self, query: str) -> QueryFeatures:
        """提取查询文本的特征信息。

        分析查询的长度、是否包含特殊字符/数字、
        有效词项数量、是否为疑问句等特征。

        Args:
            query: 用户输入的查询文本。

        Returns:
            QueryFeatures 查询特征数据类。
        """
        features = QueryFeatures()

        # 查询文本长度
        features.length = len(query)

        # 是否包含特殊字符（如连字符、下划线、斜杠、点号等，排除常见标点）
        special_char_pattern = r"[-_/@\\#\$%\^&\*\+=\[\]\{\}\|<>~`]"
        features.has_special_chars = bool(re.search(special_char_pattern, query))

        # 是否包含数字
        features.has_numbers = bool(re.search(r"\d", query))

        # 是否为疑问句（包含中文/英文问号，或常见疑问词）
        question_words = ["什么", "如何", "怎么", "为什么", "哪", "多少", "是否",
                          "what", "how", "why", "when", "where", "which", "who"]
        features.is_question = (
            "？" in query
            or "?" in query
            or any(word in query.lower() for word in question_words)
        )

        # 估算词项数量：中文按字符数近似，英文按空格分词
        # 先统计中文字符数
        chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", query))
        # 再统计英文单词数
        english_words = len(re.findall(r"[a-zA-Z]+", query))
        # 词项数 = 中文字符数 + 英文单词数（中文每个字视为一个词项）
        features.term_count = chinese_chars + english_words

        return features

    def _should_use_vector(self, features: QueryFeatures) -> bool:
        """判断是否适合使用向量检索。

        向量检索适合以下场景：
        - 查询为自然语言描述（较长文本）
        - 疑问句式
        - 词项数量较多（语义丰富的查询）

        Args:
            features: 查询特征对象。

        Returns:
            是否推荐使用向量检索。
        """
        # 疑问句且长度适中，适合向量检索
        if features.is_question and features.length > 5:
            return True

        # 词项数量较多，语义信息丰富，适合向量检索
        if features.term_count >= 6 and not features.has_special_chars:
            return True

        return False

    def _should_use_bm25(self, features: QueryFeatures) -> bool:
        """判断是否适合使用 BM25 关键词检索。

        BM25 检索适合以下场景：
        - 查询较短（关键词式查询）
        - 包含专业术语
        - 不包含特殊字符

        Args:
            features: 查询特征对象。

        Returns:
            是否推荐使用 BM25 检索。
        """
        # 短查询（关键词式），适合 BM25
        if features.length <= 10 and features.term_count <= 4:
            return True

        # 包含数字但不包含特殊字符，可能是术语编号类查询
        if features.has_numbers and not features.has_special_chars and features.length <= 20:
            return True

        return False

    def _should_use_hybrid(self, features: QueryFeatures) -> bool:
        """判断是否需要使用混合检索。

        混合检索适合以下场景：
        - 查询长度中等，既有语义信息又有关键词
        - 同时包含中文和英文
        - 特征不明显偏向单一检索方式

        Args:
            features: 查询特征对象。

        Returns:
            是否推荐使用混合检索。
        """
        # 中等长度查询，且不是纯关键词也不是纯自然语言
        if 10 < features.length <= 50 and 3 <= features.term_count <= 15:
            return True

        # 同时包含数字和疑问句，可能需要混合检索
        if features.has_numbers and features.is_question:
            return True

        return False

    def _should_use_exact(self, features: QueryFeatures) -> bool:
        """判断是否需要使用精确匹配策略。

        精确匹配适合以下场景：
        - 查询包含特殊字符（如编号格式 GB/T 1234-2020）
        - 查询包含代码片段或标识符
        - 查询以数字+特殊字符为主

        Args:
            features: 查询特征对象。

        Returns:
            是否推荐使用精确匹配策略。
        """
        # 包含特殊字符且长度较短，可能是编号/代码查询
        if features.has_special_chars and features.length <= 30:
            return True

        # 包含特殊字符和数字，很可能是编号或版本号
        if features.has_special_chars and features.has_numbers:
            return True

        return False
