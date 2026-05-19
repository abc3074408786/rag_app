# -*- coding: utf-8 -*-
"""
检索结果优化器

功能：对检索结果进行去重、多样性重排、阈值过滤。
通过多步优化流程提升检索结果的质量和多样性，
确保最终返回给生成模块的文档片段既相关又多样。
"""

from __future__ import annotations

import math
from typing import Any

from rag.config import RagConfig
from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger


class ResultOptimizer:
    """检索结果优化器

    提供以下优化能力：
    1. 基于 chunk_id 的结果去重
    2. 基于 MMR（Maximal Marginal Relevance）的多样性重排
    3. 基于相关性分数的阈值过滤
    4. 综合优化流水线（按顺序执行上述步骤）
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化检索结果优化器。

        Args:
            config: RAG 全局配置对象，包含检索和优化相关参数。
        """
        self.config = config
        self.logger = get_logger(__name__)

        # MMR 多样性参数：lambda_param 越大越偏向相关性，越小越偏向多样性
        # 默认 0.5 表示相关性和多样性各占一半
        self.mmr_lambda: float = 0.5

        # 默认最低分数阈值（低于此分数的结果将被过滤）
        self.default_min_score: float = 0.0

        self.logger.info("检索结果优化器初始化完成")

    def optimize(
        self,
        results: list[RetrievalItem],
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievalItem]:
        """综合优化流程：去重 -> 阈值过滤 -> 多样性重排。

        按固定顺序执行以下优化步骤：
        1. 基于 chunk_id 去重，移除重复的文档块
        2. 按分数阈值过滤，移除相关性过低的结果
        3. MMR 多样性重排，确保结果覆盖面广

        Args:
            results: 原始检索结果列表。
            query: 用户查询文本（用于 MMR 计算）。
            top_k: 最终保留的结果数量，默认使用配置中的 final_top_k。
            min_score: 最低相关性分数阈值，默认使用 default_min_score。

        Returns:
            经过综合优化后的检索结果列表。
        """
        if not results:
            return []

        # 使用配置中的默认值
        if top_k is None:
            top_k = self.config.final_top_k
        if min_score is None:
            min_score = self.default_min_score

        self.logger.info("开始综合优化: 输入 %d 条结果, top_k=%d, min_score=%.2f", len(results), top_k, min_score)

        # 第一步：去重
        deduped = self.deduplicate(results)
        self.logger.info("去重后剩余 %d 条结果", len(deduped))

        # 第二步：分数阈值过滤
        filtered = self.filter_by_threshold(deduped, min_score)
        self.logger.info("阈值过滤后剩余 %d 条结果", len(filtered))

        # 第三步：MMR 多样性重排
        diversified = self.diversify(filtered, top_k)
        self.logger.info("多样性重排后保留 %d 条结果", len(diversified))

        return diversified

    def deduplicate(self, results: list[RetrievalItem]) -> list[RetrievalItem]:
        """基于 chunk_id 对检索结果去重。

        遍历结果列表，保留每个 chunk_id 的首次出现，
        移除后续重复的文档块。

        Args:
            results: 待去重的检索结果列表。

        Returns:
            去重后的检索结果列表。
        """
        if not results:
            return []

        seen_ids: set[str] = set()
        deduped: list[RetrievalItem] = []

        for item in results:
            # 从文档元数据中获取 chunk_id
            chunk_id = item.document.metadata.get("chunk_id")
            if chunk_id is None:
                # 如果没有 chunk_id，使用文档内容的哈希作为唯一标识
                chunk_id = str(hash(item.document.page_content))

            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                deduped.append(item)

        removed_count = len(results) - len(deduped)
        if removed_count > 0:
            self.logger.info("去重移除了 %d 条重复结果", removed_count)

        return deduped

    def diversify(self, results: list[RetrievalItem], top_k: int) -> list[RetrievalItem]:
        """MMR（Maximal Marginal Relevance）多样性重排。

        在保证相关性的前提下，尽可能选择与已选文档差异较大的文档，
        从而提升结果集的多样性和覆盖面。

        算法流程：
        1. 选择与查询最相关的文档作为第一个结果
        2. 迭代选择 MMR 分数最高的文档：
           MMR = lambda * 相关性 - (1 - lambda) * 最大相似度
           其中最大相似度是该文档与所有已选文档中的最大相似度

        Args:
            results: 待重排的检索结果列表（已按相关性排序）。
            top_k: 最终保留的结果数量。

        Returns:
            经过多样性重排后的检索结果列表。
        """
        if not results or top_k <= 0:
            return []

        # 如果结果数量不超过 top_k，直接返回
        if len(results) <= top_k:
            return results

        # 提取文档嵌入向量（如果有的话）
        doc_embeddings = self._extract_embeddings(results)

        # 如果没有嵌入向量，退化为直接截取 top_k
        if not doc_embeddings:
            self.logger.warning("文档缺少嵌入向量，MMR 退化为直接截取")
            return results[:top_k]

        # 构建查询嵌入（使用第一个文档的嵌入作为查询的近似表示，
        # 因为此时可能没有查询嵌入，使用相关性排序的分数作为替代）
        # 使用 MMR 算法选择 top_k 个文档
        selected_indices = self._compute_mmr(
            query_embedding=[],  # 查询嵌入留空，使用分数作为相关性
            doc_embeddings=doc_embeddings,
            lambda_param=self.mmr_lambda,
            scores=[item.score for item in results],
            top_k=top_k,
        )

        return [results[i] for i in selected_indices]

    def filter_by_threshold(
        self,
        results: list[RetrievalItem],
        min_score: float,
    ) -> list[RetrievalItem]:
        """基于相关性分数的阈值过滤。

        移除分数低于指定阈值的所有检索结果。

        Args:
            results: 待过滤的检索结果列表。
            min_score: 最低相关性分数阈值。

        Returns:
            过滤后的检索结果列表。
        """
        if not results:
            return []

        filtered = [item for item in results if item.score >= min_score]
        removed_count = len(results) - len(filtered)

        if removed_count > 0:
            self.logger.info(
                "阈值过滤移除了 %d 条低分结果（阈值: %.4f）",
                removed_count,
                min_score,
            )

        return filtered

    def _compute_mmr(
        self,
        query_embedding: list[float],
        doc_embeddings: list[list[float]],
        lambda_param: float,
        scores: list[float] | None = None,
        top_k: int | None = None,
    ) -> list[int]:
        """MMR（Maximal Marginal Relevance）计算。

        在相关性和多样性之间取得平衡，选择既相关又多样化的文档子集。

        MMR 分数计算公式：
        MMR(D_i) = lambda * Sim(D_i, Q) - (1 - lambda) * max_{D_j in S} Sim(D_i, D_j)

        其中：
        - D_i 是候选文档
        - Q 是查询
        - S 是已选文档集合
        - Sim 是余弦相似度
        - lambda 控制相关性与多样性的权衡

        Args:
            query_embedding: 查询文本的嵌入向量。
            doc_embeddings: 所有候选文档的嵌入向量列表。
            lambda_param: 相关性权重参数（0~1），越大越偏向相关性。
            scores: 可选的预计算相关性分数列表（当没有查询嵌入时使用）。
            top_k: 要选择的文档数量，默认为全部。

        Returns:
            被选中的文档在原始列表中的索引列表。
        """
        n = len(doc_embeddings)
        if n == 0:
            return []

        if top_k is None:
            top_k = n

        # 预计算所有文档对之间的余弦相似度
        sim_matrix = self._compute_similarity_matrix(doc_embeddings)

        # 计算每个文档与查询的相关性分数
        if query_embedding and scores is None:
            relevance = [
                self._cosine_similarity(query_embedding, emb)
                for emb in doc_embeddings
            ]
        elif scores is not None:
            # 使用预计算的分数（归一化到 0~1）
            max_score = max(scores) if scores else 1.0
            if max_score == 0:
                max_score = 1.0
            relevance = [s / max_score for s in scores]
        else:
            # 没有查询嵌入也没有预计算分数，使用均匀分布
            relevance = [1.0] * n

        # 贪心选择：每次选择 MMR 分数最高的文档
        selected: list[int] = []
        remaining = set(range(n))

        for _ in range(min(top_k, n)):
            best_idx = -1
            best_mmr = -math.inf

            for idx in remaining:
                # 相关性部分
                rel_score = relevance[idx]

                # 多样性部分：与已选文档的最大相似度
                if selected:
                    max_sim = max(sim_matrix[idx][j] for j in selected)
                else:
                    max_sim = 0.0

                # MMR 分数 = lambda * 相关性 - (1 - lambda) * 最大相似度
                mmr_score = lambda_param * rel_score - (1 - lambda_param) * max_sim

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

            selected.append(best_idx)
            remaining.remove(best_idx)

        return selected

    @staticmethod
    def _extract_embeddings(results: list[RetrievalItem]) -> list[list[float]]:
        """从检索结果中提取文档嵌入向量。

        尝试从文档元数据中获取嵌入向量，
        如果不存在则返回空列表。

        Args:
            results: 检索结果列表。

        Returns:
            嵌入向量列表，每个元素是一个浮点数向量。
        """
        embeddings: list[list[float]] = []

        for item in results:
            # 尝试从元数据中获取嵌入向量
            embedding = item.document.metadata.get("embedding")
            if embedding is not None and isinstance(embedding, list):
                embeddings.append(embedding)
            else:
                # 没有嵌入向量，返回空列表表示无法进行 MMR
                return []

        return embeddings

    @staticmethod
    def _compute_similarity_matrix(embeddings: list[list[float]]) -> list[list[float]]:
        """计算嵌入向量之间的余弦相似度矩阵。

        Args:
            embeddings: 嵌入向量列表。

        Returns:
            n x n 的相似度矩阵，其中 sim_matrix[i][j] 表示第 i 和第 j 个向量的余弦相似度。
        """
        n = len(embeddings)
        # 预计算每个向量的模长
        norms = [math.sqrt(sum(x * x for x in emb)) for emb in embeddings]

        matrix: list[list[float]] = []
        for i in range(n):
            row: list[float] = []
            for j in range(n):
                if norms[i] == 0 or norms[j] == 0:
                    row.append(0.0)
                else:
                    # 余弦相似度 = 点积 / (模长之积)
                    dot_product = sum(a * b for a, b in zip(embeddings[i], embeddings[j]))
                    sim = dot_product / (norms[i] * norms[j])
                    row.append(sim)
            matrix.append(row)

        return matrix

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """计算两个向量之间的余弦相似度。

        Args:
            vec_a: 向量 A。
            vec_b: 向量 B。

        Returns:
            余弦相似度值，范围 [-1, 1]。
        """
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(x * x for x in vec_a))
        norm_b = math.sqrt(sum(x * x for x in vec_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)
