# -*- coding: utf-8 -*-
"""
检索模块单元测试

测试 rag.retrieval 模块的核心功能：
- HybridRetriever 混合检索
- MetadataFilter 元数据过滤
- ResultOptimizer 结果优化
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


class TestHybridRetriever:
    """HybridRetriever 混合检索器测试类"""

    def test_rrf融合排序(self, rag_config):
        """测试 RRF（Reciprocal Rank Fusion）融合排序算法"""
        from rag.retrieval.hybrid import HybridRetriever

        # 使用 mock 替代真实的检索后端
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.config = rag_config
        retriever.logger = MagicMock()

        # 构造模拟的向量检索结果
        vector_hits = [
            (Document(page_content="文档A", metadata={"source": "a.txt", "page": "1"}), 0.95),
            (Document(page_content="文档B", metadata={"source": "b.txt", "page": "1"}), 0.85),
            (Document(page_content="文档C", metadata={"source": "c.txt", "page": "1"}), 0.75),
        ]

        # 构造模拟的 BM25 检索结果
        from rag.schemas import RetrievalItem
        bm25_hits = [
            RetrievalItem(
                document=Document(page_content="文档C", metadata={"source": "c.txt", "page": "1"}),
                score=5.0,
                stage="bm25",
            ),
            RetrievalItem(
                document=Document(page_content="文档A", metadata={"source": "a.txt", "page": "1"}),
                score=3.0,
                stage="bm25",
            ),
            RetrievalItem(
                document=Document(page_content="文档D", metadata={"source": "d.txt", "page": "1"}),
                score=1.0,
                stage="bm25",
            ),
        ]

        # 执行 RRF 融合
        fused = retriever._rrf_fuse(vector_hits=vector_hits, bm25_hits=bm25_hits)

        # 文档 A 和 C 在两路检索中都出现，应获得更高融合分数
        assert len(fused) == 4  # A, B, C, D 四个不同文档

        # 融合结果应按分数降序排列
        scores = [item.fused_score for item in fused]
        assert scores == sorted(scores, reverse=True)

    def test_rrf融合去重(self, rag_config):
        """测试 RRF 融合正确处理重复文档"""
        from rag.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.config = rag_config
        retriever.logger = MagicMock()

        # 同一个文档出现在两路检索中
        doc = Document(
            page_content="重复文档",
            metadata={"source": "same.txt", "page": "1", "chunk_id": "same:1:0:abc"},
        )

        vector_hits = [(doc, 0.9)]
        from rag.schemas import RetrievalItem
        bm25_hits = [RetrievalItem(document=doc, score=5.0, stage="bm25")]

        fused = retriever._rrf_fuse(vector_hits=vector_hits, bm25_hits=bm25_hits)

        # 重复文档应合并为一个，分数累加
        assert len(fused) == 1
        # 融合分数应大于单路分数
        assert fused[0].fused_score > 0

    def test_doc_key生成(self):
        """测试文档唯一标识生成"""
        from rag.retrieval.hybrid import HybridRetriever

        # 有 chunk_id 时使用 chunk_id
        doc = Document(
            page_content="测试",
            metadata={"chunk_id": "abc:1:0:hash"},
        )
        key = HybridRetriever._doc_key(doc)
        assert key == "abc:1:0:hash"

        # 无 chunk_id 时使用 source:page:hash
        doc_no_id = Document(
            page_content="测试内容",
            metadata={"source": "test.txt", "page": "1"},
        )
        key_no_id = HybridRetriever._doc_key(doc_no_id)
        assert "test.txt" in key_no_id
        assert "1" in key_no_id

    def test_empty_results_handling(self, rag_config):
        """测试空检索结果的处理"""
        from rag.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.config = rag_config
        retriever.logger = MagicMock()

        # 两路检索都为空
        fused = retriever._rrf_fuse(vector_hits=[], bm25_hits=[])
        assert len(fused) == 0


class TestMetadataFilter:
    """MetadataFilter 元数据过滤器测试类"""

    def test_build_where_clause精确匹配(self):
        """测试构建精确匹配的 where 子句"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({"source": "test.pdf"})
        assert clause == {"source": "test.pdf"}

    def test_build_where_clause_eq操作符(self):
        """测试构建 $eq 操作符的 where 子句"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({"source": {"$eq": "test.pdf"}})
        assert clause == {"source": {"$eq": "test.pdf"}}

    def test_build_where_clause_ne操作符(self):
        """测试构建 $ne 操作符的 where 子句"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({"source": {"$ne": "test.pdf"}})
        assert clause == {"source": {"$ne": "test.pdf"}}

    def test_build_where_clause_in操作符(self):
        """测试构建 $in 操作符的 where 子句"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({"source": {"$in": ["a.pdf", "b.pdf"]}})
        assert clause == {"source": {"$in": ["a.pdf", "b.pdf"]}}

    def test_build_where_clause多条件组合(self):
        """测试构建多条件组合的 where 子句"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({
            "source": "test.pdf",
            "page": {"$gte": "1"},
        })
        assert "$and" in clause
        assert len(clause["$and"]) == 2

    def test_build_where_clause空条件返回空字典(self):
        """测试空过滤条件返回空字典"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        clause = f.build_where_clause({})
        assert clause == {}

    def test_build_where_clause不支持的操作符抛出异常(self):
        """测试不支持的操作符抛出 ValueError"""
        from rag.retrieval.metadata_filter import MetadataFilter

        f = MetadataFilter()
        with pytest.raises(ValueError, match="不支持操作符"):
            f.build_where_clause({"source": {"$regex": "test"}})

    def test_filter_results精确匹配(self):
        """测试检索结果的精确匹配过滤"""
        from rag.retrieval.metadata_filter import MetadataFilter
        from rag.schemas import RetrievalItem

        f = MetadataFilter()
        results = [
            RetrievalItem(
                document=Document(page_content="A", metadata={"source": "a.pdf", "page": "1"}),
                score=0.9,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(page_content="B", metadata={"source": "b.pdf", "page": "2"}),
                score=0.8,
                stage="hybrid",
            ),
        ]

        filtered = f.filter_results(results, {"source": "a.pdf"})
        assert len(filtered) == 1
        assert filtered[0].document.metadata["source"] == "a.pdf"

    def test_filter_results_in操作符(self):
        """测试检索结果的 $in 操作符过滤"""
        from rag.retrieval.metadata_filter import MetadataFilter
        from rag.schemas import RetrievalItem

        f = MetadataFilter()
        results = [
            RetrievalItem(
                document=Document(page_content="A", metadata={"source": "a.pdf"}),
                score=0.9,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(page_content="B", metadata={"source": "b.pdf"}),
                score=0.8,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(page_content="C", metadata={"source": "c.pdf"}),
                score=0.7,
                stage="hybrid",
            ),
        ]

        filtered = f.filter_results(results, {"source": {"$in": ["a.pdf", "c.pdf"]}})
        assert len(filtered) == 2

    def test_filter_results空条件返回全部(self):
        """测试空过滤条件返回全部结果"""
        from rag.retrieval.metadata_filter import MetadataFilter
        from rag.schemas import RetrievalItem

        f = MetadataFilter()
        results = [
            RetrievalItem(
                document=Document(page_content="A", metadata={"source": "a.pdf"}),
                score=0.9,
                stage="hybrid",
            ),
        ]

        filtered = f.filter_results(results, {})
        assert len(filtered) == 1

    def test_evaluate_operator_gt(self):
        """测试 $gt 操作符评估"""
        from rag.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter._evaluate_operator(5, "$gt", 3) is True
        assert MetadataFilter._evaluate_operator(3, "$gt", 5) is False
        assert MetadataFilter._evaluate_operator(None, "$gt", 0) is False

    def test_evaluate_operator_contains(self):
        """测试 $contains 操作符评估"""
        from rag.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter._evaluate_operator("hello world", "$contains", "world") is True
        assert MetadataFilter._evaluate_operator("hello", "$contains", "xyz") is False
        assert MetadataFilter._evaluate_operator(None, "$contains", "test") is False

    def test_evaluate_operator_regex(self):
        """测试 $regex 操作符评估"""
        from rag.retrieval.metadata_filter import MetadataFilter

        assert MetadataFilter._evaluate_operator("file_123.txt", "$regex", r"\d+") is True
        assert MetadataFilter._evaluate_operator("no_digits", "$regex", r"\d+") is False


class TestResultOptimizer:
    """ResultOptimizer 检索结果优化器测试类"""

    def test_去重(self, rag_config):
        """测试基于 chunk_id 的去重功能"""
        from rag.retrieval.result_optimizer import ResultOptimizer
        from rag.schemas import RetrievalItem

        optimizer = ResultOptimizer(rag_config)

        # 创建重复的检索结果（相同 chunk_id）
        doc = Document(
            page_content="重复内容",
            metadata={"chunk_id": "same:1:0:abc", "source": "test.txt"},
        )

        results = [
            RetrievalItem(document=doc, score=0.9, stage="hybrid"),
            RetrievalItem(document=doc, score=0.8, stage="hybrid"),
            RetrievalItem(
                document=Document(
                    page_content="不同内容",
                    metadata={"chunk_id": "other:1:0:def", "source": "other.txt"},
                ),
                score=0.7,
                stage="hybrid",
            ),
        ]

        deduped = optimizer.deduplicate(results)
        assert len(deduped) == 2  # 重复的只保留一个

    def test_阈值过滤(self, rag_config):
        """测试基于分数的阈值过滤"""
        from rag.retrieval.result_optimizer import ResultOptimizer
        from rag.schemas import RetrievalItem

        optimizer = ResultOptimizer(rag_config)

        results = [
            RetrievalItem(
                document=Document(page_content="高", metadata={}),
                score=0.9,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(page_content="中", metadata={}),
                score=0.5,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(page_content="低", metadata={}),
                score=0.1,
                stage="hybrid",
            ),
        ]

        filtered = optimizer.filter_by_threshold(results, min_score=0.4)
        assert len(filtered) == 2  # 0.9 和 0.5 通过

    def test_阈值过滤保留全部(self, rag_config):
        """测试低阈值时保留全部结果"""
        from rag.retrieval.result_optimizer import ResultOptimizer
        from rag.schemas import RetrievalItem

        optimizer = ResultOptimizer(rag_config)

        results = [
            RetrievalItem(
                document=Document(page_content="A", metadata={}),
                score=0.9,
                stage="hybrid",
            ),
        ]

        filtered = optimizer.filter_by_threshold(results, min_score=0.0)
        assert len(filtered) == 1

    def test_综合优化流程(self, rag_config):
        """测试综合优化流程（去重 -> 阈值过滤 -> 多样性重排）"""
        from rag.retrieval.result_optimizer import ResultOptimizer
        from rag.schemas import RetrievalItem

        optimizer = ResultOptimizer(rag_config)

        results = [
            # 重复项
            RetrievalItem(
                document=Document(
                    page_content="重复文档",
                    metadata={"chunk_id": "dup:1:0:abc"},
                ),
                score=0.9,
                stage="hybrid",
            ),
            RetrievalItem(
                document=Document(
                    page_content="重复文档",
                    metadata={"chunk_id": "dup:1:0:abc"},
                ),
                score=0.85,
                stage="hybrid",
            ),
            # 低分项
            RetrievalItem(
                document=Document(
                    page_content="低质量文档",
                    metadata={"chunk_id": "low:1:0:low"},
                ),
                score=0.05,
                stage="hybrid",
            ),
            # 高质量不重复项
            RetrievalItem(
                document=Document(
                    page_content="高质量文档",
                    metadata={"chunk_id": "high:1:0:high"},
                ),
                score=0.8,
                stage="hybrid",
            ),
        ]

        optimized = optimizer.optimize(results, query="测试查询", min_score=0.1)
        # 重复项去重后剩 3 个，低分项被过滤后剩 2 个
        assert len(optimized) <= 3

    def test_empty_results_optimize(self, rag_config):
        """测试空结果列表的优化处理"""
        from rag.retrieval.result_optimizer import ResultOptimizer

        optimizer = ResultOptimizer(rag_config)
        result = optimizer.optimize([], query="测试")
        assert result == []

    def test_cosine_similarity(self):
        """测试余弦相似度计算"""
        from rag.retrieval.result_optimizer import ResultOptimizer

        # 相同向量
        vec = [1.0, 0.0, 0.0]
        sim = ResultOptimizer._cosine_similarity(vec, vec)
        assert sim == pytest.approx(1.0)

        # 正交向量
        sim = ResultOptimizer._cosine_similarity([1.0, 0.0], [0.0, 1.0])
        assert sim == pytest.approx(0.0)

        # 零向量
        sim = ResultOptimizer._cosine_similarity([0.0, 0.0], [1.0, 0.0])
        assert sim == 0.0

    def test_compute_similarity_matrix(self):
        """测试相似度矩阵计算"""
        from rag.retrieval.result_optimizer import ResultOptimizer

        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]

        matrix = ResultOptimizer._compute_similarity_matrix(embeddings)

        assert len(matrix) == 3
        assert len(matrix[0]) == 3
        # 对角线应为 1.0（自身相似度）
        assert matrix[0][0] == pytest.approx(1.0)
        assert matrix[1][1] == pytest.approx(1.0)
        # 正交向量相似度应为 0.0
        assert matrix[0][1] == pytest.approx(0.0)

    def test_mmr_selection(self):
        """测试 MMR 文档选择算法"""
        from rag.retrieval.result_optimizer import ResultOptimizer

        # 构造有明显差异的嵌入向量
        embeddings = [
            [1.0, 0.0, 0.0],  # 文档 1
            [0.95, 0.1, 0.0],  # 文档 2（与文档 1 相似）
            [0.0, 1.0, 0.0],  # 文档 3（与文档 1 差异大）
        ]
        scores = [1.0, 0.9, 0.8]

        optimizer = ResultOptimizer.__new__(ResultOptimizer)
        selected = optimizer._compute_mmr(
            query_embedding=[],
            doc_embeddings=embeddings,
            lambda_param=0.5,
            scores=scores,
            top_k=2,
        )

        assert len(selected) == 2
        # 第一个选中的应是最相关的（索引 0）
        assert selected[0] == 0
