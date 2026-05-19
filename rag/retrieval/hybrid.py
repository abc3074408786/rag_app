"""
混合检索模块

提供向量检索与 BM25 词法检索的混合检索功能：
- 向量语义检索（基于 ChromaDB 相似度搜索）
- BM25 关键词检索（基于 BM25Okapi 算法）
- RRF（Reciprocal Rank Fusion）倒数排序融合，合并两路检索结果
"""

# 混合检索实现
# 功能：向量检索 + BM25 词法检索 → RRF 分数融合 → 最终排序

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from rag.config import RagConfig
from rag.indexing.bm25_store import BM25Hit, BM25Store
from rag.indexing.vector_store import create_embeddings, get_vector_store
from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger


@dataclass
class RankedDoc:
    """排序后的文档结构（带融合分数）。

    Attributes:
        document: 文档对象。
        fused_score: RRF 融合后的综合得分。
    """
    document: Document
    fused_score: float


class HybridRetriever:
    """向量 + BM25 混合检索器（RRF 融合排序）。

    同时执行向量语义检索和 BM25 关键词检索，
    使用 RRF（Reciprocal Rank Fusion）算法对两路结果进行融合排序。
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化混合检索器。

        创建向量存储连接和 BM25 索引实例。

        Args:
            config: RAG 全局配置对象，包含向量库和 BM25 相关参数。
        """
        self.config = config
        self.logger = get_logger(__name__)
        self.embeddings = create_embeddings(config)
        self.vector_store = get_vector_store(config, self.embeddings)
        self.bm25_store = BM25Store(config.bm25_index_path)

    def _refresh_vector_store(self) -> None:
        """重新连接 Chroma，处理索引重建后旧 collection ID 失效的情况。"""
        self.vector_store = get_vector_store(self.config, self.embeddings)

    def retrieve(self, query: str) -> list[RetrievalItem]:
        """执行混合检索主流程。

        分别执行向量检索和 BM25 检索，然后使用 RRF 算法融合排序。

        Args:
            query: 用户查询文本。

        Returns:
            混合检索结果列表，按融合分数降序排列。
        """
        vector_hits = self.vector_search(query, self.config.vector_top_k)
        bm25_hits = self.bm25_search(query, self.config.bm25_top_k)

        fused = self._rrf_fuse(vector_hits=vector_hits, bm25_hits=bm25_hits)
        return [
            RetrievalItem(document=item.document, score=item.fused_score, stage="hybrid")
            for item in fused[: self.config.hybrid_top_k]
        ]

    def vector_search(self, query: str, top_k: int) -> list[tuple[Document, float]]:
        """向量相似度检索。

        Args:
            query: 查询文本。
            top_k: 返回结果的最大数量。

        Returns:
            元组列表，每个元组包含 (Document, 相似度分数)。
        """
        try:
            return self.vector_store.similarity_search_with_score(query, k=top_k)
        except Exception as exc:
            if self._is_missing_collection_error(exc):
                try:
                    self.logger.info("检测到 Chroma collection 已重建，正在刷新向量库连接。")
                    self._refresh_vector_store()
                    return self.vector_store.similarity_search_with_score(query, k=top_k)
                except Exception as retry_exc:
                    self.logger.warning("刷新向量库连接后检索仍失败： %s", retry_exc)
                    return []
            self.logger.warning("向量检索失败： %s", exc)
            return []

    def bm25_search(self, query: str, top_k: int) -> list[BM25Hit]:
        """BM25 关键词检索。

        Args:
            query: 查询文本。
            top_k: 返回结果的最大数量。

        Returns:
            BM25Hit 列表，每个元素包含文档和 BM25 得分。
        """
        try:
            return self.bm25_store.search(query, top_k=top_k)
        except FileNotFoundError:
            self.logger.warning("BM25索引缺失。请先运行索引构建。")
            return []
        except Exception as exc:
            self.logger.warning("BM25检索失败: %s", exc)
            return []

    def _rrf_fuse(
        self,
        vector_hits: list[tuple[Document, float]],
        bm25_hits,
    ) -> list[RankedDoc]:
        """RRF 倒数排序融合：合并两路检索结果。

        使用 Reciprocal Rank Fusion 算法，根据文档在两路检索中的排名
        计算融合分数：score = weight / (k + rank)，其中 k 为平滑常数。

        Args:
            vector_hits: 向量检索结果列表，每个元素为 (Document, score) 元组。
            bm25_hits: BM25 检索结果列表，每个元素为 BM25Hit 对象。

        Returns:
            融合排序后的 RankedDoc 列表，按融合分数降序排列。
        """
        fused_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        # 向量检索结果加权
        for rank, (doc, _) in enumerate(vector_hits, start=1):
            doc_id = self._doc_key(doc)
            score = self.config.vector_weight / (self.config.rrf_k + rank)
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + score
            doc_map[doc_id] = doc

        # BM25 检索结果加权
        for rank, hit in enumerate(bm25_hits, start=1):
            doc_id = self._doc_key(hit.document)
            score = self.config.bm25_weight / (self.config.rrf_k + rank)
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + score
            doc_map[doc_id] = hit.document

        # 按融合分数降序排列
        ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        return [RankedDoc(document=doc_map[doc_id], fused_score=score) for doc_id, score in ranked]

    @staticmethod
    def _doc_key(doc: Document) -> str:
        """生成文档唯一标识（用于去重与打分）。

        优先使用 chunk_id，若不存在则使用 source:page:content_hash 组合。

        Args:
            doc: 文档对象。

        Returns:
            文档的唯一标识字符串。
        """
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)

        source = str(doc.metadata.get("source", "unknown"))
        page = str(doc.metadata.get("page", "na"))
        return f"{source}:{page}:{hash(doc.page_content)}"

    @staticmethod
    def _is_missing_collection_error(exc: Exception) -> bool:
        """判断是否为 Chroma collection 被删除重建后的旧引用错误。"""
        message = str(exc).lower()
        return "collection" in message and "does not exist" in message
