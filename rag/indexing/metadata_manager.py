"""
元数据管理器模块

提供对索引中元数据的查询、统计和管理功能，包括：
- 获取索引统计信息（分块数、来源数、文件类型分布、平均长度、索引大小）
- 列出所有已索引的源文件
- 按源文件或自定义元数据条件查询
- 按源文件删除索引数据
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from langchain_chroma import Chroma

from rag.config import RagConfig
from rag.indexing.vector_store import create_chroma_settings
from rag.utils.logger import get_logger
from rag_vllm import create_embeddings


@dataclass
class IndexMetadataStats:
    """索引元数据统计信息。

    Attributes:
        total_chunks: 索引中的文档分块总数。
        total_sources: 不同的源文件数量。
        file_types: 各文件类型的分块数量分布，如 {".pdf": 10, ".txt": 5}。
        avg_chunk_length: 分块的平均字符长度。
        index_size_mb: 索引文件占用的磁盘空间（MB）。
    """
    total_chunks: int = 0
    total_sources: int = 0
    file_types: dict[str, int] = field(default_factory=dict)
    avg_chunk_length: float = 0.0
    index_size_mb: float = 0.0


class MetadataManager:
    """索引元数据管理器。

    提供对 ChromaDB 向量库中元数据的查询、统计和管理功能，
    可用于监控索引状态、管理已索引的源文件等。
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化元数据管理器。

        Args:
            config: RAG 全局配置对象，包含向量库连接参数。
        """
        self.config = config
        self.logger = get_logger(__name__)
        self.embeddings = create_embeddings(
            model=config.embedding_model,
            api_key=config.vllm_api_key,
            base_url=config.embedding_base_url,
            timeout=config.model_request_timeout,
            provider=config.embedding_provider,
        )
        self.vector_store = None
        self.collection = None

    def _get_collection(self):
        """获取最新的 Chroma collection，避免重建索引后持有旧 collection ID。"""
        vector_store = Chroma(
            collection_name=self.config.collection_name,
            persist_directory=str(self.config.chroma_persist_dir),
            client_settings=create_chroma_settings(self.config),
            embedding_function=self.embeddings,
        )
        self.vector_store = vector_store
        self.collection = vector_store._collection
        return vector_store._collection

    def get_metadata_stats(self) -> dict:
        """获取索引元数据统计信息。

        Returns:
            包含统计信息的字典，键包括 total_chunks、total_sources、
            file_types、avg_chunk_length、index_size_mb。
        """
        stats = self.build_stats()
        return {
            "total_chunks": stats.total_chunks,
            "total_sources": stats.total_sources,
            "file_types": stats.file_types,
            "avg_chunk_length": stats.avg_chunk_length,
            "index_size_mb": stats.index_size_mb,
        }

    def list_indexed_sources(self) -> list[dict]:
        """列出所有已索引的源文件及其分块数量。

        Returns:
            源文件信息列表，每个元素包含 source（文件路径）、
            chunk_count（分块数量）和 file_type（文件类型）。
        """
        all_data = self._get_collection().get(include=["metadatas"])
        metadatas = all_data.get("metadatas", [])

        source_stats: dict[str, dict] = {}
        for meta in metadatas:
            source = meta.get("source", "unknown")
            if source not in source_stats:
                source_stats[source] = {
                    "source": source,
                    "chunk_count": 0,
                    "file_type": os.path.splitext(source)[1].lower() or "unknown",
                }
            source_stats[source]["chunk_count"] += 1
        return list(source_stats.values())

    def get_by_source(self, source: str) -> list[dict]:
        """根据源文件路径查询其所有分块的元数据。

        Args:
            source: 源文件的绝对路径。

        Returns:
            该源文件下所有分块的元数据列表。
        """
        results = self._get_collection().get(where={"source": source}, include=["metadatas"])
        return results.get("metadatas", [])

    def get_by_metadata(self, filters: dict) -> list[dict]:
        """根据自定义元数据条件查询分块。

        Args:
            filters: 过滤条件字典，键为元数据字段名，值为期望值。

        Returns:
            满足条件的分块元数据列表。
        """
        results = self._get_collection().get(
            where=self._build_where_from_filters(filters),
            include=["metadatas"],
        )
        return results.get("metadatas", [])

    def delete_by_source(self, source: str) -> int:
        """根据源文件路径删除其所有分块。

        Args:
            source: 源文件的绝对路径。

        Returns:
            实际删除的分块数量。
        """
        collection = self._get_collection()
        results = collection.get(where={"source": source}, include=[])
        ids_to_delete = results.get("ids", [])
        if not ids_to_delete:
            return 0
        collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def build_stats(self) -> IndexMetadataStats:
        """构建索引元数据统计信息。

        扫描整个集合，统计分块总数、来源数、文件类型分布、
        平均分块长度和索引占用的磁盘空间。

        Returns:
            IndexMetadataStats: 索引元数据统计信息对象。
        """
        all_data = self._get_collection().get(include=["metadatas", "documents"])
        metadatas = all_data.get("metadatas", [])
        documents = all_data.get("documents", [])

        total_chunks = len(metadatas)
        file_types: dict[str, int] = {}
        sources: set[str] = set()
        total_length = 0

        for meta in metadatas:
            source = meta.get("source", "unknown")
            sources.add(source)
            extension = os.path.splitext(source)[1].lower() or "unknown"
            file_types[extension] = file_types.get(extension, 0) + 1

        for document in documents:
            total_length += len(document) if document else 0

        # 计算索引文件占用的磁盘空间
        index_size_mb = 0.0
        if self.config.chroma_persist_dir.exists():
            index_size_mb = sum(
                item.stat().st_size
                for item in self.config.chroma_persist_dir.rglob("*")
                if item.is_file()
            ) / (1024 * 1024)

        return IndexMetadataStats(
            total_chunks=total_chunks,
            total_sources=len(sources),
            file_types=file_types,
            avg_chunk_length=round(total_length / total_chunks, 2) if total_chunks else 0.0,
            index_size_mb=round(index_size_mb, 2),
        )

    @staticmethod
    def _build_where_from_filters(filters: dict[str, Any]) -> dict:
        """将过滤条件字典转换为 ChromaDB 的 where 子句格式。

        多个条件自动使用 $and 组合。

        Args:
            filters: 过滤条件字典，键为元数据字段名，值为期望值。

        Returns:
            ChromaDB 兼容的 where 子句字典。
        """
        if not filters:
            return {}
        conditions = [{key: value} for key, value in filters.items()]
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
