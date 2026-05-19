"""
索引构建模块（全量与增量）

本模块提供 RAG 系统的索引构建功能，包括：
- IndexingPipeline: 全量索引流水线，从源文件到可检索索引的完整流程
- IncrementalIndexer: 增量索引器，基于文件哈希检测变更，仅对新增或修改的文件执行索引
- MetadataManager: 元数据管理器，管理索引中的元数据信息
- QueryRouter: 查询路由器，根据查询特征选择最优检索策略
"""

from rag.indexing.incremental import IncrementalIndexStats, IncrementalIndexer
from rag.indexing.pipeline import IndexingPipeline

# 元数据管理器与查询路由器
from rag.indexing.metadata_manager import MetadataManager, IndexMetadataStats
# 查询路由器
from rag.indexing.query_router import QueryRouter, RouteDecision

__all__ = [
    "IndexingPipeline",
    "IncrementalIndexer",
    "IncrementalIndexStats",
    "MetadataManager",
    "IndexMetadataStats",
    "QueryRouter",
    "RouteDecision",
]
