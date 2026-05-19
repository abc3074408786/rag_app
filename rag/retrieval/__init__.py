"""
检索模块（混合检索与重排序）

本模块提供 RAG 系统的检索功能，包括：
- RetrievalPipeline: 检索流水线，整合多路检索、去重、过滤与重排序
- MetadataFilter: 元数据过滤器，支持检索前/后的元数据维度过滤
- ResultOptimizer: 检索结果优化器，提供去重、多样性重排和阈值过滤
- QueryRewriter: 基于 LLM 的查询改写器，结合对话历史优化检索查询
"""

from rag.retrieval.pipeline import RetrievalPipeline

# 元数据过滤器与检索结果优化器
from rag.retrieval.metadata_filter import MetadataFilter
# 查询改写器
from rag.retrieval.query_rewriter import QueryRewriter
# 检索结果优化器
from rag.retrieval.result_optimizer import ResultOptimizer
# 高级 RAG 组件
from rag.retrieval.adaptive_rag import AdaptiveRAGRouter, CRAGValidator, HyDEGenerator

__all__ = [
    "QueryRewriter",
    "RetrievalPipeline",
    "MetadataFilter",
    "ResultOptimizer",
    "AdaptiveRAGRouter",
    "CRAGValidator",
    "HyDEGenerator",
]
