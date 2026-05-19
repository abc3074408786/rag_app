"""
文档解析与分块模块

本模块提供 RAG 系统的文档接入（Ingestion）功能，包括：
- MultiFormatParser: 多格式文档解析器，支持 txt/md/pdf/docx/pptx/xlsx/csv/图片等格式
- AdaptiveChunker: 自适应文本分块器，根据内容类型自动选择分块策略
- SemanticChunker: 语义分块器，基于 embedding 相似度进行语义感知的文本分块
- DocumentQualityScorer: 文档质量评估器，对解析后的文档进行多维度质量评分
- LLMMetadataExtractor: LLM 驱动的文档级结构化元数据抽取器
"""

# 文档接入模块入口
# 功能：统一导出文档解析、分块核心类

from rag.ingestion.chunker import AdaptiveChunker
from rag.ingestion.parser import MultiFormatParser, ParseStats
from rag.ingestion.quality import DocumentQualityScorer
from rag.ingestion.metadata_extractor import ExtractedMetadata, LLMMetadataExtractor
from rag.ingestion.semantic_chunker import SemanticChunker
from rag.ingestion.parent_child_chunker import ParentChildChunker
from rag.ingestion.chunk_denoiser import ChunkDenoiser

__all__ = [
    "AdaptiveChunker",
    "ChunkDenoiser",
    "ExtractedMetadata",
    "LLMMetadataExtractor",
    "MultiFormatParser",
    "ParseStats",
    "DocumentQualityScorer",
    "SemanticChunker",
    "ParentChildChunker",
]
