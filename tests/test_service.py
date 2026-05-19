# -*- coding: utf-8 -*-

"""RagService 核心服务单元测试"""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.documents import Document

from rag.generation.citation import CitationReport
from rag.schemas import RetrievalItem


def test_rag_service_ask_uses_retrieval_and_generation(rag_config):
    """测试 RagService.ask 方法是否正确调用检索管道和生成管道"""
    retrievals = [
        RetrievalItem(
            document=Document(
                page_content="这是用于回答问题的上下文。",
                metadata={"source": "/data/docs/a.txt", "page": "1"},
            ),
            score=0.91,
            stage="hybrid",
        )
    ]

    with patch("rag.service.IndexingPipeline"), \
        patch("rag.service.IncrementalIndexer"), \
        patch("rag.service.MetadataManager"), \
        patch("rag.service.RetrievalPipeline") as mock_retrieval_pipeline, \
        patch("rag.service.GenerationPipeline") as mock_generation_pipeline, \
        patch("rag.service.CitationTracker") as mock_citation_tracker:
        mock_retrieval_pipeline.return_value.run.return_value = retrievals
        mock_generation_pipeline.return_value.run.return_value = "答案内容 [1]"
        mock_citation_tracker.return_value.verify_citations.return_value = CitationReport(
            total_citations=1,
            valid_citations=1,
            reference_text="[1] a.txt (第 1 页)",
        )

        from rag.service import RagService

        service = RagService(rag_config)
        result = service.ask("测试问题")

    assert result.answer == "答案内容 [1]"
    assert result.retrievals == retrievals
    assert result.references == "[1] a.txt (第 1 页)"
    assert result.strategy == "hybrid"

    mock_retrieval_pipeline.return_value.run.assert_called_once_with(
        "测试问题",
        strategy="hybrid",
        rewritten_queries=[],
        metadata_filters=None,
        top_k=None,
    )
    mock_generation_pipeline.return_value.run.assert_called_once_with("测试问题", retrievals)
    mock_citation_tracker.return_value.verify_citations.assert_called_once_with(
        "答案内容 [1]",
        retrievals,
    )


def test_rag_service_ask_passes_strategy_filters_and_top_k(rag_config):
    """测试 RagService.ask 方法是否正确传递 strategy、metadata_filters 和 top_k 参数"""
    with patch("rag.service.IndexingPipeline"), \
        patch("rag.service.IncrementalIndexer"), \
        patch("rag.service.MetadataManager"), \
        patch("rag.service.RetrievalPipeline") as mock_retrieval_pipeline, \
        patch("rag.service.GenerationPipeline") as mock_generation_pipeline, \
        patch("rag.service.CitationTracker") as mock_citation_tracker:
        mock_retrieval_pipeline.return_value.run.return_value = []
        mock_generation_pipeline.return_value.run.return_value = "未检索到相关上下文。"
        mock_citation_tracker.return_value.verify_citations.return_value = CitationReport()

        from rag.service import RagService

        service = RagService(rag_config)
        service.ask(
            "过滤问题",
            strategy="vector",
            metadata_filters={"source": "a.txt"},
            top_k=3,
        )

    mock_retrieval_pipeline.return_value.run.assert_called_once_with(
        "过滤问题",
        strategy="vector",
        rewritten_queries=[],
        metadata_filters={"source": "a.txt"},
        top_k=3,
    )
