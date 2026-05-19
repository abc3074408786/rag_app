from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from rag.generation.citation import CitationReport
from rag.generation.evaluator import OutputEvaluator


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        llm_model="test-model",
        vllm_api_key="test-key",
        llm_base_url="http://localhost:8000",
        model_request_timeout=1.0,
        llm_provider="vllm",
    )


def test_output_evaluator_parses_structured_scores() -> None:
    with patch("rag.generation.evaluator.VLLMChatClient") as mock_client:
        mock_client.return_value.invoke.return_value = (
            '{"faithfulness": 0.8, "relevance": "0.9", "completeness": 1.2}'
        )

        evaluator = OutputEvaluator(_config())
        result = evaluator.evaluate(
            "question",
            "This answer keeps a long grounded statement with inline citation marker [1] and extra supporting wording.",
            "context",
            citation_report=CitationReport(total_citations=1, valid_citations=1),
        )

    assert result.status == "ok"
    assert result.faithfulness == 0.8
    assert result.relevance == 0.9
    assert result.completeness == 1.0
    assert result.citation_quality == 1.0
    assert abs(result.overall - 0.885) < 0.0001
    assert result.error_code is None
    mock_client.return_value.invoke.assert_called_once()


def test_output_evaluator_marks_invalid_response_unavailable() -> None:
    with patch("rag.generation.evaluator.VLLMChatClient") as mock_client:
        mock_client.return_value.invoke.return_value = "1.0"

        evaluator = OutputEvaluator(_config())
        result = evaluator.evaluate(
            "question",
            "This answer is intentionally long enough to be meaningful, but it has no inline citations so the fallback metric stays observable.",
            "context",
        )

    assert result.status == "unavailable"
    assert result.faithfulness is None
    assert result.relevance is None
    assert result.completeness is None
    assert result.overall is None
    assert result.citation_quality == 0.0
    assert result.error_code == "invalid_judge_payload"
    assert "质量评估不可用" in result.details


def test_output_evaluator_caps_vague_queries_without_advice_penalty() -> None:
    with patch("rag.generation.evaluator.VLLMChatClient") as mock_client:
        mock_client.return_value.invoke.return_value = (
            '{"faithfulness": 1.0, "relevance": 1.0, "completeness": 1.0}'
        )

        evaluator = OutputEvaluator(_config())
        result = evaluator.evaluate(
            "新南方？",
            "新南方是一家相关公司，并且答案后面附带了一段可执行建议：建议直接联系公司确认合作细节。",
            "新南方是相关公司。",
        )

    assert result.status == "ok"
    assert result.faithfulness == 1.0
    assert result.relevance == 0.75
    assert result.completeness == 0.6
    assert abs(result.overall - 0.8125) < 0.0001
    assert "建议性内容" not in result.details
    assert "问题未给出明确评价维度" in result.details


def test_output_evaluator_keeps_completeness_for_honest_abstention() -> None:
    with patch("rag.generation.evaluator.VLLMChatClient") as mock_client:
        mock_client.return_value.invoke.return_value = (
            '{"faithfulness": 1.0, "relevance": 1.0, "completeness": 1.0}'
        )

        evaluator = OutputEvaluator(_config())
        result = evaluator.evaluate(
            "中净生物是一家什么公司",
            "中净生物是一家生物安全净化企业[1]。上下文未提供该公司的注册资本和股权结构信息。",
            "中净生物是一家生物安全净化企业。",
            citation_report=CitationReport(total_citations=1, valid_citations=1),
        )

    assert result.status == "ok"
    assert result.faithfulness == 1.0
    assert result.relevance == 1.0
    assert result.completeness == 1.0
    assert result.citation_quality == 0.5


def test_output_evaluator_separates_citation_quality_from_faithfulness() -> None:
    with patch("rag.generation.evaluator.VLLMChatClient") as mock_client:
        mock_client.return_value.invoke.return_value = (
            '{"faithfulness": 0.9, "relevance": 0.8, "completeness": 0.7}'
        )

        evaluator = OutputEvaluator(_config())
        result = evaluator.evaluate(
            "请介绍这家公司",
            "This answer has no inline citations, but it is long enough to show that faithfulness no longer gets capped by local citation-format heuristics.",
            "context",
        )

    assert result.status == "ok"
    assert result.faithfulness == 0.9
    assert result.relevance == 0.8
    assert result.completeness == 0.7
    assert result.citation_quality == 0.0
    assert abs(result.overall - 0.815) < 0.0001
