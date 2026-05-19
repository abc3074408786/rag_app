# -*- coding: utf-8 -*-
"""QueryRewriter 单元测试"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _make_config(**overrides):
    """构建最小化 RagConfig 替身，仅满足 QueryRewriter 初始化需求。"""
    defaults = dict(
        model_provider="vllm",
        llm_provider="vllm",
        embedding_provider="vllm",
        reranker_provider="vllm",
        vllm_api_key="EMPTY",
        llm_base_url="http://127.0.0.1:18000",
        embedding_base_url="http://127.0.0.1:18001",
        reranker_base_url="http://127.0.0.1:18002",
        llm_model="test-model",
        embedding_model="test-embed",
        reranker_model="test-rerank",
        model_request_timeout=30.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestQueryRewriter:
    def _make_rewriter(self, **config_overrides):
        from rag.retrieval.query_rewriter import QueryRewriter
        return QueryRewriter(_make_config(**config_overrides))

    def test_empty_query_returns_empty_list(self):
        rw = self._make_rewriter()
        assert rw.rewrite("") == []
        assert rw.rewrite("   ") == []

    def test_simple_query_without_history(self):
        rw = self._make_rewriter()
        result = rw.rewrite("什么是 RAG？")
        assert result == ["什么是 RAG？"]

    def test_query_with_none_history(self):
        rw = self._make_rewriter()
        result = rw.rewrite("测试问题", chat_history=None)
        assert result == ["测试问题"]

    def test_query_with_empty_history(self):
        rw = self._make_rewriter()
        result = rw.rewrite("测试问题", chat_history=[])
        assert result == ["测试问题"]

    def test_query_with_chat_history_produces_multiple_queries(self):
        rw = self._make_rewriter()
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，有什么可以帮你？"},
        ]
        result = rw.rewrite("RAG 怎么用？", chat_history=history)
        assert len(result) == 2
        assert result[0] == "RAG 怎么用？"
        assert "RAG 怎么用？" in result[1]

    def test_max_queries_limits_output(self):
        rw = self._make_rewriter()
        history = [{"role": "user", "content": "context"}]
        result = rw.rewrite("query", chat_history=history, max_queries=1)
        assert len(result) <= 1

    def test_history_with_empty_content_ignored(self):
        rw = self._make_rewriter()
        history = [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": ""},
        ]
        result = rw.rewrite("问题")
        assert result == ["问题"]

    def test_strips_whitespace(self):
        rw = self._make_rewriter()
        result = rw.rewrite("  带空格的问题  ")
        assert result == ["带空格的问题"]
