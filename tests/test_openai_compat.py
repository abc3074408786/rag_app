# -*- coding: utf-8 -*-
"""OpenAI 兼容端点单元测试"""

from __future__ import annotations

import pytest

from rag.api.openai_compat import _split_for_streaming, _auth_bearer


class TestSplitForStreaming:
    """测试流式输出文本拆分函数。"""

    def test_empty_text(self):
        assert _split_for_streaming("") == [""]

    def test_short_text_single_chunk(self):
        result = _split_for_streaming("hello")
        assert result == ["hello"]

    def test_splits_on_sentence_boundaries(self):
        text = "第一句话。第二句话。"
        result = _split_for_streaming(text)
        assert len(result) >= 2
        assert "".join(result) == text

    def test_splits_on_newline(self):
        text = "第一行\n第二行"
        result = _split_for_streaming(text)
        assert len(result) >= 2
        assert "".join(result) == text

    def test_splits_on_exclamation(self):
        text = "太好了！继续"
        result = _split_for_streaming(text)
        assert "".join(result) == text

    def test_force_splits_long_text(self):
        text = "a" * 100
        result = _split_for_streaming(text, max_chunk_size=40)
        assert all(len(chunk) <= 40 for chunk in result)
        assert "".join(result) == text

    def test_respects_max_chunk_size(self):
        text = "短文本不需要强制拆分"
        result = _split_for_streaming(text, max_chunk_size=200)
        assert len(result) == 1


class TestAuthBearer:
    """测试 Bearer token 解析。"""

    class _MockAuth:
        """最小化 authenticator 替身。"""
        def __init__(self):
            self.last_key = "__unset__"

        def authorize(self, api_key):
            self.last_key = api_key

    def test_none_authorization(self):
        mock = self._MockAuth()
        _auth_bearer(None, mock)
        assert mock.last_key is None

    def test_bearer_prefix(self):
        mock = self._MockAuth()
        _auth_bearer("Bearer my-secret-key", mock)
        assert mock.last_key == "my-secret-key"

    def test_bearer_prefix_case_insensitive(self):
        mock = self._MockAuth()
        _auth_bearer("bearer my-secret-key", mock)
        assert mock.last_key == "my-secret-key"

    def test_raw_key_without_bearer(self):
        mock = self._MockAuth()
        _auth_bearer("raw-key", mock)
        assert mock.last_key == "raw-key"
