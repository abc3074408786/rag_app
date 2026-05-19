from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings

from rag_vllm.embeddings import LengthSafeEmbeddings, create_embeddings


class _FakeEmbeddings(Embeddings):
    def __init__(self, *, max_len: int) -> None:
        self.max_len = max_len
        self.query_calls: list[str] = []
        self.doc_calls: list[list[str]] = []

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        if len(text) > self.max_len:
            # Match the vLLM/OpenAI-style error text the wrapper parses.
            raise RuntimeError(
                f"This model's maximum context length is {self.max_len} tokens. "
                f"However, you requested 0 output tokens and your prompt contains {len(text)} input tokens"
            )
        return [1.0, 2.0, 3.0]

    def embed_documents(self, texts):
        self.doc_calls.append(list(texts))
        # Fail the batch if any text is too long.
        if any(len(t) > self.max_len for t in texts):
            longest = max(len(t) for t in texts)
            raise RuntimeError(
                f"This model's maximum context length is {self.max_len} tokens. "
                f"However, you requested 0 output tokens and your prompt contains {longest} input tokens"
            )
        return [[1.0, 2.0, 3.0] for _ in texts]


def test_length_safe_embeddings_truncates_and_recovers():
    inner = _FakeEmbeddings(max_len=100)
    wrapped = LengthSafeEmbeddings(inner, max_shrinks=10, min_chars=10)

    # Long enough to trigger truncation.
    vec = wrapped.embed_query("x" * 250)
    assert vec == [1.0, 2.0, 3.0]
    assert inner.query_calls
    assert len(inner.query_calls[-1]) <= 100


def test_length_safe_embeddings_batch_falls_back_to_per_item():
    inner = _FakeEmbeddings(max_len=80)
    wrapped = LengthSafeEmbeddings(inner, max_shrinks=10, min_chars=10)

    out = wrapped.embed_documents(["a" * 20, "b" * 200, "c" * 30])
    assert len(out) == 3
    assert all(vec == [1.0, 2.0, 3.0] for vec in out)
    # Batch was attempted once, then per-item embed_query retries happened.
    assert inner.doc_calls
    assert inner.query_calls


def test_length_safe_embeddings_handles_near_limit_retry():
    inner = _FakeEmbeddings(max_len=512)
    wrapped = LengthSafeEmbeddings(inner)

    vec = wrapped.embed_query("x" * 560)

    assert vec == [1.0, 2.0, 3.0]
    assert len(inner.query_calls[-1]) <= 512


def test_length_safe_embeddings_non_length_errors_are_raised():
    class _Boom(Embeddings):
        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("some other error")

        def embed_documents(self, texts):
            raise RuntimeError("some other error")

    wrapped = LengthSafeEmbeddings(_Boom())
    with pytest.raises(RuntimeError, match="some other error"):
        wrapped.embed_query("hi")


def test_length_error_parser_accepts_at_least_variant():
    from rag_vllm.embeddings import _extract_context_length_error_tokens

    message = (
        "Error code: 400 - {'error': {'message': "
        "\"This model's maximum context length is 512 tokens. "
        "However, you requested 0 output tokens and your prompt contains at least 513 input tokens\"}}"
    )

    assert _extract_context_length_error_tokens(message) == (512, 513)


def test_vllm_embeddings_disable_langchain_online_tokenizer(monkeypatch):
    captured = {}

    class _FakeOpenAIEmbeddings(Embeddings):
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def embed_query(self, text: str) -> list[float]:
            return [1.0]

        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

    monkeypatch.setattr("rag_vllm.embeddings.OpenAIEmbeddings", _FakeOpenAIEmbeddings)

    wrapped = create_embeddings(
        model="Qwen/Qwen3-Embedding-4B",
        api_key="k",
        base_url="http://127.0.0.1:18001",
        timeout=1.0,
        provider="vllm",
    )

    assert isinstance(wrapped, LengthSafeEmbeddings)
    assert captured["check_embedding_ctx_length"] is False
