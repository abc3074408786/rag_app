from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.embeddings import Embeddings

from rag_vllm.reranker import VLLMRerankerClient


class _TinyEmbeddings(Embeddings):
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts):
        # Make the first doc most similar to the query.
        out = []
        for idx, _ in enumerate(texts):
            out.append([1.0, 0.0] if idx == 0 else [0.0, 1.0])
        return out


def test_vllm_reranker_falls_back_when_endpoint_missing():
    fake_options = MagicMock()
    fake_options.status_code = 404

    with patch("rag_vllm.reranker.requests.options", return_value=fake_options) as options_mock, patch(
        "rag_vllm.reranker.requests.post"
    ) as post_mock, patch("rag_vllm.reranker.create_embeddings", return_value=_TinyEmbeddings()):
        client = VLLMRerankerClient(
            model="Qwen/Qwen3-Reranker-4B",
            api_key="k",
            base_url="http://127.0.0.1:18002",
            timeout=1.0,
            provider="vllm",
            fallback_embedding_model="Qwen/Qwen3-Embedding-4B",
            fallback_embedding_base_url="http://127.0.0.1:18001",
            fallback_embedding_api_key="k",
        )
        results = client.rerank(query="q", documents=["a", "b", "c"], top_k=2)

        options_mock.assert_called()
        post_mock.assert_not_called()
        assert results
        # First document should be ranked highest by cosine similarity.
        assert int(results[0]["index"]) == 0


def test_vllm_reranker_caches_missing_endpoint():
    fake_options = MagicMock()
    fake_options.status_code = 404

    with patch("rag_vllm.reranker.requests.options", return_value=fake_options) as options_mock, patch(
        "rag_vllm.reranker.create_embeddings", return_value=_TinyEmbeddings()
    ):
        client = VLLMRerankerClient(
            model="m",
            api_key="k",
            base_url="http://127.0.0.1:18002",
            timeout=1.0,
            provider="vllm",
            fallback_embedding_model="e",
            fallback_embedding_base_url="http://127.0.0.1:18001",
        )
        client.rerank(query="q", documents=["a", "b"], top_k=1)
        client.rerank(query="q", documents=["a", "b"], top_k=1)
        # Probe should only happen once (but checks both /v1/rerank and /v1/score).
        assert options_mock.call_count == 2
