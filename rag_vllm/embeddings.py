"""
向量嵌入客户端模块。

提供 Embedding 向量生成功能，支持 Ollama 和 OpenAI 兼容接口两种后端。
包含面向 LangChain 的 Ollama embedding 适配器，以及统一的工厂函数。
"""

from __future__ import annotations

from collections.abc import Sequence

import requests
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from rag_vllm.endpoints import (
    build_auth_headers,
    get_ollama_embed_endpoint,
    get_openai_base_url,
    normalize_provider,
)


def _extract_context_length_error_tokens(message: str) -> tuple[int, int] | None:
    """Parse vLLM/OpenAI-compatible context length errors.

    vLLM returns an OpenAI-style error payload embedded in exception strings like:
      "maximum context length is 512 tokens ... prompt contains 748 input tokens ..."
    """
    lowered = (message or "").lower()
    if "maximum context length" not in lowered or "input tokens" not in lowered:
        return None

    import re

    max_match = re.search(r"maximum context length is\s+(\d+)\s+tokens", lowered)
    in_match = re.search(r"prompt contains(?:\s+at\s+least)?\s+(\d+)\s+input tokens", lowered)
    if not max_match or not in_match:
        return None
    try:
        return int(max_match.group(1)), int(in_match.group(1))
    except ValueError:
        return None


class LengthSafeEmbeddings(Embeddings):
    """Embeddings wrapper that truncates overly long inputs and retries.

    This makes indexing robust against embedding models with small max context
    (e.g. 512 tokens) even when chunking is configured in characters.
    """

    def __init__(self, inner: Embeddings, *, max_shrinks: int = 12, min_chars: int = 50) -> None:
        self._inner = inner
        self._max_shrinks = max(1, int(max_shrinks))
        self._min_chars = max(1, int(min_chars))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            return self._inner.embed_documents(texts)
        except Exception as exc:
            # If a batch fails due to input length, fall back to per-item retries.
            token_info = _extract_context_length_error_tokens(str(exc))
            if token_info is None:
                raise
            return [self._embed_one(text, exc) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def _embed_one(self, text: str, initial_exc: Exception | None = None) -> list[float]:
        current = text or ""
        last_exc: Exception | None = initial_exc

        for _ in range(self._max_shrinks):
            try:
                return self._inner.embed_query(current)
            except Exception as exc:
                last_exc = exc
                token_info = _extract_context_length_error_tokens(str(exc))
                if token_info is None:
                    raise
                max_tokens, input_tokens = token_info

                # Shrink by observed token ratio (leave a little headroom).
                if input_tokens <= 0 or max_tokens <= 0:
                    break
                shrink_factor = (max_tokens / input_tokens) * 0.80
                new_len = int(len(current) * shrink_factor)
                new_len = max(self._min_chars, min(new_len, len(current) - 1))
                if new_len >= len(current):
                    break
                current = current[:new_len]

        if last_exc is not None:
            raise last_exc
        raise ValueError("Failed to embed query: empty input.")


class OllamaEmbeddingsClient(Embeddings):
    """
    面向 LangChain 的 Ollama Embedding 适配器。

    实现 LangChain ``Embeddings`` 接口，通过 Ollama HTTP API 生成文本向量。
    支持批量文档嵌入和单条查询嵌入，兼容多种 Ollama 返回格式。
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout: float,
    ) -> None:
        """
        初始化 Ollama Embedding 客户端。

        Args:
            model: 嵌入模型名称，如 "nomic-embed-text"。
            base_url: Ollama 服务基础 URL，如 "http://localhost:11434"。
            timeout: 请求超时时间（秒）。
        """
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """
        批量生成文档向量。

        优先使用 Ollama 的批量返回结构；如果后端只返回单条结果，
        则回退到逐条调用 ``embed_query``，保证接口行为稳定。

        Args:
            texts: 待嵌入的文本序列。

        Returns:
            list[list[float]]: 与输入文本一一对应的向量列表，每个向量为一组浮点数。

        Raises:
            requests.HTTPError: 当 HTTP 请求失败时抛出。
            ValueError: 当 Ollama 响应中不包含有效的嵌入数据时抛出。
        """
        if not texts:
            return []

        payload = {
            "model": self.model,
            "input": list(texts),
        }
        response = requests.post(
            get_ollama_embed_endpoint(self.base_url),
            json=payload,
            headers=build_auth_headers(""),
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()

        # 新版 / 常见返回格式：{"embeddings": [[...], [...]]}
        embeddings = body.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            return [list(map(float, item)) for item in embeddings]

        # 某些实现对单条输入只返回 {"embedding": [...]}。
        if len(texts) == 1:
            single = body.get("embedding")
            if isinstance(single, list):
                return [list(map(float, single))]

        # 如果服务端没有稳定支持批量，就退化成逐条请求。
        results: list[list[float]] = []
        for text in texts:
            results.append(self.embed_query(text))
        return results

    def embed_query(self, text: str) -> list[float]:
        """
        生成单条查询文本的向量。

        Args:
            text: 待嵌入的查询文本。

        Returns:
            list[float]: 文本对应的嵌入向量（浮点数列表）。

        Raises:
            requests.HTTPError: 当 HTTP 请求失败时抛出。
            ValueError: 当 Ollama 响应中不包含有效的嵌入数据时抛出。
        """
        payload = {
            "model": self.model,
            "input": text,
        }
        response = requests.post(
            get_ollama_embed_endpoint(self.base_url),
            json=payload,
            headers=build_auth_headers(""),
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()

        # 常见批量格式里，单条输入通常仍放在 embeddings[0]。
        embeddings = body.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            return list(map(float, embeddings[0]))

        # 兼容只返回单个 embedding 向量的实现。
        single = body.get("embedding")
        if isinstance(single, list):
            return list(map(float, single))

        raise ValueError("Ollama embedding response did not contain embeddings.")


def create_embeddings(
    *,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    provider: str = "vllm",
) -> Embeddings:
    """
    按 provider 创建统一的 Embedding 客户端。

    工厂函数，根据提供商类型返回对应的 LangChain Embeddings 实例。

    Args:
        model: 嵌入模型名称。
        api_key: API 密钥，用于 vLLM/OpenAI 兼容接口认证。
        base_url: 服务基础 URL。
        timeout: 请求超时时间（秒）。
        provider: 提供商标识，支持 "vllm"、"ollama"、"none"。

    Returns:
        Embeddings: LangChain Embeddings 实例（OllamaEmbeddingsClient 或 OpenAIEmbeddings）。

    Raises:
        ValueError: 当 provider 设置为 "none"（禁用模式）时抛出。
    """
    normalized_provider = normalize_provider(provider)
    if normalized_provider == "none":
        raise ValueError("Embedding provider is disabled.")
    if normalized_provider == "ollama":
        return OllamaEmbeddingsClient(
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
    # vLLM 模式：使用 LangChain 的 OpenAIEmbeddings 客户端
    inner = OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=get_openai_base_url(base_url),
        request_timeout=timeout,
        check_embedding_ctx_length=False,
    )
    return LengthSafeEmbeddings(inner)


def create_openai_compatible_embeddings(
    *,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    provider: str = "vllm",
) -> Embeddings:
    """
    兼容旧调用方命名的工厂函数，内部仍复用统一的 ``create_embeddings``。

    Args:
        model: 嵌入模型名称。
        api_key: API 密钥。
        base_url: 服务基础 URL。
        timeout: 请求超时时间（秒）。
        provider: 提供商标识。

    Returns:
        Embeddings: LangChain Embeddings 实例。
    """
    return create_embeddings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        provider=provider,
    )
