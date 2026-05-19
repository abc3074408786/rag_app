"""
重排序客户端模块。

提供文档重排序（Rerank）功能，支持 vLLM 原生 Rerank API 和 Ollama 两种后端。
对于 Ollama 后端，使用基于 Embedding 向量的余弦相似度作为替代方案。
"""

from __future__ import annotations

import math

import requests

from rag_vllm.embeddings import create_embeddings
from rag_vllm.endpoints import build_auth_headers, get_rerank_endpoint, get_score_endpoint, normalize_provider


class VLLMRerankerClient:
    """
    统一的重排序客户端。

    封装 vLLM 和 Ollama 两种后端的重排序逻辑。
    vLLM 模式直接调用 Rerank API；Ollama 模式通过 Embedding 向量余弦相似度实现。
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float,
        provider: str = "vllm",
        fallback_embedding_model: str | None = None,
        fallback_embedding_base_url: str | None = None,
        fallback_embedding_api_key: str | None = None,
    ) -> None:
        """
        初始化重排序客户端，根据 provider 选择对应的后端实现。

        对于 Ollama 提供商，会额外创建一个 Embedding 客户端用于计算相似度。

        Args:
            model: 模型名称。
            api_key: API 密钥，用于 vLLM 接口认证。
            base_url: 服务基础 URL。
            timeout: 请求超时时间（秒）。
            provider: 提供商标识，支持 "vllm"、"ollama"、"none"。
        """
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.provider = normalize_provider(provider)
        # vLLM 模式下构建 rerank 端点 URL
        self._rerank_endpoint = get_rerank_endpoint(base_url) if self.provider == "vllm" else ""
        self._score_endpoint = get_score_endpoint(base_url) if self.provider == "vllm" else ""
        # Cached native mode: "rerank" | "score" | None (unknown/not supported)
        self._native_mode: str | None = None
        self._native_probed: bool = False
        self._embedding_client = None

        # Embedding fallback (works for both vLLM and Ollama).
        # - For Ollama: default to using the same model/base_url unless explicitly overridden.
        # - For vLLM: caller should pass embedding service/model if native /v1/rerank is not available.
        if self.provider == "ollama":
            emb_model = fallback_embedding_model or model
            emb_base_url = fallback_embedding_base_url or base_url
            emb_api_key = fallback_embedding_api_key or ""
            self._embedding_client = create_embeddings(
                model=emb_model,
                api_key=emb_api_key,
                base_url=emb_base_url,
                timeout=timeout,
                provider="ollama",
            )
        elif self.provider == "vllm" and fallback_embedding_model and fallback_embedding_base_url:
            self._embedding_client = create_embeddings(
                model=fallback_embedding_model,
                api_key=fallback_embedding_api_key or api_key,
                base_url=fallback_embedding_base_url,
                timeout=timeout,
                provider="vllm",
            )

    @property
    def is_available(self) -> bool:
        """
        检查重排序服务是否可用。

        Returns:
            bool: 服务可用返回 True，否则返回 False。
                  当 provider 为 "none"、缺少 model/base_url 配置、
                  或 Ollama 模式下 Embedding 客户端未创建时返回 False。
        """
        if self.provider == "none":
            return False
        if not (self.model and self.base_url):
            return False
        if self.provider == "ollama":
            return self._embedding_client is not None
        if self.provider == "vllm":
            # Native endpoint may be missing in some vLLM builds; embeddings fallback still enables rerank.
            return bool(self._rerank_endpoint or self._score_endpoint) or (self._embedding_client is not None)
        return False

    def _probe_native_endpoint(self) -> str | None:
        """Probe whether a native vLLM rerank endpoint exists.

        Prefer /v1/rerank when available, otherwise fall back to /v1/score.
        Cache the detected mode to avoid repeated 404s.
        """
        if self.provider != "vllm":
            return None
        if self._native_probed:
            return self._native_mode

        for mode, endpoint in (("rerank", self._rerank_endpoint), ("score", self._score_endpoint)):
            if not endpoint:
                continue
            try:
                resp = requests.options(
                    endpoint,
                    headers=build_auth_headers(self.api_key),
                    timeout=min(self.timeout, 5.0),
                )
                if resp.status_code != 404:
                    self._native_mode = mode
                    self._native_probed = True
                    return self._native_mode
            except Exception:
                # If probing fails (network/transient), don't block native; try the next endpoint.
                self._native_mode = mode
                self._native_probed = True
                return self._native_mode

        self._native_mode = None
        self._native_probed = True
        return None

    def rerank(
        self,
        *,
        query: str,
        documents: list[str],
        top_k: int,
    ) -> list[dict[str, float | int]]:
        """
        对文档列表进行重排序，返回相关性最高的 top_k 条结果。

        Args:
            query: 查询文本。
            documents: 待排序的文档文本列表。
            top_k: 返回的最优结果数量。

        Returns:
            list[dict[str, float | int]]: 重排序结果列表，每个元素包含：
                - "index": 文档在原始列表中的索引（int）
                - "score": 相关性得分（float）
                按 score 降序排列。服务不可用或文档为空时返回空列表。
        """
        if not documents or not self.is_available:
            return []

        # Prefer native vLLM rerank/score when supported; fall back to embeddings similarity otherwise.
        if self.provider == "vllm":
            mode = self._probe_native_endpoint()
            if mode == "rerank":
                out = self._rerank_with_vllm_rerank(query=query, documents=documents, top_k=top_k)
                if out:
                    return out
                # If /v1/rerank is missing at runtime, try /v1/score before embeddings fallback.
                self._native_mode = "score"
            if mode == "score" or self._native_mode == "score":
                out = self._rerank_with_vllm_score(query=query, documents=documents, top_k=top_k)
                if out:
                    return out

        return self._rerank_with_embeddings(query=query, documents=documents, top_k=top_k)

    def _rerank_with_vllm_rerank(
        self,
        *,
        query: str,
        documents: list[str],
        top_k: int,
    ) -> list[dict[str, float | int]]:
        if not self._rerank_endpoint:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_k, len(documents)),
        }
        response = requests.post(
            self._rerank_endpoint,
            json=payload,
            headers=build_auth_headers(self.api_key),
            timeout=self.timeout,
        )
        if response.status_code == 404:
            return []
        response.raise_for_status()
        body = response.json()
        results = body.get("results") or body.get("data") or []

        normalized: list[dict[str, float | int]] = []
        for item in results:
            try:
                normalized.append(
                    {
                        "index": int(item["index"]),
                        "score": float(item.get("relevance_score", item.get("score", 0.0))),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
        return normalized

    def _rerank_with_vllm_score(
        self,
        *,
        query: str,
        documents: list[str],
        top_k: int,
    ) -> list[dict[str, float | int]]:
        if not self._score_endpoint:
            return []
        payload = {
            "model": self.model,
            "text_1": query,
            "text_2": documents,
        }
        response = requests.post(
            self._score_endpoint,
            json=payload,
            headers=build_auth_headers(self.api_key),
            timeout=self.timeout,
        )
        if response.status_code == 404:
            return []
        response.raise_for_status()
        body = response.json()
        scores = body.get("data") or body.get("scores") or []

        normalized: list[dict[str, float | int]] = []
        for idx, item in enumerate(scores):
            if isinstance(item, dict):
                try:
                    index = int(item.get("index", idx))
                    score = float(item.get("score", item.get("relevance_score", 0.0)))
                except (TypeError, ValueError):
                    continue
                normalized.append({"index": index, "score": score})
            elif isinstance(item, (int, float)):
                normalized.append({"index": idx, "score": float(item)})
        normalized.sort(key=lambda x: float(x["score"]), reverse=True)
        return normalized[: min(top_k, len(normalized))]

    def _rerank_with_embeddings(
        self,
        *,
        query: str,
        documents: list[str],
        top_k: int,
    ) -> list[dict[str, float | int]]:
        """
        使用 Ollama Embedding 向量余弦相似度进行重排序。

        通过计算查询向量与每个文档向量的余弦相似度来评估相关性，
        并按相似度降序返回 top_k 条结果。

        Args:
            query: 查询文本。
            documents: 待排序的文档文本列表。
            top_k: 返回的最优结果数量。

        Returns:
            list[dict[str, float | int]]: 重排序结果列表，格式同 ``rerank`` 方法。
        """
        if self._embedding_client is None:
            return []

        # 生成查询向量和文档向量
        query_vector = self._embedding_client.embed_query(query)
        # Use a modest prefix for speed; LengthSafeEmbeddings will still enforce strict limits when needed.
        truncated = [doc[:2000] for doc in documents]
        document_vectors = self._embedding_client.embed_documents(truncated)

        # 计算每篇文档与查询的余弦相似度
        scored: list[dict[str, float | int]] = []
        for index, vector in enumerate(document_vectors):
            scored.append(
                {
                    "index": index,
                    "score": self._cosine_similarity(query_vector, vector),
                }
            )
        # 按相似度降序排序，截取 top_k
        scored.sort(key=lambda item: float(item["score"]), reverse=True)
        return scored[: min(top_k, len(scored))]

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        """
        计算两个向量之间的余弦相似度。

        Args:
            left: 第一个向量（浮点数列表）。
            right: 第二个向量（浮点数列表）。

        Returns:
            float: 余弦相似度值，范围 [-1.0, 1.0]。
                   向量为空或长度不一致时返回 0.0。
        """
        if not left or not right or len(left) != len(right):
            return 0.0
        # 计算点积（分子）
        numerator = sum(a * b for a, b in zip(left, right))
        # 计算各向量的 L2 范数
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return float(numerator / (left_norm * right_norm))
