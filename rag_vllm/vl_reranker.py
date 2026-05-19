"""
视觉语言（VL）Reranker 客户端模块。

提供基于 vLLM 部署的多模态 Reranker 功能，支持图片+文本混合输入。
通过 vLLM 的 /v1/score 端点，对 (query, document) 对进行相关性评分。
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

from rag_vllm.endpoints import build_auth_headers, get_vllm_root_url


class VLRerankerClient:
    """
    多模态重排序客户端。

    通过 vLLM 的 /v1/score 端点，支持 query 和 document 中包含图片，
    实现跨模态相关性评分。
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self._endpoint = f"{get_vllm_root_url(base_url)}/v1/score"

    @property
    def is_available(self) -> bool:
        """检查 VL Reranker 服务是否可用。"""
        return bool(self.model and self.base_url and self._endpoint)

    def _encode_image(self, image_path: str | Path) -> str:
        """将本地图片编码为 base64 data URI。"""
        path = Path(image_path)
        suffix = path.suffix.lstrip(".").lower()
        mime_map = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "bmp": "image/bmp",
            "tif": "image/tiff",
            "tiff": "image/tiff",
            "webp": "image/webp",
        }
        mime = mime_map.get(suffix, "image/png")
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{data}"

    def _build_content(self, item: str | dict[str, Any]) -> list[dict[str, Any]]:
        """将输入项构建为 OpenAI Vision API content 格式。"""
        if isinstance(item, str):
            return [{"type": "text", "text": item}]

        text = item.get("text", "")
        image_path = item.get("image_path")

        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})

        if image_path:
            image_uri = self._encode_image(image_path)
            content.append({"type": "image_url", "image_url": {"url": image_uri}})

        if not content:
            content.append({"type": "text", "text": ""})

        return content

    def rerank(
        self,
        *,
        query: str | dict[str, Any],
        documents: list[str | dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, float | int]]:
        """对文档列表进行多模态重排序。

        Args:
            query: 查询文本或 {"text": str, "image_path": str} 字典。
            documents: 待排序的文档列表，每个元素可以是字符串或字典。
            top_k: 返回的最优结果数量。

        Returns:
            list[dict[str, float | int]]: 重排序结果，每个元素包含
                "index"（原文档索引）和 "score"（相关性得分）。
        """
        if not documents or not self.is_available:
            return []

        query_content = self._build_content(query)

        # 构建所有 (query, doc) 对的 messages
        all_messages: list[list[dict[str, Any]]] = []
        for doc in documents:
            doc_content = self._build_content(doc)
            messages = [
                {"role": "user", "content": query_content + doc_content},
            ]
            all_messages.append(messages)

        payload = {
            "model": self.model,
            "messages": all_messages,
        }

        try:
            response = requests.post(
                self._endpoint,
                json=payload,
                headers=build_auth_headers(self.api_key),
                timeout=self.timeout,
            )
            response.raise_for_status()
            body = response.json()

            # 解析评分结果
            scores = body.get("scores") or body.get("data") or []
            normalized: list[dict[str, float | int]] = []
            for idx, item in enumerate(scores):
                if isinstance(item, dict):
                    score = float(item.get("score", item.get("relevance_score", 0.0)))
                elif isinstance(item, (int, float)):
                    score = float(item)
                else:
                    continue
                normalized.append({"index": idx, "score": score})

            normalized.sort(key=lambda x: float(x["score"]), reverse=True)
            return normalized[: min(top_k, len(normalized))]

        except Exception:
            return []


def create_vl_reranker(
    *,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
) -> VLRerankerClient:
    """创建 VL Reranker 客户端实例。

    Args:
        model: VL Reranker 模型名称。
        api_key: API 密钥。
        base_url: vLLM VL Reranker 服务基础 URL。
        timeout: 请求超时时间（秒）。

    Returns:
        VLRerankerClient 实例。
    """
    return VLRerankerClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )
