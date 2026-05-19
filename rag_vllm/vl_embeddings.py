"""
视觉语言（VL）Embedding 客户端模块。

提供基于 vLLM 部署的多模态 Embedding 功能，支持图片+文本混合输入。
通过 vLLM 的 OpenAI 兼容 /v1/embeddings 端点，以 messages 格式传入图片和文本。
"""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests
from langchain_core.embeddings import Embeddings

from rag_vllm.endpoints import build_auth_headers, get_openai_base_url


class VLEmbeddingsClient(Embeddings):
    """
    面向 LangChain 的多模态 Embedding 适配器。

    实现 LangChain ``Embeddings`` 接口，通过 vLLM 的 /v1/embeddings 端点
    传入包含图片的 messages，生成多模态语义向量。

    输入格式约定：
    - 纯文本：直接传入字符串
    - 带图片：传入字典 {"text": str, "image_path": str | Path | None}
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
        self.base_url = get_openai_base_url(base_url)
        self.timeout = timeout
        self._endpoint = f"{self.base_url}/embeddings"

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

    def _build_messages(self, item: str | dict[str, Any]) -> list[dict[str, Any]]:
        """将单个输入项构建为 vLLM messages 格式。"""
        if isinstance(item, str):
            # 纯文本输入
            return [{"role": "user", "content": [{"type": "text", "text": item}]}]

        # 字典输入，可能包含图片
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

        return [{"role": "user", "content": content}]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量生成文档向量。

        Args:
            texts: 待嵌入的文本/字典序列。每个元素可以是字符串或
                   {"text": str, "image_path": str | None} 字典。

        Returns:
            list[list[float]]: 与输入一一对应的向量列表。
        """
        if not texts:
            return []

        # 逐条构建 messages 并请求（VL 模型通常不支持高效批量）
        results: list[list[float]] = []
        for item in texts:
            try:
                vec = self._embed_single(item)
                results.append(vec)
            except Exception:
                # 失败时返回零向量，保持索引对齐
                results.append([])
        return results

    def embed_query(self, text: str) -> list[float]:
        """生成单条查询文本的向量。

        Args:
            text: 待嵌入的查询文本。

        Returns:
            list[float]: 文本对应的嵌入向量。
        """
        return self._embed_single(text)

    def _embed_single(self, item: str | dict[str, Any]) -> list[float]:
        """对单个输入调用 vLLM /v1/embeddings 端点。"""
        messages = self._build_messages(item)
        payload = {
            "model": self.model,
            "messages": messages,
        }
        response = requests.post(
            self._endpoint,
            json=payload,
            headers=build_auth_headers(self.api_key),
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()

        # 解析返回的 embedding
        data = body.get("data")
        if isinstance(data, list) and data:
            embedding = data[0].get("embedding")
            if isinstance(embedding, list):
                return [float(x) for x in embedding]

        # 兼容旧格式
        embedding = body.get("embedding")
        if isinstance(embedding, list):
            return [float(x) for x in embedding]

        raise ValueError("VL embedding response did not contain valid embeddings.")


def create_vl_embeddings(
    *,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
) -> VLEmbeddingsClient:
    """创建 VL Embedding 客户端实例。

    Args:
        model: VL Embedding 模型名称。
        api_key: API 密钥。
        base_url: vLLM VL Embedding 服务基础 URL。
        timeout: 请求超时时间（秒）。

    Returns:
        VLEmbeddingsClient 实例。
    """
    return VLEmbeddingsClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )
