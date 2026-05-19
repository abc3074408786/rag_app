"""
聊天对话客户端模块。

提供统一的聊天对话接口，支持 vLLM（OpenAI 兼容协议）和 Ollama 两种后端提供商。
通过 LangChain ChatOpenAI 客户端对接 vLLM，通过 HTTP 请求对接 Ollama。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import requests
from langchain_openai import ChatOpenAI

from rag_vllm.endpoints import (
    build_auth_headers,
    get_ollama_chat_endpoint,
    get_openai_base_url,
    normalize_provider,
)


class VLLMChatClient:
    """
    统一的聊天对话客户端。

    封装 vLLM 和 Ollama 两种 LLM 后端的调用逻辑，
    对外提供一致的 ``invoke`` 接口，根据 provider 自动选择调用方式。
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float,
        temperature: float = 0.1,
        provider: str = "vllm",
    ) -> None:
        """
        初始化聊天客户端，根据 provider 选择对应的后端实现。

        Args:
            model: 模型名称，如 "llama3"、"qwen2" 等。
            api_key: API 密钥，用于 vLLM/OpenAI 兼容接口认证。
            base_url: 服务基础 URL，如 "http://localhost:8000"。
            timeout: 请求超时时间（秒）。
            temperature: 生成温度，控制输出随机性，默认 0.1。
            provider: 提供商标识，支持 "vllm"、"ollama"、"none"。
        """
        self.provider = normalize_provider(provider)
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.base_url = base_url
        self.api_key = api_key

        if self.provider == "none":
            self._client = None  # 禁用模式，不创建客户端
            return

        if self.provider == "vllm":
            # 使用 LangChain 的 ChatOpenAI 客户端对接 vLLM（OpenAI 兼容协议）
            self._client = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=get_openai_base_url(base_url),
                timeout=timeout,
                temperature=temperature,
            )
        else:
            self._client = None  # Ollama 模式下不使用 LangChain 客户端

    def invoke(
        self,
        messages: Sequence[tuple[str, str]],
        *,
        max_tokens: int | None = None,
        disable_thinking: bool = False,
        extra_body: Mapping[str, Any] | None = None,
    ) -> str:
        """
        发送对话消息并获取模型回复。

        Args:
            messages: 消息序列，每个元素为 (role, content) 元组。
                      role 通常为 "system"、"user" 或 "assistant"。
            max_tokens: 生成回复的最大 token 数，None 表示使用模型默认值。
            disable_thinking: 是否在支持的 vLLM/Qwen chat template 中关闭思考模式。
            extra_body: 透传给 OpenAI 兼容接口的额外请求体字段。

        Returns:
            str: 模型生成的回复文本（已去除首尾空白）。

        Raises:
            RuntimeError: 当 provider 设置为 "none"（禁用模式）时抛出。
        """
        if self.provider == "none":
            raise RuntimeError("LLM provider is disabled.")
        if self.provider == "ollama":
            return self._invoke_ollama(messages, max_tokens=max_tokens)

        # vLLM 模式：通过 LangChain ChatOpenAI 客户端调用
        kwargs = {}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if extra_body or disable_thinking:
            merged_extra_body: dict[str, Any] = dict(extra_body or {})
            if disable_thinking:
                chat_template_kwargs = dict(merged_extra_body.get("chat_template_kwargs") or {})
                chat_template_kwargs["enable_thinking"] = False
                merged_extra_body["chat_template_kwargs"] = chat_template_kwargs
            kwargs["extra_body"] = merged_extra_body
        response = self._client.invoke(list(messages), **kwargs)
        content = getattr(response, "content", response)
        return str(content).strip()

    def _invoke_ollama(
        self,
        messages: Sequence[tuple[str, str]],
        *,
        max_tokens: int | None = None,
    ) -> str:
        """
        通过 Ollama HTTP API 发送聊天请求。

        Args:
            messages: 消息序列，每个元素为 (role, content) 元组。
            max_tokens: 生成回复的最大 token 数，None 表示使用模型默认值。

        Returns:
            str: Ollama 模型生成的回复文本（已去除首尾空白）。

        Raises:
            requests.HTTPError: 当 HTTP 请求失败时抛出。
        """
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": role,
                    "content": content,
                }
                for role, content in messages
            ],
            "stream": False,  # 不使用流式输出
            "options": {
                "temperature": self.temperature,
            },
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        response = requests.post(
            get_ollama_chat_endpoint(self.base_url),
            json=payload,
            headers=build_auth_headers(""),  # Ollama 通常不需要认证
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        message = body.get("message") or {}
        content = message.get("content", "")
        return str(content).strip()
