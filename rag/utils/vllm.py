"""
vLLM 工具封装模块。

对 ``rag_vllm`` 子包中常用的端点构建与提供商规范化函数进行统一导出，
方便外部模块直接从 ``rag.utils.vllm`` 导入使用。
"""

from rag_vllm import (
    build_auth_headers,
    get_ollama_chat_endpoint,
    get_ollama_embed_endpoint,
    get_openai_base_url,
    get_rerank_endpoint,
    get_vllm_root_url,
    normalize_provider,
)

__all__ = [
    "build_auth_headers",
    "get_ollama_chat_endpoint",
    "get_ollama_embed_endpoint",
    "get_openai_base_url",
    "get_rerank_endpoint",
    "get_vllm_root_url",
    "normalize_provider",
]
