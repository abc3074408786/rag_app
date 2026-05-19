"""
rag_vllm 子包入口模块。

本模块统一导出 rag_vllm 子包中的所有公开组件，包括：
- VLLMChatClient: 聊天对话客户端
- OllamaEmbeddingsClient: Ollama 向量嵌入客户端
- VLLMRerankerClient: 重排序客户端
- VLEmbeddingsClient: 多模态（视觉语言）向量嵌入客户端
- VLRerankerClient: 多模态（视觉语言）重排序客户端
- 各类端点构建与提供商规范化工具函数
"""

from rag_vllm.chat import VLLMChatClient
from rag_vllm.embeddings import OllamaEmbeddingsClient, create_embeddings, create_openai_compatible_embeddings
from rag_vllm.endpoints import (
    build_auth_headers,
    get_ollama_chat_endpoint,
    get_ollama_embed_endpoint,
    get_openai_base_url,
    get_rerank_endpoint,
    get_score_endpoint,
    get_vllm_root_url,
    normalize_provider,
)
from rag_vllm.reranker import VLLMRerankerClient
from rag_vllm.vl_embeddings import VLEmbeddingsClient, create_vl_embeddings
from rag_vllm.vl_reranker import VLRerankerClient, create_vl_reranker

__all__ = [
    "OllamaEmbeddingsClient",
    "VLLMChatClient",
    "VLLMRerankerClient",
    "VLEmbeddingsClient",
    "VLRerankerClient",
    "build_auth_headers",
    "create_embeddings",
    "create_openai_compatible_embeddings",
    "create_vl_embeddings",
    "create_vl_reranker",
    "get_ollama_chat_endpoint",
    "get_ollama_embed_endpoint",
    "get_openai_base_url",
    "get_rerank_endpoint",
    "get_score_endpoint",
    "get_vllm_root_url",
    "normalize_provider",
]
