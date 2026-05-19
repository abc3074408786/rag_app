"""
端点构建与提供商规范化模块。

提供统一的 API 端点 URL 构建函数和提供商（provider）名称规范化工具。
支持 vLLM（OpenAI 兼容协议）和 Ollama 两种服务端的后缀自动识别与拼接。
"""

from __future__ import annotations


def normalize_provider(provider: str | None, default: str = "vllm") -> str:
    """
    规范化提供商名称。

    将各种别名统一映射为标准名称 "vllm"、"ollama" 或 "none"。
    支持的别名映射：
    - "openai" / "openai-compatible" / "local-vllm" -> "vllm"
    - "disabled" / "off" -> "none"

    Args:
        provider: 原始提供商名称，支持 None（使用默认值）。
        default: 当 provider 为 None 或空字符串时使用的默认值，默认 "vllm"。

    Returns:
        str: 规范化后的提供商名称。

    Raises:
        ValueError: 当提供商名称不在支持的范围内时抛出。
    """
    normalized = (provider or default).strip().lower().replace("_", "-")
    aliases = {
        "openai": "vllm",
        "openai-compatible": "vllm",
        "local-vllm": "vllm",
        "disabled": "none",
        "off": "none",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"vllm", "ollama", "none"}:
        raise ValueError(f"Unsupported provider: {normalized}")
    return normalized


def get_vllm_root_url(base_url: str) -> str:
    """
    从 vLLM/OpenAI 兼容接口的 URL 中提取根地址。

    自动识别并去除常见后缀（如 /v1/rerank、/v1/embeddings、/v1/chat/completions、/v1），
    返回纯净的服务根 URL。

    Args:
        base_url: 可能包含路径后缀的服务 URL。

    Returns:
        str: 去除已知后缀后的根 URL。
    """
    normalized = base_url.strip().rstrip("/")
    for suffix in ("/v1/rerank", "/v1/embeddings", "/v1/chat/completions", "/v1"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def get_openai_base_url(base_url: str) -> str:
    """
    构建 OpenAI 兼容接口的基础 URL。

    在根 URL 后追加 ``/v1`` 路径，用于对接 vLLM 的 OpenAI 兼容 API。

    Args:
        base_url: 服务 URL（可包含或不包含 /v1 后缀）。

    Returns:
        str: 格式为 "{root_url}/v1" 的 OpenAI 兼容基础 URL。
    """
    return f"{get_vllm_root_url(base_url)}/v1"


def get_rerank_endpoint(base_url: str) -> str:
    """
    构建 Rerank API 的完整端点 URL。

    Args:
        base_url: 服务 URL。

    Returns:
        str: 格式为 "{root_url}/v1/rerank" 的 Rerank 端点 URL。
    """
    return f"{get_vllm_root_url(base_url)}/v1/rerank"


def get_score_endpoint(base_url: str) -> str:
    """
    构建 Score API 的完整端点 URL。

    vLLM 的 score 接口通常用于 reranker 模型对 (query, document) 对进行打分。

    Args:
        base_url: 服务 URL。

    Returns:
        str: 格式为 "{root_url}/v1/score" 的 Score 端点 URL。
    """
    return f"{get_vllm_root_url(base_url)}/v1/score"


def get_ollama_root_url(base_url: str) -> str:
    """
    从 Ollama 服务的 URL 中提取根地址。

    自动识别并去除常见 Ollama API 后缀（如 /api/chat、/api/generate、/api/embed、/api/embeddings）。

    Args:
        base_url: 可能包含 Ollama 路径后缀的服务 URL。

    Returns:
        str: 去除已知后缀后的 Ollama 根 URL。
    """
    normalized = base_url.strip().rstrip("/")
    for suffix in ("/api/chat", "/api/generate", "/api/embed", "/api/embeddings"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def get_ollama_chat_endpoint(base_url: str) -> str:
    """
    构建 Ollama 聊天 API 的完整端点 URL。

    如果输入 URL 已经以 /api/chat 或 /api/generate 结尾，则直接返回；
    否则在根 URL 后追加 /api/chat。

    Args:
        base_url: Ollama 服务 URL。

    Returns:
        str: Ollama 聊天端点的完整 URL。
    """
    normalized = base_url.strip().rstrip("/")
    if normalized.endswith(("/api/chat", "/api/generate")):
        return normalized
    return f"{get_ollama_root_url(base_url)}/api/chat"


def get_ollama_embed_endpoint(base_url: str) -> str:
    """
    构建 Ollama Embedding API 的完整端点 URL。

    如果输入 URL 已经以 /api/embed 或 /api/embeddings 结尾，则直接返回；
    否则在根 URL 后追加 /api/embed。

    Args:
        base_url: Ollama 服务 URL。

    Returns:
        str: Ollama Embedding 端点的完整 URL。
    """
    normalized = base_url.strip().rstrip("/")
    if normalized.endswith(("/api/embed", "/api/embeddings")):
        return normalized
    return f"{get_ollama_root_url(base_url)}/api/embed"


def build_auth_headers(api_key: str) -> dict[str, str]:
    """
    构建包含认证信息的 HTTP 请求头。

    始终包含 Content-Type: application/json。
    当 api_key 非空时，额外添加 Authorization: Bearer {api_key} 头。

    Args:
        api_key: API 密钥字符串。为空字符串时不添加认证头。

    Returns:
        dict[str, str]: HTTP 请求头字典。
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers
