# -*- coding: utf-8 -*-
"""
OpenAI 兼容的 /v1/chat/completions 端点。

为 CLAWX / Open WebUI 等智能体客户端提供 OpenAI 兼容接口。

运行模式：
- model="rag"     → 触发知识库检索 + 增强回答（RAG 模式）
- model=其他值     → 直接转发到底层 LLM（直通模式，默认）

智能体自行决定何时调用 RAG，避免每次对话都强制检索。

支持：
- 非流式响应（stream=false）
- 流式 SSE 响应（stream=true）
- 多轮对话历史中的查询改写（RAG 模式）
- /v1/models 端点
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional

import requests as http_requests
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag import RagService
from rag.api.auth import ApiKeyAuthenticator
from rag.api.settings import ApiSettings
from rag.retrieval.query_rewriter import QueryRewriter
from rag.utils.logger import get_logger
from rag_vllm.endpoints import build_auth_headers, get_vllm_root_url

logger = get_logger(__name__)

# ---------------------------------------------------------------
# Pydantic models（OpenAI Chat Completions 格式）
# ---------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str

RAG_MODEL_NAME = "rag"


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="")
    messages: list[ChatMessage] = Field(...)
    temperature: Optional[float] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None)
    stream: Optional[bool] = Field(default=False)
    extra_body: Optional[dict[str, Any]] = Field(default=None)

class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"

class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ---------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------

def create_openai_router(
    rag_service: RagService,
    authenticator: ApiKeyAuthenticator,
    settings: ApiSettings,
) -> APIRouter:
    """创建 OpenAI 兼容路由。

    Args:
        rag_service: RAG 核心服务。
        authenticator: API Key 认证器。
        settings: API 设置。

    Returns:
        FastAPI APIRouter 实例。
    """
    config = rag_service.config
    router = APIRouter()
    rewriter = QueryRewriter(config)
    llm_chat_url = f"{get_vllm_root_url(config.llm_base_url)}/v1/chat/completions"

    # ---------- /v1/models ----------

    @router.get("/v1/models")
    def list_models(
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        """列出可用模型。"""
        _auth_bearer(authorization, authenticator)
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": RAG_MODEL_NAME,
                    "object": "model",
                    "created": now,
                    "owned_by": "local-rag",
                },
                {
                    "id": config.llm_model,
                    "object": "model",
                    "created": now,
                    "owned_by": "vllm",
                },
            ],
        }

    # ---------- /v1/chat/completions ----------

    @router.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatCompletionRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        """OpenAI 兼容的聊天补全接口。

        - model="rag"：触发知识库检索 + 增强回答
        - model=其他：直接转发到底层 LLM
        """
        _auth_bearer(authorization, authenticator)

        if request.model.strip().lower() == RAG_MODEL_NAME:
            return await _handle_rag_chat(request, rag_service, rewriter, settings)
        return await _handle_llm_passthrough(request, config, llm_chat_url)

    return router


# ---------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------

async def _handle_rag_chat(
    request: ChatCompletionRequest,
    rag_service: RagService,
    rewriter: QueryRewriter,
    settings: ApiSettings,
) -> Any:
    """RAG 模式：检索知识库 + LLM 增强回答。"""
    # 提取最后一条 user 消息作为查询
    user_query = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_query = msg.content
            break

    if not user_query:
        raise HTTPException(status_code=400, detail="No user message found in messages.")

    # 构建对话历史（排除最后一条 user 消息）
    chat_history = []
    for msg in request.messages[:-1]:
        chat_history.append({"role": msg.role, "content": msg.content})

    # 查询改写
    rewritten_queries = rewriter.rewrite(user_query, chat_history if chat_history else None)
    primary_query = rewritten_queries[0]
    # 除主查询外的改写结果，传入 ask 以供多路检索使用
    extra_queries = rewritten_queries[1:] if len(rewritten_queries) > 1 else None

    logger.info(
        "RAG 模式请求: 原始查询=%s, 改写=%s",
        user_query[:80], rewritten_queries,
    )

    # RAG 检索 + 生成
    try:
        # 从 extra_body 提取知识库 ID 列表
        kb_ids = None
        if request.extra_body and isinstance(request.extra_body.get("knowledge_base_ids"), list):
            kb_ids = request.extra_body["knowledge_base_ids"]

        result = rag_service.ask(
            primary_query,
            knowledge_base_ids=kb_ids,
            rewritten_queries=extra_queries,
        )
    except Exception as exc:
        logger.error("RAG 问答失败: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # 构建回复文本（答案 + 参考来源）
    answer_text = result.answer
    if result.references:
        answer_text += f"\n\n---\n**参考来源：**\n{result.references}"

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if request.stream:
        return StreamingResponse(
            _stream_response(completion_id, created, request.model, answer_text),
            media_type="text/event-stream",
        )

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=ChatMessage(role="assistant", content=answer_text),
            ),
        ],
    )


async def _handle_llm_passthrough(
    request: ChatCompletionRequest,
    config: Any,
    llm_chat_url: str,
) -> Any:
    """直通模式：将请求原样转发到底层 LLM 服务。"""
    payload: dict[str, Any] = {
        "model": config.llm_model,
        "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        "stream": bool(request.stream),
    }
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.max_tokens is not None:
        payload["max_tokens"] = request.max_tokens

    headers = build_auth_headers(config.vllm_api_key)

    logger.info(
        "LLM 直通请求: model=%s, messages=%d",
        config.llm_model, len(request.messages),
    )

    try:
        resp = http_requests.post(
            llm_chat_url,
            json=payload,
            headers=headers,
            timeout=config.model_request_timeout,
            stream=bool(request.stream),
        )
        resp.raise_for_status()
    except http_requests.RequestException as exc:
        logger.error("LLM 直通请求失败: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM service error: {exc}") from exc

    if request.stream:
        return StreamingResponse(
            _proxy_stream(resp),
            media_type="text/event-stream",
        )

    return resp.json()


async def _proxy_stream(resp: http_requests.Response) -> Any:
    """透传上游 SSE 流到客户端。"""
    try:
        for chunk in resp.iter_content(chunk_size=4096):
            if chunk:
                yield chunk
    finally:
        resp.close()


def _auth_bearer(authorization: str | None, authenticator: ApiKeyAuthenticator) -> None:
    """从 Authorization: Bearer <key> 头中提取 API Key 并认证。

    也兼容直接传 API Key（不带 Bearer 前缀）。
    """
    if not authorization:
        # OpenClaw 有时不带 auth header，尝试放行看 authenticator 是否有默认 key
        authenticator.authorize(None)
        return

    token = authorization
    if token.lower().startswith("bearer "):
        token = token[7:].strip()

    authenticator.authorize(token)


async def _stream_response(
    completion_id: str,
    created: int,
    model: str,
    answer_text: str,
) -> Any:
    """按 SSE 格式流式输出回复。

    将完整回答按句子/段落拆分为多个 chunk 发送，
    模拟 OpenAI 的流式响应行为。
    """
    # 按段落和句子拆分为小块
    chunks = _split_for_streaming(answer_text)

    for chunk_text in chunks:
        data = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": chunk_text},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    # 发送结束标记
    end_data = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(end_data, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _split_for_streaming(text: str, max_chunk_size: int = 40) -> list[str]:
    """将文本拆分为适合流式输出的小块。

    优先在句子边界（。！？\\n）处拆分，
    否则按 max_chunk_size 强制拆分。
    """
    if not text:
        return [""]

    result: list[str] = []
    buffer = ""

    for char in text:
        buffer += char
        # 在句子结束符或换行处拆分
        if char in "。！？\n" or len(buffer) >= max_chunk_size:
            result.append(buffer)
            buffer = ""

    if buffer:
        result.append(buffer)

    return result if result else [""]
