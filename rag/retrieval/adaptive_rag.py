# -*- coding: utf-8 -*-
"""
自适应 RAG + CRAG + HyDE 模块

功能：
1. 自适应 RAG：根据查询复杂度自动选择策略（直接回答/标准检索/查询改写/问题分解）
2. CRAG (Corrective RAG)：检索后判断结果相关性，不相关时改写查询重试
3. HyDE (Hypothetical Document Embeddings)：用 LLM 生成假设文档再做检索
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag.config import RagConfig
from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger


logger = get_logger(__name__)


# ============================================================
# 自适应 RAG 路由
# ============================================================

_ADAPTIVE_ROUTE_PROMPT = """\
你是一个 RAG 系统的查询路由器。根据用户问题，判断最佳的处理策略。

策略选项：
- "direct": 简单问候、闲聊、不需要检索的问题
- "simple": 简单的事实性问题，标准检索即可
- "rewrite": 需要改写才能更好检索的问题（模糊、口语化、有指代）
- "decompose": 复杂的多部分问题，需要拆解为子问题分别检索

只返回一个 JSON 对象，格式: {{"strategy": "..."}}
不要解释。

用户问题：{query}
"""

_DECOMPOSE_PROMPT = """\
将以下复杂问题拆解为 2-4 个独立的子问题，每个子问题可以独立检索回答。
用 JSON 数组格式返回，例如 ["子问题1", "子问题2"]
不要解释，只返回 JSON 数组。

问题：{query}
"""


class AdaptiveRAGRouter:
    """自适应 RAG 路由器：根据查询复杂度选择处理策略。"""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self._llm_client = None

    def _get_llm_client(self):
        if self._llm_client is None:
            from rag_vllm import VLLMChatClient
            model = self.config.adaptive_rag_model or self.config.llm_model
            self._llm_client = VLLMChatClient(
                model=model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.llm_base_url,
                timeout=self.config.model_request_timeout,
                temperature=0.1,
                provider=self.config.llm_provider,
            )
        return self._llm_client

    def route(self, query: str) -> str:
        """判断查询应该使用的策略。

        Returns:
            策略字符串: "direct" | "simple" | "rewrite" | "decompose"
        """
        try:
            client = self._get_llm_client()
            prompt = _ADAPTIVE_ROUTE_PROMPT.format(query=query)
            response = client.invoke([("human", prompt)])
            match = re.search(r'"strategy"\s*:\s*"(\w+)"', response)
            if match:
                strategy = match.group(1)
                if strategy in ("direct", "simple", "rewrite", "decompose"):
                    logger.info("自适应路由: query=%s -> strategy=%s", query[:50], strategy)
                    return strategy
        except Exception as exc:
            logger.warning("自适应路由判断失败，回退到 simple: %s", exc)
        return "simple"

    def decompose(self, query: str) -> list[str]:
        """将复杂问题分解为子问题。"""
        try:
            client = self._get_llm_client()
            prompt = _DECOMPOSE_PROMPT.format(query=query)
            response = client.invoke([("human", prompt)])
            match = re.search(r"\[.*\]", response, re.DOTALL)
            if match:
                items = json.loads(match.group())
                if isinstance(items, list):
                    return [str(q).strip() for q in items if str(q).strip()]
        except Exception as exc:
            logger.warning("问题分解失败: %s", exc)
        return [query]


# ============================================================
# CRAG (Corrective RAG)
# ============================================================

_CRAG_RELEVANCE_PROMPT = """\
判断以下检索结果与用户问题的相关性。

用户问题：{query}

检索结果摘要：
{snippets}

请评估检索结果与问题的相关程度，返回一个 JSON 对象：
{{"relevant": true/false, "confidence": 0.0-1.0, "reason": "简短理由"}}
只返回 JSON，不要解释。
"""


class CRAGValidator:
    """CRAG 验证器：检索后判断结果相关性。"""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self._llm_client = None

    def _get_llm_client(self):
        if self._llm_client is None:
            from rag_vllm import VLLMChatClient
            self._llm_client = VLLMChatClient(
                model=self.config.llm_model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.llm_base_url,
                timeout=self.config.model_request_timeout,
                temperature=0.1,
                provider=self.config.llm_provider,
            )
        return self._llm_client

    def check_relevance(self, query: str, retrievals: list[RetrievalItem]) -> bool:
        """检查检索结果是否与查询相关。

        Returns:
            True 表示相关，False 表示不相关需要重试。
        """
        if not retrievals:
            return False

        # 取前 3 个结果的摘要
        snippets = "\n---\n".join(
            item.document.page_content[:300] for item in retrievals[:3]
        )

        try:
            client = self._get_llm_client()
            prompt = _CRAG_RELEVANCE_PROMPT.format(query=query, snippets=snippets)
            response = client.invoke([("human", prompt)])
            match = re.search(r'"relevant"\s*:\s*(true|false)', response, re.IGNORECASE)
            if match:
                is_relevant = match.group(1).lower() == "true"
                logger.info("CRAG 相关性检查: query=%s, relevant=%s", query[:50], is_relevant)
                return is_relevant
        except Exception as exc:
            logger.warning("CRAG 相关性检查失败，默认为相关: %s", exc)
        return True


# ============================================================
# HyDE (Hypothetical Document Embeddings)
# ============================================================

_HYDE_PROMPT = """\
请针对以下问题，写一段可能出现在相关文档中的内容（100-200字）。
不要回答问题本身，而是生成一段假想的文档片段，这段内容如果存在的话，应该能回答这个问题。

问题：{query}
"""


class HyDEGenerator:
    """HyDE 生成器：生成假设文档用于检索。"""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self._llm_client = None

    def _get_llm_client(self):
        if self._llm_client is None:
            from rag_vllm import VLLMChatClient
            self._llm_client = VLLMChatClient(
                model=self.config.llm_model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.llm_base_url,
                timeout=self.config.model_request_timeout,
                temperature=0.5,
                provider=self.config.llm_provider,
            )
        return self._llm_client

    def generate_hypothetical_doc(self, query: str) -> str:
        """生成假设文档文本，用于替代原始 query 做向量检索。"""
        try:
            client = self._get_llm_client()
            prompt = _HYDE_PROMPT.format(query=query)
            response = client.invoke([("human", prompt)])
            logger.info("HyDE 假设文档: query=%s, doc=%s...", query[:40], response[:80])
            return response.strip()
        except Exception as exc:
            logger.warning("HyDE 生成失败，使用原始查询: %s", exc)
            return query

