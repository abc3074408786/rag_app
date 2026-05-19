"""Query rewriting for conversational retrieval.

支持两种模式：
1. 轻量模式（默认）：基于对话历史的文本拼接，不需要 LLM 调用
2. LLM 模式（enable_llm_query_rewrite=True）：使用 LLM 做语义改写 + 多角度查询生成
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag.config import RagConfig
from rag.utils.logger import get_logger


_LLM_REWRITE_PROMPT = """\
你是一个检索查询优化专家。给定用户的原始问题和可选的对话历史，你需要：

1. **语义改写**：将问题改写成更适合语义检索的形式，消除指代、补全省略的上下文
2. **多角度查询**：从不同角度生成 {count} 个检索查询，覆盖问题可能涉及的不同方面

要求：
- 每个查询独立完整，不要相互依赖
- 保持查询简洁，每个不超过 50 字
- 用 JSON 数组格式返回，例如 ["查询1", "查询2", "查询3"]
- 不要添加任何解释性文字，只返回 JSON 数组

{history_block}
原始问题：{query}
"""


class QueryRewriter:
    """Generate retrieval queries from a user query and optional chat history.

    支持轻量文本拼接和 LLM 语义改写两种模式。
    """

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.logger = get_logger(__name__)
        self._llm_client = None

    def _get_llm_client(self):
        """延迟初始化 LLM 客户端。"""
        if self._llm_client is None:
            from rag_vllm import VLLMChatClient
            model = self.config.llm_query_rewrite_model or self.config.llm_model
            self._llm_client = VLLMChatClient(
                model=model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.llm_base_url,
                timeout=self.config.model_request_timeout,
                temperature=0.3,
                provider=self.config.llm_provider,
            )
        return self._llm_client

    def rewrite(
        self,
        query: str,
        chat_history: list[dict[str, Any]] | None = None,
        *,
        max_queries: int = 3,
    ) -> list[str]:
        """改写查询。

        当 enable_llm_query_rewrite=True 时使用 LLM 模式，否则使用轻量模式。
        """
        normalized = query.strip()
        if not normalized:
            return []

        if self.config.enable_llm_query_rewrite:
            return self._rewrite_with_llm(normalized, chat_history, max_queries=max_queries)

        return self._rewrite_lightweight(normalized, chat_history, max_queries=max_queries)

    def _rewrite_lightweight(
        self,
        query: str,
        chat_history: list[dict[str, Any]] | None = None,
        *,
        max_queries: int = 3,
    ) -> list[str]:
        """轻量改写：基于对话历史的文本拼接。"""
        if not chat_history:
            return [query]

        context_lines: list[str] = []
        for item in chat_history[-6:]:
            role = str(item.get("role", ""))
            content = str(item.get("content", "")).strip()
            if content:
                context_lines.append(f"{role}: {content}")

        if not context_lines:
            return [query]

        history_query = "\n".join([*context_lines, f"user: {query}"])
        return self._dedupe([query, history_query], max_queries)

    def _rewrite_with_llm(
        self,
        query: str,
        chat_history: list[dict[str, Any]] | None = None,
        *,
        max_queries: int = 3,
    ) -> list[str]:
        """LLM 改写：语义改写 + 多角度查询生成。"""
        count = self.config.multi_angle_query_count
        history_block = ""
        if chat_history:
            lines = []
            for item in chat_history[-6:]:
                role = str(item.get("role", ""))
                content = str(item.get("content", "")).strip()
                if content:
                    lines.append(f"{role}: {content}")
            if lines:
                history_block = "对话历史：\n" + "\n".join(lines)

        prompt = _LLM_REWRITE_PROMPT.format(
            count=count,
            history_block=history_block,
            query=query,
        )

        try:
            client = self._get_llm_client()
            response = client.invoke([("human", prompt)])
            queries = self._parse_llm_response(response, query)
            self.logger.info("LLM 查询改写: 原始=%s, 改写=%s", query[:60], queries)
            # 原始查询始终排第一
            return self._dedupe([query, *queries], max_queries)
        except Exception as exc:
            self.logger.warning("LLM 查询改写失败，回退到轻量模式: %s", exc)
            return self._rewrite_lightweight(query, chat_history, max_queries=max_queries)

    @staticmethod
    def _parse_llm_response(response: str, fallback_query: str) -> list[str]:
        """解析 LLM 返回的 JSON 数组。"""
        # 尝试提取 JSON 数组
        match = re.search(r"\[.*\]", response, re.DOTALL)
        if match:
            try:
                items = json.loads(match.group())
                if isinstance(items, list):
                    return [str(q).strip() for q in items if str(q).strip()]
            except (json.JSONDecodeError, TypeError):
                pass
        # 回退：按行分割
        lines = [line.strip().lstrip("0123456789.-) ") for line in response.strip().split("\n")]
        return [line for line in lines if line and line != fallback_query]

    @staticmethod
    def _dedupe(queries: list[str], max_count: int) -> list[str]:
        """去重并限制数量。"""
        deduped: list[str] = []
        seen: set[str] = set()
        for item in queries:
            if item and item not in seen:
                deduped.append(item)
                seen.add(item)
            if len(deduped) >= max_count:
                break
        return deduped
