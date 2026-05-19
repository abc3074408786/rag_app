# -*- coding: utf-8 -*-
"""
长上下文压缩模块

功能：当检索到多个 chunk 总量过长时，先用 LLM 对每个 chunk 做摘要，
保留与问题最相关的信息，减少送入最终生成 LLM 的 token 数量，降低幻觉风险。
"""

from __future__ import annotations

from rag.config import RagConfig
from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger


logger = get_logger(__name__)


_COMPRESS_PROMPT = """\
请根据用户问题，将以下文档片段压缩为一段简洁的摘要，只保留与问题直接相关的信息。
如果片段与问题完全无关，返回空字符串。

用户问题：{query}

文档片段：
{text}

压缩后的摘要（不超过{max_chars}字）：
"""


class ContextCompressor:
    """上下文压缩器：将多个 chunk 压缩为精炼的上下文。"""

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

    def compress(
        self,
        query: str,
        retrievals: list[RetrievalItem],
        max_total_chars: int | None = None,
    ) -> list[RetrievalItem]:
        """压缩检索结果中过长的上下文。

        对总长度超过阈值的检索结果，逐个压缩其 page_content。

        Args:
            query: 用户查询。
            retrievals: 检索结果列表。
            max_total_chars: 最大总字符数。

        Returns:
            压缩后的检索结果列表（修改 page_content）。
        """
        if not retrievals:
            return retrievals

        max_chars = max_total_chars or self.config.context_compression_max_tokens * 4

        # 计算总长度
        total_len = sum(len(item.document.page_content) for item in retrievals)
        if total_len <= max_chars:
            return retrievals  # 不需要压缩

        logger.info("上下文压缩: 总长度 %d > %d，开始压缩", total_len, max_chars)

        # 每个 chunk 分配的最大长度
        per_chunk_max = max(200, max_chars // len(retrievals))

        client = self._get_llm_client()
        compressed: list[RetrievalItem] = []

        for item in retrievals:
            text = item.document.page_content
            if len(text) <= per_chunk_max:
                compressed.append(item)
                continue

            try:
                prompt = _COMPRESS_PROMPT.format(
                    query=query,
                    text=text[:2000],  # 防止送入过长
                    max_chars=per_chunk_max,
                )
                summary = client.invoke([("human", prompt)]).strip()
                if summary:
                    from langchain_core.documents import Document
                    new_doc = Document(
                        page_content=summary,
                        metadata={**item.document.metadata, "compressed": True},
                    )
                    compressed.append(RetrievalItem(
                        document=new_doc,
                        score=item.score,
                        stage=item.stage,
                    ))
                else:
                    compressed.append(item)
            except Exception as exc:
                logger.warning("压缩单个 chunk 失败: %s", exc)
                compressed.append(item)

        new_total = sum(len(item.document.page_content) for item in compressed)
        logger.info("上下文压缩完成: %d -> %d 字符", total_len, new_total)
        return compressed

