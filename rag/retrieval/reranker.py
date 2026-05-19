"""
重排序模块

提供基于 vLLM 的检索结果重排序功能：
- 使用 vLLM 部署的重排序模型对检索候选结果进行精排
- 支持自动降级：重排序不可用时返回原始排序结果
"""

from __future__ import annotations

from rag.config import RagConfig
from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger
from rag_vllm import VLLMRerankerClient


class VLLMReranker:
    """RAG 检索结果重排序器。

    封装 vLLM 重排序客户端，对混合检索的候选结果进行精排，
    提升最终返回结果与查询的相关性。
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化重排序器。

        Args:
            config: RAG 全局配置对象，包含重排序模型名称、API 地址等参数。
        """
        self.logger = get_logger(__name__)
        self.client = VLLMRerankerClient(
            model=config.reranker_model,
            api_key=config.vllm_api_key,
            base_url=config.reranker_base_url,
            timeout=config.model_request_timeout,
            provider=config.reranker_provider,
            # If native /v1/rerank is unavailable, fall back to embedding similarity rerank.
            fallback_embedding_model=config.embedding_model,
            fallback_embedding_base_url=config.embedding_base_url,
            fallback_embedding_api_key=config.vllm_api_key,
        )

    @property
    def is_available(self) -> bool:
        """检查重排序服务是否可用。

        Returns:
            bool: 重排序服务可用时返回 True，否则返回 False。
        """
        return self.client.is_available

    def rerank(self, query: str, candidates: list[RetrievalItem], top_k: int) -> list[RetrievalItem]:
        """对检索候选结果进行重排序。

        使用 vLLM 重排序模型对候选文档重新评分，返回相关性最高的 top_k 个结果。
        若重排序服务不可用或调用失败，返回原始排序的前 top_k 个结果。

        Args:
            query: 用户查询文本。
            candidates: 待重排序的检索候选结果列表。
            top_k: 返回结果的最大数量。

        Returns:
            重排序后的检索结果列表，按相关性分数降序排列。
        """
        if not candidates or not self.is_available:
            return candidates[:top_k]

        try:
            # 截取文档内容前 4000 字符送入重排序模型
            results = self.client.rerank(
                query=query,
                documents=[item.document.page_content[:4000] for item in candidates],
                top_k=top_k,
            )
        except Exception as exc:
            self.logger.warning("使用 vLLM 重排序失败: %s", exc)
            return candidates[:top_k]

        # 解析重排序结果
        rescored: list[RetrievalItem] = []
        for result in results:
            try:
                index = int(result["index"])
                score = float(result["score"])
            except (KeyError, TypeError, ValueError):
                continue
            if not 0 <= index < len(candidates):
                continue
            rescored.append(
                RetrievalItem(
                    document=candidates[index].document,
                    score=score,
                    stage="rerank",
                )
            )

        # 重排序失败时返回原始结果
        if not rescored:
            return candidates[:top_k]
        return rescored[:top_k]

