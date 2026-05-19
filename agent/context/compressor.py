"""上下文压缩器模块。

在生成答案之前，使用 LLM 从较长的检索结果中提取与用户查询
最相关的关键句子，从而压缩上下文长度，提升生成质量。
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from rag.config import RagConfig
from rag.utils.logger import get_logger
from rag_vllm import get_openai_base_url


class ContextCompressor:
    """上下文压缩器。

    在生成答案之前压缩较长的证据段落，通过 LLM 提取与查询
    最相关的关键句子，去除无关内容，控制上下文长度。
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化上下文压缩器。

        Args:
            config: RAG 配置对象，包含 LLM 模型名称、API 密钥、
                基础 URL 和请求超时时间等参数。
        """
        self.config = config
        self.llm = ChatOpenAI(
            model=config.llm_model,
            api_key=config.vllm_api_key,
            base_url=get_openai_base_url(config.llm_base_url),
            temperature=0.0,  # 使用零温度确保提取结果的确定性和一致性
            timeout=config.model_request_timeout,
        )
        self.logger = get_logger(__name__)

    def compress(self, text: str, query: str, max_chars: int = 2000) -> str:
        """压缩文本，提取与查询相关的关键句子。

        如果文本长度不超过 max_chars，则直接返回原文；
        否则调用 LLM 提取关键句子，并确保结果不超过 max_chars。

        Args:
            text: 待压缩的原始文本。
            query: 用户查询文本，用于判断相关性。
            max_chars: 压缩后的最大字符数，默认为 2000。

        Returns:
            压缩后的文本字符串。如果提取失败，回退到简单截断。
        """
        if not text or not text.strip():
            return ""
        if len(text) <= max_chars:
            return text

        try:
            key_sentences = self.extract_key_sentences(text, query)
            if not key_sentences.strip():
                return text[:max_chars]
            if len(key_sentences) > max_chars:
                truncated = key_sentences[:max_chars]
                # 在最后一个标点符号处截断，避免句子被截断
                last_punct = max(
                    truncated.rfind("。"),
                    truncated.rfind("！"),
                    truncated.rfind("？"),
                    truncated.rfind("."),
                )
                if last_punct > max_chars * 0.5:
                    return truncated[: last_punct + 1]
                return truncated
            return key_sentences
        except Exception as exc:
            self.logger.warning("上下文压缩失败，回退到截断： %s", exc)
            return text[:max_chars]

    def extract_key_sentences(self, text: str, query: str) -> str:
        """使用 LLM 从文本中提取与查询相关的关键句子。

        Args:
            text: 待提取的原始文本。
            query: 用户查询文本，用于判断句子相关性。

        Returns:
            提取的关键句子字符串。如果提取失败，返回空字符串。
        """
        prompt = self._build_extraction_prompt(text, query)
        try:
            response = self.llm.invoke([("human", prompt)])
            content = getattr(response, "content", response)
            return str(content).strip()
        except Exception as exc:
            self.logger.warning("关键句提取失败: %s", exc)
            return ""

    def _build_extraction_prompt(self, text: str, query: str) -> str:
        """构建关键句子提取的提示词。

        Args:
            text: 待提取的原始文本。
            query: 用户查询文本。

        Returns:
            构建好的提示词字符串。
        """
        return (
            "你是一个文本信息提取专家。请从以下文本中提取与用户查询最相关的关键句子。\n\n"
            "要求：\n"
            "1. 只保留与查询直接相关的句子，删除无关内容\n"
            "2. 保持原文表达不变，不要改写或总结\n"
            "3. 按照原文顺序排列提取的句子\n"
            "4. 如果多个相邻句子都与查询相关，可以连续保留\n"
            "5. 只输出提取的句子，不要添加任何解释或前缀\n\n"
            f"用户查询：{query}\n\n"
            f"待提取文本：\n{text}\n\n"
            "请输出提取的关键句子："
        )
