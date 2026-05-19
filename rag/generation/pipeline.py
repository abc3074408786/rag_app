"""
生成管道模块

本模块实现 RAG 系统的核心生成管道，负责：
- 接收用户查询和检索到的上下文片段
- 将上下文格式化为结构化的参考文本
- 调用 LLM 生成基于上下文的有依据答案

生成管道是 RAG 系统的最后一环，将检索阶段获取的
相关文档片段转化为用户可读的、有引用依据的答案。
"""

from __future__ import annotations

from pathlib import Path

from rag.config import RagConfig
from rag.generation.prompts import PromptManager
from rag.schemas import RetrievalItem
from rag_vllm import VLLMChatClient


class GenerationPipeline:
    """生成管道：基于检索上下文生成有依据的答案。"""

    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.prompts = PromptManager(domain="general")
        self.llm = VLLMChatClient(
            model=config.llm_model,
            api_key=config.vllm_api_key,
            base_url=config.llm_base_url,
            timeout=config.model_request_timeout,
            temperature=0.1,
            provider=config.llm_provider,
        )

    def run(self, query: str, retrievals: list[RetrievalItem]) -> str:
        if not retrievals:
            return "未检索到相关上下文。请先建立索引，或换一个更宽泛的问题。"

        context = self._build_context(retrievals)
        system_prompt = self.prompts.get_system_prompt()
        user_prompt = self.prompts.get_qa_prompt(query=query, context=context)
        answer = self.llm.invoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ],
            max_tokens=self.config.llm_answer_max_tokens,
            disable_thinking=True,
        )
        return self._validate_citations(answer, retrievals)

    @staticmethod
    def _normalize_source_name(source: str | None, relative_path: str | None = None) -> str:
        if relative_path:
            return relative_path.strip()
        if not source:
            return "unknown"
        source = str(source).strip()
        return Path(source).name if source else "unknown"

    @staticmethod
    def _extract_valid_citation_tokens(retrievals: list[RetrievalItem]) -> set[str]:
        tokens: set[str] = set()
        for idx, item in enumerate(retrievals, start=1):
            meta = item.document.metadata
            source = meta.get("source", "unknown")
            relative_path = meta.get("relative_path", "")
            file_name = GenerationPipeline._normalize_source_name(source, relative_path)
            page = meta.get("page", "na")

            tokens.add(str(idx))
            tokens.add(f"[{idx}]")
            if file_name:
                tokens.add(file_name)
            if source:
                tokens.add(str(source).strip())
            if relative_path:
                tokens.add(str(relative_path).strip())
            if page not in (None, "", "na"):
                tokens.add(f"{file_name} (page={page})")
                tokens.add(f"{file_name} (第 {page} 页)")
                tokens.add(f"{idx} {file_name} (page={page})")
                tokens.add(f"[来源: {file_name} (page={page})]")
        return {t for t in tokens if t}

    @staticmethod
    def _validate_citations(answer: str, retrievals: list[RetrievalItem]) -> str:
        """Perform a lightweight citation sanity check and append a correction if needed."""
        import re as _re

        valid_tokens = {token.lower() for token in GenerationPipeline._extract_valid_citation_tokens(retrievals)}
        if not answer:
            return answer

        cited_tokens: list[str] = []
        for match in _re.finditer(r'\[(?:来源|出处|参考|source)[：:]\s*([^\]]+)\]', answer, _re.IGNORECASE):
            raw = match.group(1).strip()
            parts = [p.strip() for p in _re.split(r'[;；,，、]', raw) if p.strip()]
            cited_tokens.extend(parts if parts else [raw])
        for match in _re.finditer(r'\[(\d+)\]', answer):
            cited_tokens.append(match.group(1).strip())

        if not cited_tokens:
            return answer

        normalized_cited = {token.lower() for token in cited_tokens}
        if any(token in valid_tokens for token in normalized_cited):
            return answer

        first = retrievals[0].document.metadata
        source = first.get("source", "unknown")
        relative_path = first.get("relative_path", "")
        file_name = GenerationPipeline._normalize_source_name(source, relative_path)
        page = first.get("page", "na")
        correction = f"\n\n[来源: {file_name} (page={page})]"
        return answer.rstrip() + correction

    @staticmethod
    def _build_context(retrievals: list[RetrievalItem]) -> str:
        blocks: list[str] = []
        for idx, item in enumerate(retrievals, start=1):
            meta = item.document.metadata
            source = meta.get("source", "unknown")
            page = meta.get("page", "na")
            relative_path = meta.get("relative_path", "")
            file_name = Path(source).name if source else "unknown"
            display_name = relative_path or file_name
            snippet = item.document.page_content.strip()
            blocks.append(
                f"[{idx}] source={display_name} page={page} score={item.score:.4f}\n{snippet}"
            )
        return "\n\n".join(blocks)
