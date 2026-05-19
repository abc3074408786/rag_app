# -*- coding: utf-8 -*-
"""
LLM 驱动的结构化元数据抽取器。

在索引阶段对每个解析单元（页/Sheet/幻灯片）调用一次 LLM，
从文本中提取结构化字段（标题、日期、作者、主题、关键实体、摘要），
并将抽取结果注入到对应 Document 的 metadata 中，
后续分块时 metadata 会自动继承到每个 chunk。

这样检索时可以按结构化字段做精确过滤，
同时不需要针对每种文档格式编写专用正则规则。
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from langchain_core.documents import Document

from rag.config import RagConfig
from rag.utils.logger import get_logger
from rag_vllm import VLLMChatClient

logger = get_logger(__name__)

# 发送给 LLM 的抽取 Prompt
_EXTRACTION_PROMPT = """\
你是一个文档结构化抽取助手。请从以下文本中提取结构化信息，严格以紧凑单行 JSON 格式输出，不要输出任何其他内容，不要换行或缩进。

要求提取的字段：
- title: 文档标题或核心主题（字符串，如无法确定则为空字符串）
- date: 文中最相关的日期，格式为 YYYY-MM-DD（字符串，如无法确定则为空字符串）
- author: 作者或信息来源（字符串，如无法确定则为空字符串）
- topic: 主题分类，从以下选项中选择最合适的一个：技术、财务、法规、管理、医学、农业、教育、文学、新闻、其他（字符串）
- entities: 文中提到的关键实体（人名、地名、机构名、专业术语），最多10个（字符串数组）
- summary: 50字以内的核心内容摘要（字符串）

输出示例：
{{"title": "2024年度工作报告", "date": "2024-01-15", "author": "张三", "topic": "管理", "entities": ["XX公司", "张三", "李四"], "summary": "本报告总结了2024年度的主要工作成果和下一步计划。"}}

文本（仅取前{max_chars}字符）：
{text}

请输出 JSON："""

# 抽取结果的最大文本输入长度（字符）
_DEFAULT_MAX_EXTRACT_CHARS = 4000
_DEFAULT_MAX_OUTPUT_TOKENS = 512


@dataclass
class ExtractedMetadata:
    """LLM 抽取出的文档级结构化元数据。"""
    title: str = ""
    date: str = ""
    author: str = ""
    topic: str = ""
    entities: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转为可序列化的字典，仅包含非空字段。"""
        result: dict[str, Any] = {}
        if self.title:
            result["llm_title"] = self.title
        if self.date:
            result["llm_date"] = self.date
        if self.author:
            result["llm_author"] = self.author
        if self.topic:
            result["llm_topic"] = self.topic
        if self.entities:
            result["llm_entities"] = ",".join(self.entities)
        if self.summary:
            result["llm_summary"] = self.summary
        return result


class LLMMetadataExtractor:
    """使用 LLM 从文档文本中抽取结构化元数据。

    对每个解析单元（Document）独立调用一次 LLM，
    确保多页 PDF、多 Sheet Excel 等大文档的每个部分都能被准确抽取。
    文本过短（<200 字符）的解析单元自动跳过以节省 LLM 调用。
    """

    # 低于此长度的文本跳过抽取（太短没有抽取价值）
    MIN_TEXT_LENGTH = 200

    # 默认并发数，与 vLLM max-num-seqs 对齐，充分利用批处理能力。
    _DEFAULT_CONCURRENCY = 4
    # 单次抽取最大重试次数。
    _MAX_RETRIES = 2
    # 重试基础退避时间（秒），指数增长。
    _RETRY_BASE_DELAY = 1.0

    def __init__(
        self,
        config: RagConfig,
        max_extract_chars: int = _DEFAULT_MAX_EXTRACT_CHARS,
        max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
        concurrency: int | None = None,
    ) -> None:
        """初始化抽取器。

        Args:
            config: RAG 全局配置，用于创建 LLM 客户端。
            max_extract_chars: 送入 LLM 的最大文本长度（字符），超出部分截断。
            max_output_tokens: LLM 输出上限（token），防止结构化抽取无限生成。
            concurrency: LLM 并发调用数，默认 8（与 vLLM max-num-seqs 对齐）。
        """
        self.config = config
        self.max_extract_chars = max_extract_chars
        self.max_output_tokens = max(32, int(max_output_tokens))
        self.concurrency = concurrency or self._DEFAULT_CONCURRENCY
        self.logger = get_logger(__name__)

        self._client = VLLMChatClient(
            model=config.llm_model,
            api_key=config.vllm_api_key,
            base_url=config.llm_base_url,
            timeout=config.model_request_timeout,
            temperature=0.0,  # 抽取任务用 0 温度保证确定性
            provider=config.llm_provider,
        )

    def enrich_documents(self, documents: list[Document]) -> list[Document]:
        """对文档列表并发执行 LLM 结构化抽取，将结果注入 metadata。

        每个 Document（即解析器输出的一个页面/Sheet/幻灯片）独立抽取一次。
        文本过短（<200字符）的 Document 自动跳过。
        使用线程池并发调用 LLM，充分利用 vLLM 的批处理能力。

        Args:
            documents: 解析阶段输出的 Document 列表。

        Returns:
            注入了结构化 metadata 的 Document 列表（原地修改）。
        """
        # 筛选需要抽取的文档
        tasks: list[tuple[int, Document]] = []
        skipped = 0
        cached = 0
        for idx, doc in enumerate(documents):
            if len(doc.page_content.strip()) < self.MIN_TEXT_LENGTH:
                skipped += 1
            elif self._has_cached_metadata(doc):
                cached += 1
            else:
                tasks.append((idx, doc))

        total = len(documents)
        to_extract = len(tasks)

        self.logger.info(
            "开始 LLM 结构化抽取：共 %d 个解析单元，需抽取 %d 个，跳过 %d 个（过短），缓存 %d 个（已有），并发数 %d",
            total, to_extract, skipped, cached, self.concurrency,
        )

        if not tasks:
            return documents

        # 线程安全的计数器
        lock = Lock()
        counters = {"extracted": 0, "failed": 0, "done": 0}

        def _process(idx_doc: tuple[int, Document]) -> None:
            _, doc = idx_doc
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            truncated_text = doc.page_content[:self.max_extract_chars]

            try:
                metadata = self._extract_single(truncated_text)
                meta_dict = metadata.to_dict()

                if meta_dict:
                    doc.metadata.update(meta_dict)
                    with lock:
                        counters["extracted"] += 1
                    self.logger.debug(
                        "抽取成功 [%s p%s]: %s", source, page, meta_dict,
                    )
            except Exception as exc:
                with lock:
                    counters["failed"] += 1
                self.logger.warning(
                    "LLM 抽取失败 [%s p%s]: %s", source, page, exc,
                )
            finally:
                with lock:
                    counters["done"] += 1
                    done = counters["done"]
                # 每 20 个打印一次进度
                if done % 20 == 0 or done == to_extract:
                    self.logger.info(
                        "LLM 抽取进度：%d / %d（成功 %d，失败 %d）",
                        done, to_extract, counters["extracted"], counters["failed"],
                    )

        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = [executor.submit(_process, task) for task in tasks]
            # 等待所有任务完成
            for future in as_completed(futures):
                future.result()  # 触发异常传播（如果有的话）

        self.logger.info(
            "LLM 结构化抽取完成：成功 %d / 跳过 %d / 失败 %d / 总计 %d 个解析单元",
            counters["extracted"], skipped, counters["failed"], total,
        )

        return documents

    @staticmethod
    def _has_cached_metadata(doc: Document) -> bool:
        """检查文档是否已有 LLM 抽取的元数据（增量索引时跳过）。"""
        return any(doc.metadata.get(k) for k in ("llm_title", "llm_date", "llm_author", "llm_topic"))

    def _extract_single(self, text: str) -> ExtractedMetadata:
        """对单个文本执行 LLM 抽取，带重试和指数退避。

        Args:
            text: 待抽取的文本（已截断）。

        Returns:
            抽取出的结构化元数据。
        """
        prompt = _EXTRACTION_PROMPT.format(
            text=text,
            max_chars=self.max_extract_chars,
        )
        messages = [
            ("system", "你是一个严格输出 JSON 的结构化信息抽取助手。不要输出思考过程、解释或 markdown，只输出最终 JSON。"),
            ("user", prompt),
        ]

        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES + 1):
            try:
                response = self._client.invoke(
                    messages,
                    max_tokens=self.max_output_tokens,
                    disable_thinking=True,
                )
                result = self._parse_response(response)
                # Schema 校验：至少一个非空字段才算有效
                if not self._is_valid_result(result):
                    if attempt < self._MAX_RETRIES:
                        self.logger.debug("抽取结果字段全空，重试 (%d/%d)", attempt + 1, self._MAX_RETRIES)
                        time.sleep(self._RETRY_BASE_DELAY * (2 ** attempt))
                        continue
                return result
            except Exception as exc:
                last_exc = exc
                if attempt < self._MAX_RETRIES:
                    delay = self._RETRY_BASE_DELAY * (2 ** attempt)
                    self.logger.debug(
                        "LLM 抽取异常，%0.1fs 后重试 (%d/%d): %s",
                        delay, attempt + 1, self._MAX_RETRIES, exc,
                    )
                    time.sleep(delay)
                else:
                    self.logger.warning("LLM 抽取最终失败（重试 %d 次）: %s", self._MAX_RETRIES, exc)

        return ExtractedMetadata()

    @staticmethod
    def _is_valid_result(result: ExtractedMetadata) -> bool:
        """校验抽取结果是否有效（至少一个非空字段）。"""
        return bool(result.title or result.date or result.author or result.topic or result.entities or result.summary)

    @staticmethod
    def _parse_response(response: str) -> ExtractedMetadata:
        """解析 LLM 返回的 JSON 字符串为 ExtractedMetadata。

        支持处理 LLM 输出中可能包含的 markdown 代码块标记。

        Args:
            response: LLM 返回的原始字符串。

        Returns:
            解析后的 ExtractedMetadata 对象。
        """
        # 清理可能的 markdown 代码块标记
        cleaned = response.strip()
        if cleaned.startswith("```"):
            # 去掉 ```json 或 ``` 开头和结尾
            lines = cleaned.split("\n")
            # 去掉首行 ```json 和末行 ```
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # 尝试从响应中找到第一个 JSON 对象
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    data = json.loads(cleaned[start:end])
                except json.JSONDecodeError:
                    logger.warning("无法解析 LLM 返回的 JSON: %s", cleaned[:200])
                    return ExtractedMetadata()
            else:
                logger.warning("LLM 返回内容不包含 JSON: %s", cleaned[:200])
                return ExtractedMetadata()

        entities = data.get("entities", [])
        if isinstance(entities, str):
            entities = [e.strip() for e in entities.split(",") if e.strip()]

        return ExtractedMetadata(
            title=str(data.get("title", "")).strip(),
            date=str(data.get("date", "")).strip(),
            author=str(data.get("author", "")).strip(),
            topic=str(data.get("topic", "")).strip(),
            entities=entities[:10],
            summary=str(data.get("summary", "")).strip(),
        )


__all__ = ["LLMMetadataExtractor", "ExtractedMetadata"]
