# -*- coding: utf-8 -*-
"""
输出质量评估器

功能：评估 RAG 生成答案的质量（忠实度、相关性、完整性）。
通过 LLM 驱动的多维度评估，量化生成答案的质量水平，
为系统优化和结果筛选提供客观依据。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

from rag.config import RagConfig
from rag.generation.citation import CitationReport
from rag.utils.logger import get_logger
from rag_vllm import VLLMChatClient


@dataclass
class EvaluationResult:
    """评估结果数据结构。

    Attributes:
        status:            评估状态，ok 表示评估成功，unavailable 表示评估器不可用
        faithfulness:      忠实度分数（0~1），答案是否基于上下文
        relevance:         相关性分数（0~1），答案是否回答了查询
        completeness:      完整性分数（0~1），答案是否覆盖了查询的各个方面
        overall:           综合得分（0~1），三个维度的加权平均
        citation_quality:  引用质量分数（0~1），衡量引用覆盖率和引用有效性
        details:           评估详情文本，包含各维度的具体分析
        error_code:        评估失败时的机器可读错误码
        error_message:     评估失败时的原始错误信息
    """

    status: str
    faithfulness: float | None
    relevance: float | None
    completeness: float | None
    overall: float | None
    citation_quality: float | None
    details: str
    timings: dict[str, float] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None


class OutputEvaluator:
    """输出质量评估器。

    利用大语言模型从忠实度、相关性、完整性三个维度
    对 RAG 系统生成的答案进行综合质量评估。
    """

    def __init__(self, config: RagConfig) -> None:
        """初始化输出质量评估器。

        Args:
            config: RAG 全局配置对象，包含模型服务地址、密钥等参数。
        """
        self.config = config
        # 初始化 LLM 客户端，使用较低温度以确保评估结果的稳定性
        self.llm = VLLMChatClient(
            model=config.llm_model,
            api_key=config.vllm_api_key,
            base_url=config.llm_base_url,
            temperature=0.0,  # 零温度，确保评估结果的一致性
            timeout=config.model_request_timeout,
            provider=config.llm_provider,
        )
        # 模块级日志记录器
        self.logger = get_logger(__name__)

    def evaluate(
        self,
        query: str,
        answer: str,
        context: str,
        citation_report: CitationReport | None = None,
    ) -> EvaluationResult:
        """综合评估生成答案的质量。

        使用同一份上下文执行忠实度、相关性、完整性三个维度的评估，
        并计算加权综合得分。

        Args:
            query:   用户查询文本
            answer:  LLM 生成的答案文本
            context: 检索到的上下文文本

        Returns:
            EvaluationResult 包含各维度分数和综合得分的评估结果
        """
        self.logger.info("开始评估答案质量")

        citation_quality = self._calculate_citation_quality(answer, citation_report)
        timings: dict[str, float] = {}

        try:
            scores = self._evaluate_with_llm(query, answer, context)
            timings.update(getattr(self, "_last_eval_timings", {}))
            timings["llm_eval_ms"] = round(
                timings.get("prompt_build_ms", 0.0)
                + timings.get("llm_ms", 0.0)
                + timings.get("parse_ms", 0.0),
                2,
            )
        except Exception as exc:
            error_code = self._classify_evaluation_error(exc)
            self.logger.warning("答案质量评估不可用: %s", exc)
            return EvaluationResult(
                status="unavailable",
                faithfulness=None,
                relevance=None,
                completeness=None,
                overall=None,
                citation_quality=citation_quality,
                details=self._build_unavailable_details(
                    error_code=error_code,
                    error_message=str(exc),
                    citation_quality=citation_quality,
                ),
                timings=timings,
                error_code=error_code,
                error_message=str(exc),
            )

        scores, deductions = self._apply_quality_caps(query, scores)
        faithfulness = scores["faithfulness"]
        relevance = scores["relevance"]
        completeness = scores["completeness"]

        # 计算综合得分（加权平均：忠实度 0.4，相关性 0.35，完整性 0.25）
        overall = (
            0.4 * faithfulness + 0.35 * relevance + 0.25 * completeness
        )

        # 构建评估详情
        deduction_text = ""
        if deductions:
            deduction_text = "\n扣分依据：\n" + "\n".join(f"- {item}" for item in deductions)

        detail_lines = [
            "质量评估报告：",
            self._format_metric_line("忠实度（Faithfulness）", faithfulness),
            self._format_metric_line("相关性（Relevance）", relevance),
            self._format_metric_line("完整性（Completeness）", completeness),
            self._format_metric_line("综合得分（Overall）", overall),
        ]
        if citation_quality is not None:
            detail_lines.append(
                self._format_metric_line("引用质量（Citation Quality）", citation_quality)
            )
        details = "\n".join(detail_lines) + deduction_text

        self.logger.info(
            "评估完成 - 忠实度: %.2f, 相关性: %.2f, 完整性: %.2f, 综合: %.2f, 引用质量: %s",
            faithfulness,
            relevance,
            completeness,
            overall,
            f"{citation_quality:.2f}" if citation_quality is not None else "n/a",
        )

        return EvaluationResult(
            status="ok",
            faithfulness=faithfulness,
            relevance=relevance,
            completeness=completeness,
            overall=overall,
            citation_quality=citation_quality,
            details=details,
            timings=timings,
        )

    def _evaluate_with_llm(
        self, query: str, answer: str, context: str
    ) -> dict[str, float]:
        """使用同一份上下文对答案质量做结构化评估。"""
        prompt_build0 = time.perf_counter()
        prompt = (
            "你是严格的 RAG 答案质量评估员。请基于“用户问题、检索上下文、答案”"
            "同时评估三个维度，并只输出 JSON。\n\n"
            "打分规则：\n"
            "- faithfulness 忠实度：答案中的事实是否都能被上下文明确支持；"
            "只要有上下文外新增事实、过度推断或无法验证的具体说法，就不能给 1.0。\n"
            "- relevance 相关性：答案是否直接回答用户问题；泛泛而谈、偏题或包含大量无关内容要扣分。\n"
            "- completeness 完整性：答案是否在给定上下文可支持的范围内覆盖问题所需的主要方面；"
            "如果上下文本身缺少信息，答案如明确说明证据不足，不应因此额外扣分。\n\n"
            "分值含义：\n"
            "- 1.0：完全满足该维度，且没有可指出的缺陷。\n"
            "- 0.8~0.9：整体很好，但存在轻微遗漏、表述不够精确或少量合理推断。\n"
            "- 0.6~0.7：基本可用，但有明显遗漏、概括过度或部分信息支撑不足。\n"
            "- 0.3~0.5：只有部分满足，存在较多缺失或无法验证内容。\n"
            "- 0.0~0.2：基本不满足。\n\n"
            "输出格式必须是单个 JSON 对象，不要 Markdown，不要解释：\n"
            "{\"faithfulness\":0.0,\"relevance\":0.0,\"completeness\":0.0}\n\n"
            f"用户问题：\n{query}\n\n"
            f"检索上下文：\n{context}\n\n"
            f"答案：\n{answer}"
        )
        prompt_build_ms = (time.perf_counter() - prompt_build0) * 1000
        llm0 = time.perf_counter()
        raw = self.llm.invoke(
            [("human", prompt)],
            max_tokens=128,
            disable_thinking=True,
        )
        llm_ms = (time.perf_counter() - llm0) * 1000
        parse0 = time.perf_counter()
        parsed = self._parse_scores(raw)
        parse_ms = (time.perf_counter() - parse0) * 1000
        self._last_eval_timings = {
            "prompt_build_ms": round(prompt_build_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "parse_ms": round(parse_ms, 2),
        }
        return {
            "faithfulness": parsed["faithfulness"],
            "relevance": parsed["relevance"],
            "completeness": parsed["completeness"],
        }

    def _parse_scores(self, raw: str) -> dict[str, float]:
        """解析模型返回的评分 JSON，并将分数约束到 0~1。"""
        text = raw.strip()
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            text = match.group(0)
        data: Any = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("evaluation response is not a JSON object")

        required = ("faithfulness", "relevance", "completeness")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"evaluation response missing keys: {', '.join(missing)}")

        return {key: self._normalize_score(data[key]) for key in required}

    @staticmethod
    def _normalize_score(value: Any) -> float:
        score = float(value)
        return min(max(score, 0.0), 1.0)

    def _apply_quality_caps(
        self, query: str, scores: dict[str, float]
    ) -> tuple[dict[str, float], list[str]]:
        """用可解释的本地规则限制 LLM 自评分的上限。"""
        capped = dict(scores)
        deductions: list[str] = []

        def cap(metric: str, maximum: float, reason: str) -> None:
            if capped[metric] > maximum:
                capped[metric] = maximum
                if reason not in deductions:
                    deductions.append(reason)

        if self._is_vague_query(query):
            cap("relevance", 0.75, "用户问题过短或意图不清，答案只能视为泛化回答。")
            cap("completeness", 0.60, "问题未给出明确评价维度，无法判断答案完整覆盖了用户需求。")

        return capped, deductions

    @staticmethod
    def _is_vague_query(query: str) -> bool:
        normalized = re.sub(r"[\s？?。！!，,；;：:、]+", "", query)
        if len(normalized) > 6:
            return False
        intent_words = (
            "什么",
            "谁",
            "哪",
            "如何",
            "怎么",
            "为什么",
            "是否",
            "介绍",
            "总结",
            "分析",
            "对比",
            "建议",
        )
        return not any(word in query for word in intent_words)

    @staticmethod
    def _extract_meaningful_sentences(answer: str) -> list[str]:
        body = re.split(r"(?:\n\s*)?引用来源[:：]|(?:\n\s*)?参考来源[:：]", answer, maxsplit=1)[0]
        body = re.sub(r"\*\*|#{1,6}\s*", "", body)
        sentences = [
            item.strip()
            for item in re.split(r"[。！？!?]\s*|\n+", body)
            if len(item.strip()) >= 14
        ]
        meaningful = [
            item
            for item in sentences
            if not item.startswith(("-", "•"))
            and not re.fullmatch(r"\d+[.、].{0,12}", item)
        ]
        return meaningful

    @classmethod
    def _uncited_sentence_ratio(cls, answer: str) -> float:
        meaningful = cls._extract_meaningful_sentences(answer)
        if not meaningful:
            return 0.0

        uncited = [item for item in meaningful if not re.search(r"\[\d+\]", item)]
        return len(uncited) / len(meaningful)

    @classmethod
    def _calculate_citation_quality(
        cls,
        answer: str,
        citation_report: CitationReport | None,
    ) -> float | None:
        meaningful = cls._extract_meaningful_sentences(answer)
        if not meaningful:
            return None

        coverage = 1.0 - cls._uncited_sentence_ratio(answer)
        if citation_report is None:
            return coverage

        if citation_report.total_citations == 0:
            validity = 0.0
        else:
            validity = citation_report.valid_citations / citation_report.total_citations

        return min(max(min(coverage, validity), 0.0), 1.0)

    @staticmethod
    def _classify_evaluation_error(exc: Exception) -> str:
        if isinstance(exc, json.JSONDecodeError):
            return "invalid_judge_response"
        if isinstance(exc, ValueError):
            return "invalid_judge_payload"
        return "judge_request_failed"

    @staticmethod
    def _score_level(score: float) -> str:
        if score >= 0.8:
            return "优秀"
        if score >= 0.6:
            return "良好"
        return "需改进"

    @classmethod
    def _format_metric_line(cls, label: str, score: float) -> str:
        return f"- {label}：{score:.2f}/1.00 {cls._score_level(score)}"

    @classmethod
    def _build_unavailable_details(
        cls,
        *,
        error_code: str,
        error_message: str,
        citation_quality: float | None,
    ) -> str:
        lines = [
            "质量评估不可用：",
            f"- 状态：unavailable",
            f"- 错误码：{error_code}",
            f"- 原因：{error_message}",
        ]
        if citation_quality is not None:
            lines.append(cls._format_metric_line("引用质量（Citation Quality）", citation_quality))
        return "\n".join(lines)
