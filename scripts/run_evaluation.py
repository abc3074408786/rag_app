# -*- coding: utf-8 -*-
"""
RAG 评估脚本：人工测试集 + RAGAS + LLM-as-Judge 三合一评估。

用法：
    python scripts/run_evaluation.py --test-set scripts/test_set_example.json
    python scripts/run_evaluation.py --test-set scripts/test_set_example.json --api-url http://localhost:8010 --api-key dev-local-key
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import requests

# ============================================================
# 配置
# ============================================================

DEFAULT_API_URL = "http://localhost:8010"
DEFAULT_API_KEY = "dev-local-key"


# ============================================================
# 数据结构
# ============================================================

@dataclass
class TestCase:
    query: str
    expected_answer: str = ""
    expected_keywords: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    """单条评估结果。"""
    query: str
    actual_answer: str = ""
    actual_sources: list[str] = field(default_factory=list)
    strategy: str = ""
    latency_ms: int = 0

    # LLM-as-Judge（你现有的）
    faithfulness: float = 0.0
    relevance: float = 0.0
    completeness: float = 0.0
    overall: float = 0.0

    # 关键词命中
    keyword_hit_rate: float = 0.0
    keyword_hits: list[str] = field(default_factory=list)
    keyword_misses: list[str] = field(default_factory=list)

    # 来源命中
    source_hit_rate: float = 0.0
    source_hits: list[str] = field(default_factory=list)
    source_misses: list[str] = field(default_factory=list)

    # 错误
    error: str = ""


# ============================================================
# 调用 RAG API
# ============================================================

def call_rag_api(
    query: str,
    api_url: str,
    api_key: str,
    strategy: str = "adaptive",
    enable_evaluation: bool = True,
) -> dict:
    """调用 /v1/qa 接口。"""
    resp = requests.post(
        f"{api_url}/v1/qa",
        headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "strategy": strategy,
            "enable_evaluation": enable_evaluation,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


# ============================================================
# 评估逻辑
# ============================================================

def evaluate_keywords(answer: str, expected_keywords: list[str]) -> tuple[float, list[str], list[str]]:
    """关键词命中率。"""
    if not expected_keywords:
        return 1.0, [], []
    answer_lower = answer.lower()
    hits = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    misses = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    rate = len(hits) / len(expected_keywords)
    return rate, hits, misses


def evaluate_sources(actual_sources: list[str], expected_sources: list[str]) -> tuple[float, list[str], list[str]]:
    """来源命中率（文件名模糊匹配）。"""
    if not expected_sources:
        return 1.0, [], []

    hits = []
    misses = []
    for expected in expected_sources:
        exp_lower = expected.lower()
        found = any(exp_lower in src.lower() for src in actual_sources)
        if found:
            hits.append(expected)
        else:
            misses.append(expected)
    rate = len(hits) / len(expected_sources)
    return rate, hits, misses


def run_single(test_case: TestCase, api_url: str, api_key: str) -> EvalResult:
    """对单条测试用例执行评估。"""
    result = EvalResult(query=test_case.query)

    try:
        start = time.perf_counter()
        data = call_rag_api(test_case.query, api_url, api_key)
        result.latency_ms = int((time.perf_counter() - start) * 1000)

        result.actual_answer = data.get("answer", "")
        result.strategy = data.get("strategy", "")

        # 提取来源
        refs = data.get("references", [])
        result.actual_sources = [ref.get("source", "") for ref in refs]

        # LLM-as-Judge 分数（后端已计算）
        evaluation = data.get("evaluation") or {}
        result.faithfulness = evaluation.get("faithfulness", 0.0)
        result.relevance = evaluation.get("relevance", 0.0)
        result.completeness = evaluation.get("completeness", 0.0)
        result.overall = evaluation.get("overall", 0.0)

        # 关键词命中
        kw_rate, kw_hits, kw_misses = evaluate_keywords(
            result.actual_answer, test_case.expected_keywords
        )
        result.keyword_hit_rate = kw_rate
        result.keyword_hits = kw_hits
        result.keyword_misses = kw_misses

        # 来源命中
        src_rate, src_hits, src_misses = evaluate_sources(
            result.actual_sources, test_case.expected_sources
        )
        result.source_hit_rate = src_rate
        result.source_hits = src_hits
        result.source_misses = src_misses

    except Exception as exc:
        result.error = str(exc)

    return result


# ============================================================
# 汇总报告
# ============================================================

def print_report(results: list[EvalResult]) -> None:
    """打印评估汇总报告。"""
    total = len(results)
    errors = [r for r in results if r.error]
    success = [r for r in results if not r.error]

    print("\n" + "=" * 60)
    print(f"  RAG 评估报告  ({total} 条测试用例)")
    print("=" * 60)

    if not success:
        print("  所有用例都失败了！")
        for r in errors:
            print(f"  ✗ {r.query[:40]}... → {r.error}")
        return

    # 各指标平均值
    avg_faith = sum(r.faithfulness for r in success) / len(success)
    avg_relev = sum(r.relevance for r in success) / len(success)
    avg_compl = sum(r.completeness for r in success) / len(success)
    avg_overall = sum(r.overall for r in success) / len(success)
    avg_latency = sum(r.latency_ms for r in success) / len(success)

    # 有标注的用例才算命中率
    kw_cases = [r for r in success if r.keyword_hits or r.keyword_misses]
    src_cases = [r for r in success if r.source_hits or r.source_misses]
    avg_kw_hit = sum(r.keyword_hit_rate for r in kw_cases) / len(kw_cases) if kw_cases else -1
    avg_src_hit = sum(r.source_hit_rate for r in src_cases) / len(src_cases) if src_cases else -1

    print(f"\n  ● LLM-as-Judge 平均分")
    print(f"    忠实度 (Faithfulness) : {avg_faith:.3f}")
    print(f"    相关性 (Relevance)    : {avg_relev:.3f}")
    print(f"    完整性 (Completeness) : {avg_compl:.3f}")
    print(f"    综合分 (Overall)      : {avg_overall:.3f}")

    if avg_kw_hit >= 0:
        print(f"\n  ● 关键词命中率 : {avg_kw_hit:.1%}  ({len(kw_cases)} 条有标注)")
    if avg_src_hit >= 0:
        print(f"  ● 来源命中率   : {avg_src_hit:.1%}  ({len(src_cases)} 条有标注)")

    print(f"\n  ● 平均延迟     : {avg_latency:.0f} ms")
    print(f"  ● 成功/失败    : {len(success)}/{len(errors)}")

    # 逐条明细
    print(f"\n{'─' * 60}")
    print("  逐条明细")
    print(f"{'─' * 60}")
    for i, r in enumerate(results, 1):
        status = "✗" if r.error else "✓"
        q_short = r.query[:35] + ("..." if len(r.query) > 35 else "")
        if r.error:
            print(f"  {i}. {status} {q_short}")
            print(f"     错误: {r.error}")
        else:
            print(f"  {i}. {status} {q_short}")
            print(f"     策略={r.strategy}  耗时={r.latency_ms}ms")
            print(f"     忠实={r.faithfulness:.2f}  相关={r.relevance:.2f}  完整={r.completeness:.2f}  综合={r.overall:.2f}")
            if r.keyword_misses:
                print(f"     未命中关键词: {r.keyword_misses}")
            if r.source_misses:
                print(f"     未命中来源: {r.source_misses}")

    print(f"\n{'=' * 60}\n")


def save_results(results: list[EvalResult], output_path: str) -> None:
    """保存详细结果到 JSON。"""
    data = [asdict(r) for r in results]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  详细结果已保存: {output_path}")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAG 评估脚本")
    parser.add_argument("--test-set", required=True, help="测试集 JSON 文件路径")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="RAG API 地址")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API Key")
    parser.add_argument("--output", default="scripts/eval_results.json", help="结果输出路径")
    parser.add_argument("--strategy", default="adaptive", help="检索策略")
    args = parser.parse_args()

    # 加载测试集
    with open(args.test_set, "r", encoding="utf-8") as f:
        raw = json.load(f)

    test_cases = []
    for item in raw:
        if not item.get("query"):
            continue
        test_cases.append(TestCase(
            query=item["query"],
            expected_answer=item.get("expected_answer", ""),
            expected_keywords=item.get("expected_keywords", []),
            expected_sources=item.get("expected_sources", []),
        ))

    print(f"\n加载了 {len(test_cases)} 条测试用例")
    print(f"API: {args.api_url}  策略: {args.strategy}\n")

    # 逐条执行
    results = []
    for i, tc in enumerate(test_cases, 1):
        print(f"  [{i}/{len(test_cases)}] {tc.query[:50]}...", end="", flush=True)
        result = run_single(tc, args.api_url, args.api_key)
        if result.error:
            print(f" ✗ {result.error[:40]}")
        else:
            print(f" ✓ {result.overall:.2f} ({result.latency_ms}ms)")
        results.append(result)

    # 输出报告
    print_report(results)
    save_results(results, args.output)


if __name__ == "__main__":
    main()
