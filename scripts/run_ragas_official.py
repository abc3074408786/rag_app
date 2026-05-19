#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""官方 RAGAS 评估脚本（接本地 vLLM + 本地 embedding，完全离线）。

依赖（首次运行需要外网装包）：
    pip install ragas datasets langchain-openai

测试集格式（与 run_ragas_eval.py 兼容）：
    [
      {
        "query": "...",
        "expected_answer": "标准答案（用于 context_recall / answer_correctness）",
        "expected_sources": ["file.pdf"]   // 可选
      },
      ...
    ]

用法：
    python scripts/run_ragas_official.py --test-set eval/generated_test_set.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8010")
DEFAULT_RAG_API_KEY = os.getenv("RAG_API_KEY", "change-me")
DEFAULT_LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18000/v1")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.6-35B-A3B-NVFP4")
DEFAULT_EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://127.0.0.1:18001/v1")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-4B")


# ============================================================
# 1. 调本地 RAG API 收集样本
# ============================================================
def _http_post(url: str, headers: dict, payload: dict, timeout: float = 180) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def collect_samples(test_set_path: str, api_url: str, api_key: str) -> list[dict]:
    with open(test_set_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    samples = []
    for i, tc in enumerate(test_cases, 1):
        query = tc.get("query") or tc.get("question") or ""
        if not query:
            continue

        print(f"  [{i}/{len(test_cases)}] {query[:50]}...", end="", flush=True)
        try:
            data = _http_post(
                f"{api_url.rstrip('/')}/v1/qa",
                headers={"X-API-Key": api_key, "Content-Type": "application/json"},
                payload={"query": query, "enable_evaluation": False},
            )
            retrievals = data.get("retrievals", [])
            contexts = [r.get("content") or r.get("snippet") or "" for r in retrievals]
            contexts = [c for c in contexts if c] or ["无检索结果"]

            samples.append({
                "user_input": query,
                "response": data.get("answer", ""),
                "retrieved_contexts": contexts,
                "reference": (
                    tc.get("expected_answer")
                    or tc.get("reference_answer")
                    or tc.get("ground_truth")
                    or ""
                ),
            })
            print(f" ✓ ({len(contexts)} chunks)")
        except Exception as exc:
            print(f" ✗ {exc}")

    return samples


# ============================================================
# 2. 跑官方 RAGAS
# ============================================================
def run_official_ragas(
    samples: list[dict],
    llm_base_url: str,
    llm_model: str,
    llm_api_key: str,
    embed_base_url: str,
    embed_model: str,
) -> dict:
    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import evaluate, EvaluationDataset
        from ragas.run_config import RunConfig
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.metrics import (
            Faithfulness,
            ResponseRelevancy,
            ContextRecall,
            ContextPrecision,
            AnswerCorrectness,
        )
    except ImportError as exc:
        print(f"\n❌ 官方 RAGAS 未安装: {exc}")
        print("   请先执行: pip install ragas datasets langchain-openai")
        sys.exit(1)

    print(f"\n  评估 LLM:       {llm_model} @ {llm_base_url}")
    print(f"  评估 Embedding: {embed_model} @ {embed_base_url}")

    # 关闭 Qwen3 的 thinking 模式（vLLM 通过 chat_template_kwargs 传递）
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key or "dummy",
            temperature=0.0,
            timeout=300,
            max_retries=3,
            model_kwargs={"extra_body": extra_body},
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=embed_model,
            base_url=embed_base_url,
            api_key=llm_api_key or "dummy",
            timeout=120,
        )
    )

    # ragas 新版用 EvaluationDataset；老版用 Dataset.from_list
    try:
        dataset = EvaluationDataset.from_list(samples)
    except Exception:
        dataset = Dataset.from_list(samples)

    has_reference = any(s.get("reference") for s in samples)
    metrics = [Faithfulness(), ResponseRelevancy()]
    if has_reference:
        metrics += [ContextRecall(), ContextPrecision(), AnswerCorrectness()]
    else:
        print("\n  ⚠ 测试集中没有 expected_answer，跳过需要标准答案的指标")

    print(f"\n  指标: {[m.name for m in metrics]}")
    print("  开始评估（可能耗时较长，每条样本会多次调用 LLM）...\n")

    # 限制并发避免 vLLM 排队超时；增大超时保护
    run_config = RunConfig(
        timeout=600,
        max_retries=3,
        max_wait=60,
        max_workers=4,   # 默认 16 太多，vLLM 排队会全超时
    )

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=True,
    )

    return result


# ============================================================
# 3. main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="官方 RAGAS 评估（本地 vLLM）")
    parser.add_argument("--test-set", required=True, help="测试集 JSON 路径")
    parser.add_argument("--api-url", default=DEFAULT_RAG_API_URL, help="RAG API 地址")
    parser.add_argument("--api-key", default=DEFAULT_RAG_API_KEY, help="RAG API Key")
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL, help="评估 LLM 地址（需以 /v1 结尾）")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="评估 LLM 模型名")
    parser.add_argument("--llm-api-key", default=os.getenv("VLLM_API_KEY", "dummy"), help="评估 LLM API Key")
    parser.add_argument("--embed-base-url", default=DEFAULT_EMBED_BASE_URL, help="评估 Embedding 地址（需以 /v1 结尾）")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="评估 Embedding 模型名")
    parser.add_argument("--output", default=None, help="结果输出 JSON 路径")
    args = parser.parse_args()

    print("=" * 60)
    print("官方 RAGAS 评估（接本地 vLLM）")
    print("=" * 60)

    # Step 1
    print("\n[1/2] 调用 RAG API 收集样本")
    samples = collect_samples(args.test_set, args.api_url, args.api_key)
    if not samples:
        print("❌ 没有收集到任何样本")
        return 1

    # Step 2
    print(f"\n[2/2] 跑官方 RAGAS（共 {len(samples)} 条样本）")
    result = run_official_ragas(
        samples,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key=args.llm_api_key,
        embed_base_url=args.embed_base_url,
        embed_model=args.embed_model,
    )

    # 报告
    print("\n" + "=" * 60)
    print("官方 RAGAS 报告")
    print("=" * 60)

    try:
        scores = result.to_pandas().mean(numeric_only=True).to_dict()
    except Exception:
        scores = {k: v for k, v in dict(result).items() if isinstance(v, (int, float))}

    label_map = {
        "faithfulness": "忠实度 Faithfulness        ",
        "answer_relevancy": "答案相关性 Answer Relevancy   ",
        "response_relevancy": "答案相关性 Answer Relevancy   ",
        "context_recall": "上下文召回 Context Recall     ",
        "context_precision": "上下文精度 Context Precision  ",
        "answer_correctness": "答案正确性 Answer Correctness ",
    }
    for k, v in scores.items():
        if isinstance(v, (int, float)):
            label = label_map.get(k, k)
            print(f"  {label}: {v:.3f}")

    # 输出文件
    out_path = args.output or f"ragas_official_{int(time.time())}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"metrics": {k: float(v) for k, v in scores.items() if isinstance(v, (int, float))},
             "samples": len(samples)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n详细结果: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
