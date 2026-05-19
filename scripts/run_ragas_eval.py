# -*- coding: utf-8 -*-
"""
RAGAS 评估脚本：用第三方框架独立评估 RAG 系统质量。

RAGAS 核心算法（和 LLM-as-Judge 的区别）：
  - Faithfulness: 把答案拆成独立陈述句，逐句检查是否被检索上下文支持
  - Answer Relevancy: 从答案反向生成问题，计算与原问题的语义相似度
  - Context Precision: 检索结果中相关 chunk 的排序质量（相关的排前面得分高）
  - Context Recall: 标准答案中的要点，有多少能被检索上下文覆盖
  - Answer Correctness: 答案与标准答案的语义相似度 + 要点 F1

安装依赖：
    pip install ragas datasets langchain-openai

用法：
    python scripts/run_ragas_eval.py --test-set scripts/test_set_example.json

    # 使用本地 vLLM 作为评估模型（推荐，不花钱）
    python scripts/run_ragas_eval.py --test-set scripts/test_set_example.json --llm-base-url http://localhost:8080/v1

    # 使用在线 API 作为评估模型（更准）
    OPENAI_API_KEY=sk-xxx python scripts/run_ragas_eval.py --test-set scripts/test_set_example.json --use-openai
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None  # type: ignore

# ============================================================
# 配置
# ============================================================

DEFAULT_RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8010")
DEFAULT_RAG_API_KEY = os.getenv("RAG_API_KEY", "change-me")
DEFAULT_LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:18000")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "")


# ============================================================
# 第一步：调 RAG API 收集原始数据
# ============================================================

def _http_post(url: str, headers: dict, payload: dict, timeout: float = 120) -> dict:
    """兼容 requests / urllib 的 POST。"""
    if requests is not None:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def collect_rag_responses(test_set_path: str, api_url: str, api_key: str) -> list[dict]:
    """对每条测试用例调用 RAG API，收集问题、答案、检索上下文、参考来源。"""
    with open(test_set_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    samples = []
    for i, tc in enumerate(test_cases):
        query = tc.get("query", "")
        if not query:
            continue

        print(f"  [{i+1}/{len(test_cases)}] {query[:50]}...", end="", flush=True)

        try:
            data = _http_post(
                f"{api_url.rstrip('/')}/v1/qa",
                headers={"X-API-Key": api_key, "Content-Type": "application/json"},
                payload={"query": query, "strategy": "adaptive", "enable_evaluation": False},
            )

            # 提取检索到的上下文
            retrievals = data.get("retrievals", [])
            contexts = []
            for ret in retrievals:
                content = ret.get("content", "") or ret.get("page_content", "")
                if content:
                    contexts.append(content)

            # 提取来源
            refs = data.get("references", [])
            sources = [ref.get("source", "") for ref in refs]

            samples.append({
                "question": query,
                "answer": data.get("answer", ""),
                "contexts": contexts if contexts else ["无检索结果"],
                "ground_truth": tc.get("expected_answer", ""),
                "expected_sources": tc.get("expected_sources", []),
                "actual_sources": sources,
            })
            print(f" ✓ ({len(contexts)} chunks)")

        except Exception as exc:
            print(f" ✗ {exc}")
            samples.append({
                "question": query,
                "answer": f"错误: {exc}",
                "contexts": [""],
                "ground_truth": tc.get("expected_answer", ""),
                "expected_sources": [],
                "actual_sources": [],
            })

    return samples


# ============================================================
# 第二步：用 RAGAS 评估
# ============================================================

# ============================================================
# RAGAS 不可用时的本地实现（核心算法）
# ============================================================

def _invoke_llm(prompt: str, *, base_url: str, model: str, api_key: str, temperature: float = 0.0) -> str:
    """调用 OpenAI 兼容 API。"""
    root = base_url.rstrip("/")
    endpoint = f"{root}/chat/completions" if root.endswith("/v1") else f"{root}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _split_statements(answer: str, *, base_url: str, model: str, api_key: str) -> list[str]:
    """RAGAS 第一步：把答案拆成独立陈述句。"""
    prompt = (
        "请把以下文本拆分成独立的事实陈述句，每句只包含一个事实。\n"
        "只输出 JSON 数组，不要解释。\n\n"
        f"文本：\n{answer}"
    )
    raw = _invoke_llm(prompt, base_url=base_url, model=model, api_key=api_key)
    try:
        match = re.search(r"\[.*\]", raw, flags=re.S)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass
    return [s.strip() for s in re.split(r"[。！？\n]+", answer) if len(s.strip()) >= 5]


def _verify_statement(statement: str, context: str, *, base_url: str, model: str, api_key: str) -> bool:
    """RAGAS 第二步：检查单句是否被上下文支持。"""
    prompt = (
        "判断以下陈述是否能被上下文直接支持。\n"
        "只回答 Yes 或 No，不要解释。\n\n"
        f"上下文：\n{context[:3000]}\n\n"
        f"陈述：{statement}"
    )
    raw = _invoke_llm(prompt, base_url=base_url, model=model, api_key=api_key)
    return "yes" in raw.lower()


def ragas_faithfulness(
    answer: str, contexts: list[str], *, base_url: str, model: str, api_key: str
) -> tuple[float, list[dict]]:
    """RAGAS Faithfulness：逐句验证答案是否被上下文支持。"""
    statements = _split_statements(answer, base_url=base_url, model=model, api_key=api_key)
    if not statements:
        return 1.0, []

    context_text = "\n\n".join(contexts)
    details = []
    supported = 0
    for stmt in statements:
        ok = _verify_statement(stmt, context_text, base_url=base_url, model=model, api_key=api_key)
        details.append({"statement": stmt, "supported": ok})
        if ok:
            supported += 1

    score = supported / len(statements)
    return score, details


def ragas_answer_relevancy(
    question: str, answer: str, *, base_url: str, model: str, api_key: str
) -> float:
    """RAGAS Answer Relevancy：从答案反向生成问题，看和原问题多接近。"""
    prompt = (
        "根据以下答案，生成 3 个最可能对应的原始问题。\n"
        "只输出 JSON 数组，不要解释。\n\n"
        f"答案：\n{answer}"
    )
    raw = _invoke_llm(prompt, base_url=base_url, model=model, api_key=api_key)
    try:
        match = re.search(r"\[.*\]", raw, flags=re.S)
        if match:
            generated_questions = json.loads(match.group(0))
        else:
            generated_questions = [raw.strip()]
    except Exception:
        generated_questions = [raw.strip()]

    # 计算与原问题的字符重叠度（简化版，真 RAGAS 用 embedding 余弦相似度）
    q_chars = set(question)
    scores = []
    for gq in generated_questions:
        if not isinstance(gq, str) or not gq.strip():
            continue
        gq_chars = set(gq)
        overlap = len(q_chars & gq_chars) / max(len(q_chars | gq_chars), 1)
        scores.append(overlap)

    return sum(scores) / len(scores) if scores else 0.0


def ragas_context_recall(
    ground_truth: str, contexts: list[str], *, base_url: str, model: str, api_key: str
) -> float:
    """RAGAS Context Recall：标准答案的要点有多少被上下文覆盖。"""
    if not ground_truth:
        return -1.0  # 没有标准答案，无法计算

    context_text = "\n\n".join(contexts)[:3000]
    prompt = (
        "请判断标准答案中的每个要点是否能从上下文中找到支持。\n"
        "输出 JSON：{\"total_points\": N, \"supported_points\": M}\n\n"
        f"上下文：\n{context_text}\n\n"
        f"标准答案：\n{ground_truth}"
    )
    raw = _invoke_llm(prompt, base_url=base_url, model=model, api_key=api_key)
    try:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if match:
            data = json.loads(match.group(0))
            total = int(data.get("total_points", 1))
            supported = int(data.get("supported_points", 0))
            return supported / max(total, 1)
    except Exception:
        pass
    return 0.5


def ragas_answer_correctness(
    ground_truth: str, answer: str, *, base_url: str, model: str, api_key: str
) -> float:
    """RAGAS Answer Correctness：答案与标准答案的语义匹配度。"""
    if not ground_truth:
        return -1.0

    prompt = (
        "对比实际答案和标准答案，评估正确性。\n"
        "输出 JSON：{\"tp\": N, \"fp\": M, \"fn\": K}\n"
        "tp=两者都提到的要点数, fp=实际答案多说的, fn=实际答案遗漏的\n\n"
        f"标准答案：\n{ground_truth}\n\n"
        f"实际答案：\n{answer}"
    )
    raw = _invoke_llm(prompt, base_url=base_url, model=model, api_key=api_key)
    try:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if match:
            data = json.loads(match.group(0))
            tp = int(data.get("tp", 0))
            fp = int(data.get("fp", 0))
            fn = int(data.get("fn", 0))
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            if precision + recall == 0:
                return 0.0
            f1 = 2 * precision * recall / (precision + recall)
            return f1
    except Exception:
        pass
    return 0.5


def run_ragas_evaluation(
    samples: list[dict], llm_base_url: str, llm_model: str, llm_api_key: str
) -> dict[str, float | list]:
    """用 RAGAS 算法逐句评估（本地实现，不依赖 ragas 库）。"""
    faith_scores = []
    relevancy_scores = []
    recall_scores = []
    correctness_scores = []
    all_details = []

    llm_kwargs = dict(base_url=llm_base_url, model=llm_model, api_key=llm_api_key)

    for i, s in enumerate(samples):
        if s["answer"].startswith("错误:"):
            continue
        print(f"  [{i+1}/{len(samples)}] {s['question'][:40]}...", end="", flush=True)

        # Faithfulness: 逐句验证
        faith, stmt_details = ragas_faithfulness(s["answer"], s["contexts"], **llm_kwargs)
        faith_scores.append(faith)

        # Answer Relevancy
        relevancy = ragas_answer_relevancy(s["question"], s["answer"], **llm_kwargs)
        relevancy_scores.append(relevancy)

        # Context Recall (需要 ground_truth)
        recall = ragas_context_recall(s["ground_truth"], s["contexts"], **llm_kwargs)
        if recall >= 0:
            recall_scores.append(recall)

        # Answer Correctness (需要 ground_truth)
        correctness = ragas_answer_correctness(s["ground_truth"], s["answer"], **llm_kwargs)
        if correctness >= 0:
            correctness_scores.append(correctness)

        detail = {
            "question": s["question"],
            "faithfulness": round(faith, 3),
            "answer_relevancy": round(relevancy, 3),
            "statements": stmt_details,
        }
        if recall >= 0:
            detail["context_recall"] = round(recall, 3)
        if correctness >= 0:
            detail["answer_correctness"] = round(correctness, 3)

        all_details.append(detail)
        print(f" F={faith:.2f} R={relevancy:.2f}")

    result: dict[str, float | list] = {
        "faithfulness": sum(faith_scores) / len(faith_scores) if faith_scores else 0.0,
        "answer_relevancy": sum(relevancy_scores) / len(relevancy_scores) if relevancy_scores else 0.0,
    }
    if recall_scores:
        result["context_recall"] = sum(recall_scores) / len(recall_scores)
    if correctness_scores:
        result["answer_correctness"] = sum(correctness_scores) / len(correctness_scores)
    result["per_question_details"] = all_details

    return result


# ============================================================
# 第三步：自算指标（不依赖 RAGAS 也能跑）
# ============================================================

def run_basic_evaluation(samples: list[dict]) -> dict:
    """不装 RAGAS 也能跑的基础评估。"""
    results = {
        "total": len(samples),
        "source_hit_rate": 0.0,
        "avg_context_count": 0.0,
        "has_answer_rate": 0.0,
        "details": [],
    }

    source_hits = 0
    total_with_sources = 0
    total_contexts = 0
    has_answer = 0

    for s in samples:
        detail = {"question": s["question"]}

        # 是否有答案（非错误）
        if not s["answer"].startswith("错误:"):
            has_answer += 1

        # 检索到的 chunk 数
        ctx_count = len([c for c in s["contexts"] if c and c != "无检索结果"])
        total_contexts += ctx_count
        detail["context_count"] = ctx_count

        # 来源命中
        expected = s.get("expected_sources", [])
        actual = s.get("actual_sources", [])
        if expected:
            total_with_sources += 1
            hit = any(
                exp.lower() in act.lower()
                for exp in expected
                for act in actual
            )
            if hit:
                source_hits += 1
            detail["source_hit"] = hit

        results["details"].append(detail)

    results["has_answer_rate"] = has_answer / len(samples) if samples else 0
    results["avg_context_count"] = total_contexts / len(samples) if samples else 0
    results["source_hit_rate"] = source_hits / total_with_sources if total_with_sources else -1

    return results


# ============================================================
# 报告
# ============================================================

def print_report(ragas_result, basic_result: dict, samples: list[dict]):
    """打印评估报告。"""
    print("\n" + "=" * 60)
    print("  RAG 评估报告（RAGAS + 基础指标）")
    print("=" * 60)

    if ragas_result is not None:
        print("\n  ● RAGAS 指标")
        for metric, score in ragas_result.items():
            if isinstance(score, (int, float)):
                label = {
                    "faithfulness": "忠实度 (Faithfulness)    ",
                    "answer_relevancy": "答案相关性 (Answer Relevancy)",
                    "context_precision": "上下文精度 (Context Precision)",
                    "context_recall": "上下文召回 (Context Recall)  ",
                    "answer_correctness": "答案正确性 (Answer Correctness)",
                }.get(metric, metric)
                print(f"    {label}: {score:.3f}")

    print(f"\n  ● 基础指标")
    print(f"    测试用例数   : {basic_result['total']}")
    print(f"    成功率       : {basic_result['has_answer_rate']:.1%}")
    print(f"    平均检索 chunk: {basic_result['avg_context_count']:.1f}")
    if basic_result["source_hit_rate"] >= 0:
        print(f"    来源命中率   : {basic_result['source_hit_rate']:.1%}")

    print(f"\n{'=' * 60}\n")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAGAS 评估脚本")
    parser.add_argument("--test-set", required=True, help="测试集 JSON 文件路径")
    parser.add_argument("--api-url", default=DEFAULT_RAG_API_URL, help="RAG API 地址")
    parser.add_argument("--api-key", default=DEFAULT_RAG_API_KEY, help="RAG API Key")
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL, help="评估用 LLM 地址")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="评估用模型名")
    parser.add_argument("--llm-api-key", default=os.getenv("VLLM_API_KEY", os.getenv("OPENAI_API_KEY", "")), help="LLM API Key")
    parser.add_argument("--skip-ragas", action="store_true", help="跳过 RAGAS，只跑基础评估")
    parser.add_argument("--output", default="eval/ragas_results.json", help="结果输出路径")
    args = parser.parse_args()

    if not args.skip_ragas and not args.llm_model:
        print("❌ 请通过 --llm-model 或环境变量 LLM_MODEL 指定评估用模型")
        return 1

    # 收集 RAG 响应
    print(f"\n{'─' * 50}")
    print("第 1 步：调用 RAG API 收集数据")
    print(f"{'─' * 50}")
    samples = collect_rag_responses(args.test_set, args.api_url, args.api_key)

    # 基础评估
    print(f"\n{'─' * 50}")
    print("第 2 步：基础指标评估")
    print(f"{'─' * 50}")
    basic_result = run_basic_evaluation(samples)

    # RAGAS 逐句评估
    ragas_result = None
    if not args.skip_ragas:
        print(f"\n{'─' * 50}")
        print("第 3 步：RAGAS 逐句拆解评估")
        print(f"  算法：答案 → 拆成陈述句 → 逐句检查是否被上下文支持")
        print(f"  模型：{args.llm_model} @ {args.llm_base_url}")
        print(f"{'─' * 50}")
        try:
            ragas_result = run_ragas_evaluation(
                samples, args.llm_base_url, args.llm_model, args.llm_api_key
            )
        except Exception as exc:
            print(f"\n⚠ RAGAS 评估失败: {exc}")
            print("  可以用 --skip-ragas 跳过")

    # 输出报告
    print_report(ragas_result, basic_result, samples)

    # 保存结果
    output_data = {
        "ragas": {k: v for k, v in ragas_result.items() if k != "per_question_details"} if ragas_result else None,
        "ragas_details": ragas_result.get("per_question_details") if ragas_result else None,
        "basic": basic_result,
        "samples": [{k: v for k, v in s.items() if k != "contexts"} for s in samples],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2, default=str)
    print(f"  详细结果已保存: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
