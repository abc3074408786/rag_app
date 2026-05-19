#!/usr/bin/env python3
"""Run a small synthetic RAG evaluation against the local API."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


API_BASE = "http://127.0.0.1:8010"
API_KEY = "change-me"
KB_ID = "eval_synthetic"
DATA_DIR = Path("/home/doctor/rag_app/kb_data/eval_synthetic")
QUESTION_PATH = DATA_DIR / "eval_questions.jsonl"
REPORT_DIR = DATA_DIR / "reports"


def post_json(path: str, payload: dict, *, timeout: int = 180) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": API_KEY,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def load_questions() -> list[dict]:
    questions: list[dict] = []
    with QUESTION_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def evaluate_one(case: dict) -> dict:
    started = time.perf_counter()
    response = post_json(
        "/v1/qa",
        {
            "query": case["question"],
            "strategy": "hybrid",
            "top_k": 3,
            "knowledge_base_ids": [KB_ID],
            "enable_evaluation": False,
        },
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    retrievals = response.get("retrievals") or []
    top_source = retrievals[0]["source"] if retrievals else ""
    top_source_hit = case["expected_source"] in top_source

    answer = response.get("answer") or ""
    missing_terms = [
        term for term in case["expected_answer_terms"]
        if term.lower() not in answer.lower()
    ]
    answer_hit = not missing_terms

    return {
        "id": case["id"],
        "question": case["question"],
        "expected_source": case["expected_source"],
        "expected_answer_terms": case["expected_answer_terms"],
        "top_source": top_source,
        "top_source_hit": top_source_hit,
        "answer_hit": answer_hit,
        "missing_terms": missing_terms,
        "latency_ms": elapsed_ms,
        "answer": answer,
        "retrievals": retrievals,
        "trace_id": response.get("trace_id", ""),
    }


def write_reports(results: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    total = len(results)
    retrieval_hits = sum(1 for item in results if item["top_source_hit"])
    answer_hits = sum(1 for item in results if item["answer_hit"])
    both_hits = sum(1 for item in results if item["top_source_hit"] and item["answer_hit"])
    avg_latency = int(sum(item["latency_ms"] for item in results) / total) if total else 0

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "knowledge_base_id": KB_ID,
        "total": total,
        "retrieval_top1_accuracy": retrieval_hits / total if total else 0,
        "answer_keyword_accuracy": answer_hits / total if total else 0,
        "strict_accuracy": both_hits / total if total else 0,
        "avg_latency_ms": avg_latency,
        "results": results,
    }

    json_path = REPORT_DIR / "synthetic_eval_report.json"
    md_path = REPORT_DIR / "synthetic_eval_report.md"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows = [
        "# 合成 RAG 评测报告",
        "",
        f"- 知识库：`{KB_ID}`",
        f"- 问题数：`{total}`",
        f"- Top-1 来源命中率：`{retrieval_hits}/{total}`",
        f"- 答案关键词命中率：`{answer_hits}/{total}`",
        f"- 严格命中率：`{both_hits}/{total}`",
        f"- 平均延迟：`{avg_latency} ms`",
        "",
        "| ID | Top-1 来源 | 答案关键词 | 缺失关键词 | 延迟 |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for item in results:
        missing = ", ".join(item["missing_terms"]) if item["missing_terms"] else "-"
        rows.append(
            "| {id} | {source} | {answer} | {missing} | {latency} ms |".format(
                id=item["id"],
                source="OK" if item["top_source_hit"] else "FAIL",
                answer="OK" if item["answer_hit"] else "FAIL",
                missing=missing.replace("|", "\\|"),
                latency=item["latency_ms"],
            )
        )
    rows.append("")
    rows.append("## 逐题答案")
    rows.append("")
    for item in results:
        rows.extend(
            [
                f"### {item['id']}",
                "",
                f"问题：{item['question']}",
                "",
                f"期望来源：`{item['expected_source']}`",
                "",
                f"Top-1 来源：`{item['top_source']}`",
                "",
                "答案：",
                "",
                item["answer"].strip(),
                "",
            ]
        )
    md_path.write_text("\n".join(rows), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nREPORT_JSON={json_path}")
    print(f"REPORT_MD={md_path}")


def main() -> None:
    questions = load_questions()
    results = [evaluate_one(case) for case in questions]
    write_reports(results)


if __name__ == "__main__":
    main()
