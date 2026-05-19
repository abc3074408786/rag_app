#!/usr/bin/env python3
"""RAG 知识库准确度批量评测工具。

用法：
  1. 准备测试集 JSON 文件（见下方格式）
  2. 运行:  python scripts/benchmark_rag.py --test-set tests.json
  3. 查看终端报告 + 自动生成的 CSV 详细结果

测试集格式（tests.json）：
[
    {
        "query": "什么是杂种优势？",
        "expected_keywords": ["杂种优势", "杂交", "F1"],   // 可选：答案应包含的关键词
        "expected_sources": ["breeding_guide.pdf"],          // 可选：应命中的源文件
        "reference_answer": "杂种优势是指..."               // 可选：参考答案（用于 LLM 评分）
    },
    ...
]

指标说明：
  retrieval_report（检索阶段）：
  - recall@k:         expected_sources 命中率
  - mrr:              正确文档排在第几位（Mean Reciprocal Rank）
  - coverage:         至少检索到一个相关文档的问题占比

  rerank_report（重排阶段）：
  - recall@k:         重排后 expected_sources 命中率
  - mrr:              重排后正确文档排位
  - coverage:         重排后覆盖率

  generation_report（生成阶段）：
  - answer_accuracy:  关键词召回率
  - avg_score:        总分均值
  - citation_accuracy:答案中引用的来源是否在检索结果中
  - token_f1:         与参考答案的词级 F1（完整模式）
  - rouge_l:          与参考答案的 ROUGE-L（完整模式）
  - bm25_coverage:    答案对检索上下文的覆盖度（完整模式）
  - embed_similarity: 与参考答案的向量相似度（完整模式，需要 Embedding API）
  - faithfulness:     忠实度（LLM 评估）
  - relevance:        相关性（LLM 评估）
  - completeness:     完整性（LLM 评估）
  - latency_ms:       端到端延迟（毫秒）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from eval_algorithms import token_f1, rouge_l, bm25_coverage, embedding_similarity
    _HAS_EVAL_ALGO = True
except ImportError:
    _HAS_EVAL_ALGO = False


DEFAULT_BASE_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8010")
DEFAULT_API_KEY = os.getenv("RAG_API_KEY", "change-me")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAG 知识库准确度批量评测")
    p.add_argument("--test-set", required=True, help="测试集 JSON 文件路径")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="RAG API 地址")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="API Key")
    p.add_argument("--kb-ids", default=None, help="知识库 ID（逗号分隔），不填则用默认库")
    p.add_argument("--with-eval", action="store_true", default=True, help="启用 LLM 质量评估（默认开启）")
    p.add_argument("--no-eval", action="store_true", help="关闭 LLM 质量评估（更快）")
    p.add_argument("--output", default=None, help="CSV 输出路径（默认自动生成）")
    p.add_argument("--summary-output", default=None, help="汇总 JSON 输出路径（默认与 CSV 同名 .summary.json）")
    p.add_argument("--timeout", type=float, default=120.0, help="单次请求超时（秒）")
    p.add_argument("--embed-url", default=os.getenv("EMBED_API_URL", ""),
                   help="Embedding API 地址（启用 embedding 相似度）")
    p.add_argument("--embed-model", default=os.getenv("EMBED_MODEL", "default"), help="Embedding 模型名")
    p.add_argument("--embed-api-key", default=os.getenv("EMBED_API_KEY", ""), help="Embedding API Key")
    p.add_argument("--lightweight", action="store_true", help="只计算主指标，跳过辅助文本相似度指标")
    return p.parse_args()


def parse_kb_ids(raw: str | None) -> list[str] | None:
    """Parse CLI KB IDs and tolerate path-like values such as ``data/``."""
    if not raw:
        return None

    kb_ids: list[str] = []
    normalized: list[tuple[str, str]] = []
    for item in raw.split(","):
        original = item.strip()
        kb_id = original.strip("/")
        if not kb_id:
            continue
        kb_ids.append(kb_id)
        if kb_id != original:
            normalized.append((original, kb_id))

    if normalized:
        changes = ", ".join(f"{old!r}->{new!r}" for old, new in normalized)
        print(f"⚠ 已规范化知识库 ID: {changes}")

    return kb_ids or None


def ask_rag(
    base_url: str,
    api_key: str,
    query: str,
    *,
    enable_evaluation: bool = True,
    kb_ids: list[str] | None = None,
    timeout: float = 120.0,
) -> tuple[dict[str, Any], float]:
    """调用 RAG 问答 API，返回 (响应体, 耗时秒)。"""
    payload: dict[str, Any] = {
        "query": query,
        "enable_evaluation": enable_evaluation,
    }
    if kb_ids:
        payload["knowledge_base_ids"] = kb_ids

    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/v1/qa",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "X-API-Key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    elapsed = time.perf_counter() - start

    return json.loads(body), elapsed


def _source_matches(actual: str, expected: str) -> bool:
    """判断实际来源是否匹配期望来源（文件名模糊匹配）。"""
    return expected.lower() in actual.lower() or expected.lower() in Path(actual).name.lower()


def check_retrieval_hit(response: dict, expected_sources: list[str]) -> bool:
    """检查检索结果是否命中了预期的源文件（至少命中一个）。"""
    if not expected_sources:
        return True
    retrievals = response.get("retrievals", [])
    for exp in expected_sources:
        for r in retrievals:
            if _source_matches(r.get("source", ""), exp):
                return True
    return False


def calc_mrr(retrievals: list[dict], expected_sources: list[str]) -> float:
    """计算 MRR（Mean Reciprocal Rank）：正确文档排第几位。

    MRR = 1 / rank_of_first_hit
    例：排第1位=1.0，排第2位=0.5，排第3位=0.33，没命中=0.0
    """
    if not expected_sources:
        return 1.0
    for rank, r in enumerate(retrievals, 1):
        src = r.get("source", "")
        for exp in expected_sources:
            if _source_matches(src, exp):
                return 1.0 / rank
    return 0.0


def calc_recall_at_k(retrievals: list[dict], expected_sources: list[str]) -> float:
    """计算 Recall@K：期望的来源有多少被检索到。

    例：期望 [A.pdf, B.pdf]，检索到了 A.pdf → recall = 0.5
    """
    if not expected_sources:
        return 1.0
    hit_sources = {r.get("source", "") for r in retrievals}
    hits = sum(1 for exp in expected_sources if any(_source_matches(s, exp) for s in hit_sources))
    return hits / len(expected_sources)


def split_by_stage(retrievals: list[dict]) -> tuple[list[dict], list[dict]]:
    """按 stage 分离：rerank 阶段的结果 vs 原始检索结果。

    如果有 rerank 阶段的结果，单独统计；否则 rerank = retrieval。
    """
    reranked = [r for r in retrievals if r.get("stage", "") == "rerank"]
    raw = [r for r in retrievals if r.get("stage", "") != "rerank"]
    if not reranked:
        return retrievals, retrievals
    return raw if raw else retrievals, reranked


def split_retrieval_stages(response: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Prefer explicit staged retrievals returned by the API, then fall back to stage inference."""
    pre_rerank = response.get("pre_rerank_retrievals")
    retrievals = response.get("retrievals", [])
    if isinstance(pre_rerank, list):
        return pre_rerank, retrievals
    return split_by_stage(retrievals)


def _normalize_source_candidates(source: str) -> set[str]:
    """Return source variants that can be matched against citations."""
    if not source:
        return set()
    candidates = {source.strip()}
    name = Path(source).name
    if name:
        candidates.add(name)
    stem = Path(source).stem
    if stem:
        candidates.add(stem)
    return {c for c in candidates if c}


def _extract_citations(answer: str) -> list[str]:
    """Extract human-readable citation targets from an answer.

    Supported formats include:
    - [来源: xxx.pdf]
    - [来源: source=xxx.pdf page=1]
    - source=xxx.pdf page=1
    - [1] xxx.pdf (page=1)
    - 参考文献:
      [1] xxx.pdf
      [2] yyy.md
    """
    import re as _re

    cited: list[str] = []
    seen: set[str] = set()

    def add(item: str) -> None:
        normalized = item.strip().strip("[]（）(){}，,;；。.")
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        cited.append(normalized)

    def add_split_sources(value: str) -> None:
        parts = [p.strip() for p in _re.split(r'[;；,，、]', value) if p.strip()]
        if len(parts) <= 1:
            add(value)
            return
        for part in parts:
            add(part)

    patterns = [
        r'\[(?:来源|出处|参考|source)[：:]\s*([^\]]+)\]',
        r'(?:来源|出处|参考|引用)[：:]\s*([^\n,，;；]+)',
        r'source=([^\]\n]+?)(?:\s+page=([^\]\n]+))?(?=\]|$)',
        r'\[(\d+)\]\s*([^\n\[]+)',
    ]
    for pat in patterns:
        for m in _re.finditer(pat, answer, _re.IGNORECASE):
            if pat.startswith(r'\[(\d+)'):
                number = m.group(1).strip()
                rest = m.group(2).strip()
                add(number)
                if rest:
                    rest = _re.split(r'\s*\(page\s*=\s*\d+\)', rest, maxsplit=1, flags=_re.IGNORECASE)[0].strip()
                    add(rest)
            elif pat.startswith('source='):
                source = m.group(1).strip()
                page = (m.group(2) or '').strip()
                add(f'source={source} page={page}' if page else f'source={source}')
                add(source)
            else:
                add_split_sources(m.group(1))

    for line in answer.splitlines():
        line = line.strip()
        m = _re.match(r'^\[(\d+)\]\s*(.+)$', line)
        if not m:
            continue
        add(m.group(1))
        src = _re.split(r'\s*\(page\s*=\s*\d+\)', m.group(2).strip(), maxsplit=1, flags=_re.IGNORECASE)[0].strip()
        if src:
            add_split_sources(src)

    return cited


def calc_citation_accuracy(answer: str, retrievals: list[dict]) -> float:
    """计算引用准确率：答案中提到的来源有多少在检索结果中。"""
    cited = _extract_citations(answer)

    retrieval_sources = {Path(r.get("source", "")).name for r in retrievals}
    for src_name in retrieval_sources:
        if src_name and src_name in answer:
            cited.append(src_name)

    cited = list(dict.fromkeys(cited))

    if not cited:
        return 1.0

    all_sources = set()
    normalized_retrieval_sources: set[str] = set()
    for r in retrievals:
        s = r.get("source", "")
        all_sources.add(s)
        all_sources.update(_normalize_source_candidates(s))
        normalized_retrieval_sources.update(_normalize_source_candidates(s))

    valid_targets = [c for c in cited if not c.isdigit()]
    if not valid_targets:
        return 0.0

    hits = 0
    for c in valid_targets:
        normalized_c = c.replace('source=', '').split(' page=')[0].strip()
        if any(_source_matches(s, c) for s in all_sources) or any(_source_matches(s, normalized_c) for s in all_sources) or c in normalized_retrieval_sources or normalized_c in normalized_retrieval_sources:
            hits += 1
    return hits / len(valid_targets)


def check_keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """计算关键词召回率。"""
    if not expected_keywords:
        return 1.0
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer.lower())
    return hits / len(expected_keywords)


def _chunk_matches(retrieval: dict[str, Any], *, expected_chunk_title: str = "", expected_chunk_text: str = "", expected_chunk_id: str = "") -> bool:
    """判断检索结果是否命中目标 chunk。"""
    if not (expected_chunk_title or expected_chunk_text or expected_chunk_id):
        return False

    haystack_title = " ".join(
        [
            str(retrieval.get("chunk_title", "")),
            str(retrieval.get("parent_chunk_title", "")),
        ]
    ).lower()
    haystack_id = str(retrieval.get("parent_chunk_id", "")).lower()
    haystack_snippet = str(retrieval.get("snippet", "")).lower()

    if expected_chunk_id and expected_chunk_id.lower() in haystack_id:
        return True
    if expected_chunk_title and expected_chunk_title.lower() in haystack_title:
        return True
    if expected_chunk_text and expected_chunk_text.lower() in haystack_snippet:
        return True
    return False


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, value))


def calc_stage_scores(
    *,
    retrieval_recall: float,
    retrieval_mrr: float,
    retrieval_coverage: float,
    retrieval_chunk_hit: float,
    rerank_recall: float,
    rerank_mrr: float,
    rerank_coverage: float,
    rerank_chunk_hit: float,
    keyword_recall: float,
    citation_accuracy: float,
    token_f1_score: float | None,
    rouge_l_score: float | None,
    bm25_coverage_score: float | None,
    embed_similarity_score: float | None,
    faithfulness: float,
    relevance: float,
    completeness: float,
    enable_eval: bool,
    use_auxiliary_metrics: bool,
) -> dict[str, float]:
    """计算阶段式分数，返回各阶段分和 0-100 总分。"""
    retrieval_score = (
        13.0 * _clamp_score(retrieval_recall)
        + 8.0 * _clamp_score(retrieval_mrr)
        + 4.0 * _clamp_score(retrieval_coverage)
        + 5.0 * _clamp_score(retrieval_chunk_hit)
    )
    rerank_score = (
        8.0 * _clamp_score(rerank_recall)
        + 5.0 * _clamp_score(rerank_mrr)
        + 2.0 * _clamp_score(rerank_coverage)
        + 5.0 * _clamp_score(rerank_chunk_hit)
    )

    if (
        use_auxiliary_metrics
        and enable_eval
        and faithfulness >= 0
        and relevance >= 0
        and completeness >= 0
    ):
        generation_score = (
            10.0 * _clamp_score(keyword_recall)
            + 8.0 * _clamp_score(citation_accuracy)
            + 8.0 * _clamp_score(token_f1_score if token_f1_score is not None else keyword_recall)
            + 7.0 * _clamp_score(rouge_l_score if rouge_l_score is not None else keyword_recall)
            + 5.0 * _clamp_score(bm25_coverage_score if bm25_coverage_score is not None else citation_accuracy)
            + 4.0 * _clamp_score(
                embed_similarity_score
                if embed_similarity_score is not None
                else ((token_f1_score or keyword_recall) + (rouge_l_score or keyword_recall)) / 2.0
            )
            + 3.0 * _clamp_score(faithfulness)
            + 3.0 * _clamp_score(relevance)
            + 2.0 * _clamp_score(completeness)
        )
        generation_max = 50.0
    elif enable_eval and faithfulness >= 0 and relevance >= 0 and completeness >= 0:
        generation_score = (
            22.0 * _clamp_score(keyword_recall)
            + 16.0 * _clamp_score(citation_accuracy)
            + 5.0 * _clamp_score(faithfulness)
            + 4.0 * _clamp_score(relevance)
            + 3.0 * _clamp_score(completeness)
        )
        generation_max = 50.0
    else:
        generation_score = (
            30.0 * _clamp_score(keyword_recall)
            + 20.0 * _clamp_score(citation_accuracy)
        )
        generation_max = 50.0

    total_score = retrieval_score + rerank_score + generation_score
    return {
        "retrieval_score": round(retrieval_score, 2),
        "retrieval_score_max": 30.0,
        "rerank_score": round(rerank_score, 2),
        "rerank_score_max": 20.0,
        "generation_score": round(generation_score, 2),
        "generation_score_max": generation_max,
        "total_score": round(total_score, 2),
        "total_score_max": 100.0,
    }


def score_formula(enable_eval: bool, use_auxiliary_metrics: bool) -> str:
    if enable_eval and use_auxiliary_metrics:
        return (
            "retrieval(30)=recall@k*13+mrr*8+coverage*4+chunk_hit*5; "
            "rerank(20)=recall@k*8+mrr*5+coverage*2+chunk_hit*5; "
            "generation(50)=answer_accuracy*10+citation_accuracy*8+"
            "token_f1*8+rouge_l*7+bm25_coverage*5+embed_similarity*4+"
            "faithfulness*3+relevance*3+completeness*2"
        )
    if enable_eval:
        return (
            "retrieval(30)=recall@k*13+mrr*8+coverage*4+chunk_hit*5; "
            "rerank(20)=recall@k*8+mrr*5+coverage*2+chunk_hit*5; "
            "generation(50)=answer_accuracy*22+citation_accuracy*16+"
            "faithfulness*5+relevance*4+completeness*3"
        )
    return (
        "retrieval(30)=recall@k*13+mrr*8+coverage*4+chunk_hit*5; "
        "rerank(20)=recall@k*8+mrr*5+coverage*2+chunk_hit*5; "
        "generation(50)=answer_accuracy*30+citation_accuracy*20"
    )


def main() -> int:
    args = parse_args()
    enable_eval = args.with_eval and not args.no_eval
    use_auxiliary_metrics = not args.lightweight

    # 加载测试集
    test_set_path = Path(args.test_set)
    if not test_set_path.exists():
        print(f"❌ 测试集文件不存在: {test_set_path}")
        return 1

    with open(test_set_path, "r", encoding="utf-8") as f:
        test_cases: list[dict] = json.load(f)

    if not test_cases:
        print("❌ 测试集为空")
        return 1

    kb_ids = parse_kb_ids(args.kb_ids)
    output_path = args.output or f"rag_benchmark_{int(time.time())}.csv"
    summary_output_path = args.summary_output or str(Path(output_path).with_suffix(".summary.json"))

    print("=" * 60)
    print(f"RAG 准确度评测")
    print(f"  API:         {args.base_url}")
    print(f"  测试用例:     {len(test_cases)} 条")
    print(f"  知识库:       {kb_ids or '默认'}")
    print(f"  LLM 评估:    {'开启' if enable_eval else '关闭'}")
    print(f"  打分机制:     阶段式总分 retrieval(30) + rerank(20) + generation(50)")
    print(f"  评分公式:     {score_formula(enable_eval, use_auxiliary_metrics)}")
    print(f"  轻量模式:     {'开启' if args.lightweight else '关闭'}")
    print(f"  输出文件:     {output_path}")
    print(f"  汇总文件:     {summary_output_path}")
    print("=" * 60)
    print()

    # 执行评测
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    completeness_scores: list[float] = []
    keyword_recalls: list[float] = []
    retrieval_hits: list[bool] = []
    total_scores: list[float] = []
    # 新增：检索/重排/引用指标
    retrieval_mrrs: list[float] = []
    retrieval_recalls: list[float] = []
    rerank_mrrs: list[float] = []
    rerank_recalls: list[float] = []
    rerank_hits: list[bool] = []
    citation_accuracies: list[float] = []
    token_f1_scores: list[float] = []
    rouge_l_scores: list[float] = []
    bm25_coverages: list[float] = []
    embed_similarities: list[float] = []
    retrieval_stage_scores: list[float] = []
    rerank_stage_scores: list[float] = []
    generation_stage_scores: list[float] = []

    for i, case in enumerate(test_cases, 1):
        query = case["query"]
        expected_keywords = case.get("expected_keywords", [])
        expected_sources = case.get("expected_sources", [])
        expected_chunk_title = str(case.get("expected_chunk_title", "")).strip()
        expected_chunk_text = str(case.get("expected_chunk_text", "")).strip()
        expected_chunk_id = str(case.get("expected_chunk_id", "")).strip()

        print(f"[{i}/{len(test_cases)}] {query[:60]}...", end=" ", flush=True)

        try:
            response, elapsed = ask_rag(
                args.base_url, args.api_key, query,
                enable_evaluation=enable_eval,
                kb_ids=kb_ids,
                timeout=args.timeout,
            )
        except Exception as exc:
            print(f"✗ 失败: {exc}")
            results.append({"query": query, "error": str(exc)})
            continue

        latency_ms = round(elapsed * 1000)
        latencies.append(latency_ms)

        answer = response.get("answer", "")
        eval_data = response.get("evaluation") or {}
        all_retrievals = response.get("retrievals", [])

        # 按阶段拆分检索结果
        raw_retrievals, reranked_retrievals = split_retrieval_stages(response)

        # 检索命中
        hit = check_retrieval_hit({"retrievals": raw_retrievals}, expected_sources)
        retrieval_hits.append(hit)
        r_mrr = calc_mrr(raw_retrievals, expected_sources)
        r_recall = calc_recall_at_k(raw_retrievals, expected_sources)
        rr_mrr = calc_mrr(reranked_retrievals, expected_sources)
        rr_recall = calc_recall_at_k(reranked_retrievals, expected_sources)
        rr_hit = check_retrieval_hit({"retrievals": reranked_retrievals}, expected_sources)

        chunk_hit = any(
            _chunk_matches(
                r,
                expected_chunk_title=expected_chunk_title,
                expected_chunk_text=expected_chunk_text,
                expected_chunk_id=expected_chunk_id,
            )
            for r in raw_retrievals
        )
        rerank_chunk_hit = any(
            _chunk_matches(
                r,
                expected_chunk_title=expected_chunk_title,
                expected_chunk_text=expected_chunk_text,
                expected_chunk_id=expected_chunk_id,
            )
            for r in reranked_retrievals
        )

        # 检索阶段 MRR 和 Recall@K
        if expected_sources:
            retrieval_mrrs.append(r_mrr)
            retrieval_recalls.append(r_recall)

            # 重排阶段 MRR 和 Recall@K
            rerank_mrrs.append(rr_mrr)
            rerank_recalls.append(rr_recall)
            rerank_hits.append(rr_hit)

        # 引用准确率
        cite_acc = calc_citation_accuracy(answer, all_retrievals)
        citation_accuracies.append(cite_acc)

        # 关键词召回
        kw_recall = check_keyword_recall(answer, expected_keywords)
        keyword_recalls.append(kw_recall)

        # Token F1 / ROUGE-L / BM25 / Embedding 属于辅助指标，轻量模式下可跳过
        expected_answer = case.get("expected_answer", "") or case.get("reference_answer", "")
        if not args.lightweight:
            if _HAS_EVAL_ALGO and expected_answer and answer:
                f1_result = token_f1(answer, expected_answer)
                rl_result = rouge_l(answer, expected_answer)
                token_f1_scores.append(f1_result["f1"])
                rouge_l_scores.append(rl_result["f1"])
            else:
                f1_result = None
                rl_result = None

            bm25_result = None
            if _HAS_EVAL_ALGO and answer and all_retrievals:
                contexts = [r.get("snippet", "") for r in all_retrievals if r.get("snippet")]
                if contexts:
                    bm25_result = bm25_coverage(answer, contexts)
                    bm25_coverages.append(bm25_result["coverage"])
        else:
            f1_result = None
            rl_result = None
            bm25_result = None

        # Embedding 相似度（需要标准答案 + Embedding API）
        embed_sim = None
        if not args.lightweight and _HAS_EVAL_ALGO and expected_answer and answer and args.embed_url:
            try:
                embed_sim = embedding_similarity(
                    answer, expected_answer,
                    embed_url=args.embed_url,
                    embed_model=args.embed_model,
                    api_key=args.embed_api_key,
                )
                embed_similarities.append(embed_sim)
            except Exception:
                embed_sim = None

        # LLM 评估分数
        faith = eval_data.get("faithfulness", -1)
        relev = eval_data.get("relevance", -1)
        compl = eval_data.get("completeness", -1)
        overall = eval_data.get("overall", -1)

        if faith >= 0:
            faithfulness_scores.append(faith)
        if relev >= 0:
            relevance_scores.append(relev)
        if compl >= 0:
            completeness_scores.append(compl)

        stage_scores = calc_stage_scores(
            retrieval_recall=r_recall,
            retrieval_mrr=r_mrr,
            retrieval_coverage=1.0 if hit else 0.0,
            retrieval_chunk_hit=1.0 if chunk_hit else 0.0,
            rerank_recall=rr_recall,
            rerank_mrr=rr_mrr,
            rerank_coverage=1.0 if rr_hit else 0.0,
            rerank_chunk_hit=1.0 if rerank_chunk_hit else 0.0,
            keyword_recall=kw_recall,
            citation_accuracy=cite_acc,
            token_f1_score=f1_result["f1"] if f1_result else None,
            rouge_l_score=rl_result["f1"] if rl_result else None,
            bm25_coverage_score=bm25_result["coverage"] if bm25_result else None,
            embed_similarity_score=embed_sim,
            faithfulness=faith,
            relevance=relev,
            completeness=compl,
            enable_eval=enable_eval,
            use_auxiliary_metrics=use_auxiliary_metrics,
        )
        total_score = stage_scores["total_score"]
        retrieval_stage_scores.append(stage_scores["retrieval_score"])
        rerank_stage_scores.append(stage_scores["rerank_score"])
        generation_stage_scores.append(stage_scores["generation_score"])
        total_scores.append(total_score)

        row = {
            "query": query,
            "answer_preview": answer[:200],
            "expected_chunk_title": expected_chunk_title,
            "expected_chunk_id": expected_chunk_id,
            "chunk_hit": chunk_hit,
            "rerank_chunk_hit": rerank_chunk_hit,
            "pre_rerank_count": len(raw_retrievals),
            "retrieval_count": len(reranked_retrievals),
            "retrieval_hit": hit,
            "chunk_hit": chunk_hit,
            "rerank_chunk_hit": rerank_chunk_hit,
            "retrieval_recall": round(r_recall, 4),
            "retrieval_mrr": round(r_mrr, 4),
            "retrieval_stage_score": stage_scores["retrieval_score"],
            "rerank_recall": round(rr_recall, 4),
            "rerank_mrr": round(rr_mrr, 4),
            "rerank_stage_score": stage_scores["rerank_score"],
            "citation_accuracy": round(cite_acc, 3),
            "keyword_recall": round(kw_recall, 3),
            "token_f1": f1_result["f1"] if f1_result else "",
            "rouge_l": rl_result["f1"] if rl_result else "",
            "bm25_coverage": round(bm25_result["coverage"], 4) if bm25_result else "",
            "embed_similarity": round(embed_sim, 4) if embed_sim is not None else "",
            "faithfulness": faith if faith >= 0 else "",
            "relevance": relev if relev >= 0 else "",
            "completeness": compl if compl >= 0 else "",
            "overall": overall if overall >= 0 else "",
            "generation_stage_score": stage_scores["generation_score"],
            "total_score": total_score,
            "latency_ms": latency_ms,
            "strategy": response.get("strategy", ""),
        }
        results.append(row)

        # 进度指示
        status = "✓" if (hit or chunk_hit) and kw_recall >= 0.5 else "△"
        score_text = f"F={faith:.2f} R={relev:.2f}" if faith >= 0 else ""
        print(f"{status} {latency_ms}ms score={total_score:.2f} {score_text}")

    # 写 CSV
    if results:
        fieldnames: list[str] = []
        for row in results:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    # 汇总报告
    print()
    print("=" * 60)
    print("汇总报告")
    print("=" * 60)

    total = len(test_cases)
    success = len(latencies)
    failed = total - success
    summary: dict[str, Any] = {
        "test_set": str(test_set_path),
        "base_url": args.base_url,
        "kb_ids": kb_ids,
        "llm_evaluation_enabled": enable_eval,
        "output_csv": output_path,
        "total_cases": total,
        "success_cases": success,
        "failed_cases": failed,
        "score_mode": "stage_v2",
        "score_formula": score_formula(enable_eval, use_auxiliary_metrics),
    }

    print(f"  总用例:      {total}")
    print(f"  成功:        {success}")
    if failed:
        print(f"  失败:        {failed}")
    print()

    if latencies:
        avg_latency = statistics.mean(latencies)
        p50_latency = statistics.median(latencies)
        summary["avg_latency_ms"] = round(avg_latency, 2)
        summary["p50_latency_ms"] = round(p50_latency, 2)
        print(f"  平均延迟:    {avg_latency:.0f} ms")
        print(f"  P50 延迟:    {p50_latency:.0f} ms")
        if len(latencies) >= 2:
            sorted_l = sorted(latencies)
            p95_idx = int(len(sorted_l) * 0.95)
            p95_latency = sorted_l[min(p95_idx, len(sorted_l)-1)]
            summary["p95_latency_ms"] = round(p95_latency, 2)
            print(f"  P95 延迟:    {p95_latency:.0f} ms")
        print()

    # ── retrieval_report ──
    if retrieval_mrrs or retrieval_hits:
        print("\n  ── retrieval_report（检索阶段）──")
        retrieval_report: dict[str, Any] = {}

        if retrieval_recalls:
            r_recall = statistics.mean(retrieval_recalls)
            retrieval_report["recall@k"] = round(r_recall, 4)
            print(f"    recall@k:   {r_recall:.3f}")

        if retrieval_mrrs:
            r_mrr = statistics.mean(retrieval_mrrs)
            retrieval_report["mrr"] = round(r_mrr, 4)
            print(f"    mrr:        {r_mrr:.3f}")

        if retrieval_hits:
            r_cov = sum(retrieval_hits) / len(retrieval_hits)
            retrieval_report["coverage"] = round(r_cov, 4)
            print(f"    coverage:   {r_cov:.3f}")

        summary["retrieval_report"] = retrieval_report

    # ── rerank_report ──
    if rerank_mrrs:
        print("\n  ── rerank_report（重排阶段）──")
        rerank_report: dict[str, Any] = {}

        if rerank_recalls:
            rr_recall = statistics.mean(rerank_recalls)
            rerank_report["recall@k"] = round(rr_recall, 4)
            print(f"    recall@k:   {rr_recall:.3f}")

        rr_mrr = statistics.mean(rerank_mrrs)
        rerank_report["mrr"] = round(rr_mrr, 4)
        print(f"    mrr:        {rr_mrr:.3f}")

        if rerank_hits:
            rr_cov = sum(rerank_hits) / len(rerank_hits)
            rerank_report["coverage"] = round(rr_cov, 4)
            print(f"    coverage:   {rr_cov:.3f}")

        summary["rerank_report"] = rerank_report

    # ── generation_report ──
    print("\n  ── generation_report（生成阶段）──")
    generation_report: dict[str, Any] = {}

    if keyword_recalls:
        keyword_recall_avg = statistics.mean(keyword_recalls)
        generation_report["answer_accuracy"] = round(keyword_recall_avg, 4)
        print(f"    answer_accuracy:    {keyword_recall_avg:.3f}")

    if citation_accuracies:
        cite_avg = statistics.mean(citation_accuracies)
        generation_report["citation_accuracy"] = round(cite_avg, 4)
        print(f"    citation_accuracy:  {cite_avg:.3f}")

    if token_f1_scores:
        f1_avg = statistics.mean(token_f1_scores)
        generation_report["token_f1"] = round(f1_avg, 4)
        print(f"    token_f1:           {f1_avg:.3f}")
    if rouge_l_scores:
        rl_avg = statistics.mean(rouge_l_scores)
        generation_report["rouge_l"] = round(rl_avg, 4)
        print(f"    rouge_l:            {rl_avg:.3f}")
    if bm25_coverages:
        bm25_avg = statistics.mean(bm25_coverages)
        generation_report["bm25_coverage"] = round(bm25_avg, 4)
        print(f"    bm25_coverage:      {bm25_avg:.3f}")
    if embed_similarities:
        embed_avg = statistics.mean(embed_similarities)
        generation_report["embed_similarity"] = round(embed_avg, 4)
        print(f"    embed_similarity:   {embed_avg:.3f}")

    if faithfulness_scores:
        faithfulness_avg = statistics.mean(faithfulness_scores)
        generation_report["faithfulness"] = round(faithfulness_avg, 4)
        print(f"    faithfulness:       {faithfulness_avg:.3f}")
    if relevance_scores:
        relevance_avg = statistics.mean(relevance_scores)
        generation_report["relevance"] = round(relevance_avg, 4)
        print(f"    relevance:          {relevance_avg:.3f}")
    if completeness_scores:
        completeness_avg = statistics.mean(completeness_scores)
        generation_report["completeness"] = round(completeness_avg, 4)
        print(f"    completeness:       {completeness_avg:.3f}")

    if faithfulness_scores and relevance_scores and completeness_scores:
        overall_avg = (
            0.4 * statistics.mean(faithfulness_scores)
            + 0.35 * statistics.mean(relevance_scores)
            + 0.25 * statistics.mean(completeness_scores)
        )
        generation_report["llm_quality_overall"] = round(overall_avg, 4)
        print(f"    llm_quality_overall:{overall_avg:.3f}")

    if retrieval_recalls:
        generation_report["retrieval_recall"] = round(statistics.mean(retrieval_recalls), 4)
        generation_report["retrieval_coverage"] = round(sum(retrieval_hits) / len(retrieval_hits), 4) if retrieval_hits else 0
    if rerank_recalls:
        generation_report["rerank_recall"] = round(statistics.mean(rerank_recalls), 4)
        generation_report["rerank_coverage"] = round(sum(rerank_hits) / len(rerank_hits), 4) if rerank_hits else 0

    summary["generation_report"] = generation_report

    if total_scores:
        total_score_avg = statistics.mean(total_scores)
        score_report = {
            "retrieval_score": round(statistics.mean(retrieval_stage_scores), 2) if retrieval_stage_scores else 0,
            "retrieval_score_max": 30,
            "rerank_score": round(statistics.mean(rerank_stage_scores), 2) if rerank_stage_scores else 0,
            "rerank_score_max": 20,
            "generation_score": round(statistics.mean(generation_stage_scores), 2) if generation_stage_scores else 0,
            "generation_score_max": 50,
            "total_score": round(total_score_avg, 2),
            "total_score_max": 100,
        }
        summary["score_report"] = score_report
        summary["total_score_avg"] = round(total_score_avg, 2)
        summary["total_score_max"] = 100
        print("\n  ── score_report（阶段式总分）──")
        print(f"    retrieval_score:    {score_report['retrieval_score']:.2f} / 30")
        print(f"    rerank_score:       {score_report['rerank_score']:.2f} / 20")
        print(f"    generation_score:   {score_report['generation_score']:.2f} / 50")
        print(f"    total_score:        {total_score_avg:.2f} / 100")

    Path(summary_output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(summary_output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print(f"  详细结果:    {output_path}")
    print(f"  汇总结果:    {summary_output_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
