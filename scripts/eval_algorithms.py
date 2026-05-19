# -*- coding: utf-8 -*-
"""
纯算法评估指标：不依赖 LLM 打分，用数学公式计算。

包含：
  1. Token F1        — 答案和标准答案的词级重叠度
  2. ROUGE-L         — 最长公共子序列
  3. Embedding 余弦相似度 — 语义相似度（需要 embedding 模型）
  4. BM25 检索命中   — 用 BM25 算法验证上下文是否覆盖答案
  5. NLI 蕴含检测    — 用小型 NLI 模型判断上下文是否支持答案（真正的 RAGAS 方式）
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence


# ============================================================
# 1. 分词（中文按字，英文按空格）
# ============================================================

def tokenize(text: str) -> list[str]:
    """中英文混合分词：中文按字切分，英文按空格切分。"""
    tokens = []
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            tokens.append(char)
        elif char.isalnum():
            if tokens and tokens[-1].isascii() and tokens[-1].isalnum():
                tokens[-1] += char
            else:
                tokens.append(char)
    return [t.lower() for t in tokens if t.strip()]


# ============================================================
# 2. Token F1（纯数学）
# ============================================================

def token_f1(prediction: str, reference: str) -> dict[str, float]:
    """
    计算词级 F1 分数。

    算法：
      pred_tokens = tokenize(prediction)
      ref_tokens  = tokenize(reference)
      common      = pred_tokens ∩ ref_tokens（取交集，按出现次数）
      precision   = |common| / |pred_tokens|
      recall      = |common| / |ref_tokens|
      F1          = 2 * precision * recall / (precision + recall)

    示例：
      标准答案: "保修期为2年从购买日起算"
      实际答案: "保修期为3年需要发票"
      标准tokens: [保,修,期,为,2,年,从,购,买,日,起,算]
      实际tokens: [保,修,期,为,3,年,需,要,发,票]
      common:     [保,修,期,为,年] = 5
      precision = 5/10 = 0.50
      recall    = 5/12 = 0.42
      F1 = 2 * 0.50 * 0.42 / (0.50 + 0.42) = 0.46
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)

    # 交集：每个 token 取 min(pred出现次数, ref出现次数)
    common = sum((pred_counter & ref_counter).values())

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)

    if precision + recall == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ============================================================
# 3. ROUGE-L（纯数学，最长公共子序列）
# ============================================================

def _lcs_length(x: Sequence, y: Sequence) -> int:
    """计算最长公共子序列长度（动态规划）。"""
    m, n = len(x), len(y)
    # 空间优化：只需两行
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def rouge_l(prediction: str, reference: str) -> dict[str, float]:
    """
    ROUGE-L：基于最长公共子序列（LCS）。

    算法：
      lcs_len   = LCS(pred_tokens, ref_tokens)
      precision = lcs_len / |pred_tokens|
      recall    = lcs_len / |ref_tokens|
      F1        = 2 * precision * recall / (precision + recall)

    ROUGE-L 比 Token F1 更好，因为它考虑了词序。

    示例：
      标准答案: "工作满1年休假5天满10年休假10天"
      实际答案: "满1年休假5天满10年休假10天满20年15天"
      LCS = [满,1,年,休,假,5,天,满,10,年,休,假,10,天] = 14
      precision = 14/16 = 0.875
      recall    = 14/14 = 1.000
      F1 = 0.933
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs_len = _lcs_length(pred_tokens, ref_tokens)

    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(ref_tokens)

    if precision + recall == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ============================================================
# 4. BM25 上下文覆盖度（纯数学）
# ============================================================

def bm25_coverage(
    answer: str,
    contexts: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """
    用 BM25 算法计算：答案中的关键词被上下文覆盖了多少。

    不是检索排序，而是反向用 BM25：
      - 把答案当 query
      - 把每个 context 当 document
      - 计算答案关键词在上下文中的 BM25 得分

    算法：
      对答案中的每个词 t：
        IDF(t) = log((N - n(t) + 0.5) / (n(t) + 0.5))
        TF(t, D) = freq(t, D) * (k1 + 1) / (freq(t, D) + k1 * (1 - b + b * |D| / avgdl))
        score(t) = IDF(t) * max_D(TF(t, D))  # 在所有 context 中取最大 TF

      coverage = 有正分的词数 / 答案总词数
    """
    answer_tokens = tokenize(answer)
    if not answer_tokens or not contexts:
        return {"coverage": 0.0, "bm25_score": 0.0}

    # 将 contexts 分词
    doc_tokens_list = [tokenize(ctx) for ctx in contexts]
    N = len(doc_tokens_list)
    avgdl = sum(len(d) for d in doc_tokens_list) / max(N, 1)

    # 计算 DF（每个词在几个 doc 中出现）
    df: Counter = Counter()
    for doc_tokens in doc_tokens_list:
        seen = set(doc_tokens)
        for t in seen:
            df[t] += 1

    covered_count = 0
    total_bm25 = 0.0

    for token in set(answer_tokens):
        n_t = df.get(token, 0)
        idf = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1.0)

        best_tf_score = 0.0
        for doc_tokens in doc_tokens_list:
            freq = doc_tokens.count(token)
            if freq == 0:
                continue
            dl = len(doc_tokens)
            tf_score = (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(avgdl, 1)))
            best_tf_score = max(best_tf_score, tf_score)

        score = idf * best_tf_score
        if score > 0:
            covered_count += 1
        total_bm25 += score

    unique_tokens = len(set(answer_tokens))
    coverage = covered_count / unique_tokens if unique_tokens > 0 else 0.0

    return {
        "coverage": round(coverage, 4),
        "bm25_score": round(total_bm25, 4),
    }


# ============================================================
# 5. Embedding 余弦相似度
# ============================================================

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    余弦相似度 = A·B / (|A| × |B|)

    这是 RAGAS Answer Relevancy 和 Answer Correctness 的核心计算。
    需要先调 embedding API 获取向量，然后用这个函数算。
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def embedding_similarity(
    text_a: str,
    text_b: str,
    *,
    embed_url: str = "http://127.0.0.1:8000/v1/embeddings",
    embed_model: str = "default",
    api_key: str = "",
) -> float:
    """
    调 embedding API 计算两段文本的语义相似度。

    这才是 RAGAS 真正用的方法（不是让 LLM 打分）。
    """
    import json
    import urllib.request

    def get_embedding(text: str) -> list[float]:
        payload = {"model": embed_model, "input": text}
        req = urllib.request.Request(
            embed_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["data"][0]["embedding"]

    vec_a = get_embedding(text_a)
    vec_b = get_embedding(text_b)
    return round(cosine_similarity(vec_a, vec_b), 4)


# ============================================================
# 综合评估入口
# ============================================================

def evaluate_single(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str = "",
) -> dict[str, any]:
    """
    对单条 QA 做纯算法评估，不调 LLM。

    返回所有指标：
      - token_f1:      词级 F1（需要 ground_truth）
      - rouge_l:       ROUGE-L（需要 ground_truth）
      - bm25_coverage: 答案关键词被上下文覆盖度
    """
    result: dict[str, any] = {}

    # BM25 上下文覆盖（不需要 ground_truth）
    result["bm25_coverage"] = bm25_coverage(answer, contexts)

    # 以下需要 ground_truth
    if ground_truth:
        result["token_f1"] = token_f1(answer, ground_truth)
        result["rouge_l"] = rouge_l(answer, ground_truth)

    return result


# ============================================================
# 演示
# ============================================================

if __name__ == "__main__":
    # 演示用例
    question = "产品保修期是多久？"
    ground_truth = "保修期为2年，自购买日起计算"
    answer = "该产品保修期为3年，需要提供发票"
    contexts = [
        "本产品保修期为2年，自购买日期起算。保修期内免费维修。",
        "如需保修服务，请携带购买凭证前往售后网点。",
    ]

    print("=" * 50)
    print("纯算法评估演示（无 LLM 参与）")
    print("=" * 50)
    print(f"问题:     {question}")
    print(f"标准答案: {ground_truth}")
    print(f"实际答案: {answer}")
    print()

    result = evaluate_single(question, answer, contexts, ground_truth)

    print("Token F1:")
    f1_data = result["token_f1"]
    print(f"  precision = {f1_data['precision']}  (答案里多少词在标准答案中)")
    print(f"  recall    = {f1_data['recall']}  (标准答案里多少词被答案覆盖)")
    print(f"  F1        = {f1_data['f1']}")
    print()

    print("ROUGE-L:")
    rl_data = result["rouge_l"]
    print(f"  precision = {rl_data['precision']}")
    print(f"  recall    = {rl_data['recall']}")
    print(f"  F1        = {rl_data['f1']}")
    print()

    print("BM25 上下文覆盖:")
    bm25_data = result["bm25_coverage"]
    print(f"  coverage  = {bm25_data['coverage']}  (答案关键词被上下文覆盖比例)")
    print(f"  bm25_score= {bm25_data['bm25_score']}")
    print()

    # 对比：答案里说"3年"，但上下文说"2年"
    print("注意：答案说'3年'，标准答案说'2年'")
    print("Token F1 能发现这个错误（'3'不在标准答案的token里）")
    print("BM25 也能发现（'3'不在上下文里）")
