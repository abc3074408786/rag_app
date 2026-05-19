#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计测试集：检查 reference_answer 是否真的出现在源文档里。

如果 reference_answer 在原始知识库文件里搜不到，说明这条测试用例的标准答案
可能是编造的（RAG 系统不可能答对），应该改或删。

用法：
    python scripts/audit_test_set.py \
        --test-set eval/generated_test_set.json \
        --data-dir data/
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load_docs(data_dir: Path) -> dict[str, str]:
    """加载知识库目录下所有文本文件。"""
    docs = {}
    exts = {".md", ".txt", ".html", ".rst"}
    for p in data_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                docs[str(p.relative_to(data_dir))] = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
    return docs


def search_in_docs(needle: str, docs: dict[str, str]) -> list[tuple[str, str]]:
    """在所有文档中搜需要的字符串，返回 [(文件, 周围片段), ...]"""
    if not needle:
        return []
    hits = []
    for name, content in docs.items():
        idx = content.find(needle)
        if idx >= 0:
            start = max(0, idx - 40)
            end = min(len(content), idx + len(needle) + 40)
            snippet = content[start:end].replace("\n", " ")
            hits.append((name, snippet))
    return hits


def main():
    parser = argparse.ArgumentParser(description="审计测试集 reference_answer 是否在源文档中存在")
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--data-dir", required=True, help="知识库源文档根目录")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ data-dir 不存在: {data_dir}")
        return 1

    print(f"加载知识库: {data_dir}")
    docs = load_docs(data_dir)
    print(f"  共 {len(docs)} 个文档")

    with open(args.test_set, encoding="utf-8") as f:
        cases = json.load(f)

    print(f"\n审计 {len(cases)} 条测试用例\n")

    suspicious = []  # 可疑：reference_answer 在源文档里搜不到
    for i, tc in enumerate(cases, 1):
        ref = tc.get("reference_answer") or tc.get("expected_answer") or tc.get("ground_truth")
        if not ref:
            continue

        ref_short = ref.strip()
        if len(ref_short) > 50:
            # 答案太长，取前后关键词分别搜
            keywords = [k for k in re.split(r"[，。、；,;\s]+", ref_short) if len(k) >= 2][:3]
            hits_all = [search_in_docs(kw, docs) for kw in keywords]
            found = all(len(h) > 0 for h in hits_all)
            preview_hit = hits_all[0][0] if hits_all and hits_all[0] else None
        else:
            hits = search_in_docs(ref_short, docs)
            found = len(hits) > 0
            preview_hit = hits[0] if hits else None

        status = "✓" if found else "✗"
        print(f"[{i:2d}] {status} ref={ref_short[:40]!r}")
        if found and preview_hit:
            print(f"        命中 {preview_hit[0]}: ...{preview_hit[1]}...")
        else:
            suspicious.append((i, tc, ref_short))
            # 同时查 expected_keywords
            kws = tc.get("expected_keywords", [])
            for kw in kws[:3]:
                hits = search_in_docs(kw, docs)
                if hits:
                    print(f"        但 keyword {kw!r} 在 {hits[0][0]} 中: ...{hits[0][1]}...")
                else:
                    print(f"        keyword {kw!r} 也搜不到")

    print(f"\n{'=' * 60}")
    print(f"审计完成")
    print(f"{'=' * 60}")
    print(f"  可疑用例（reference 找不到）: {len(suspicious)} / {len(cases)}")
    if suspicious:
        print(f"\n可疑用例列表（建议人工复核）：")
        for i, tc, ref in suspicious:
            print(f"  [{i:2d}] query: {tc['query'][:60]}")
            print(f"       ref:   {ref[:60]}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
