#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用在线大模型从知识库蒸馏 LoRA / SFT 训练集。

适用流程：
1. 脱敏文档上传到在线 RAG；
2. 建索引；
3. 用本脚本从已索引 chunk 蒸馏 grounded Q&A 训练集；
4. 将输出喂给 DGX Spark 上的 LoRA / SFT 训练框架；
5. 断网后使用“本地微调模型 + 本地 RAG”离线运行。

默认输出 JSONL，每行一条 `messages` 格式样本，适配大多数 SFT 训练框架。
也支持导出为 `alpaca` 或 `raw` 格式。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_eval_dataset import invoke_llm, list_indexed_chunks


DEFAULT_SYSTEM_PROMPT = (
    "你是企业知识库助手。请严格依据用户提供的上下文回答，"
    "不要编造上下文中没有的信息；若上下文不足，明确说明信息不足。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从知识库蒸馏 LoRA / SFT 训练集")
    parser.add_argument("--kb-id", default="", help="从已索引知识库蒸馏，优先推荐")
    parser.add_argument("--source-dir", default="", help="本地知识库目录（fallback 模式）")
    parser.add_argument(
        "--rag-base-url",
        default=os.getenv("RAG_API_URL", "http://127.0.0.1:8010"),
        help="RAG API 地址，用于 --kb-id 模式",
    )
    parser.add_argument(
        "--rag-api-key",
        default=os.getenv("RAG_API_KEY", "change-me"),
        help="RAG API Key，用于 --kb-id 模式",
    )
    parser.add_argument(
        "--output",
        default="eval/generated_sft_dataset.jsonl",
        help="输出 JSONL 路径",
    )
    parser.add_argument(
        "--format",
        choices=["messages", "alpaca", "raw"],
        default="messages",
        help="训练集输出格式，默认 messages",
    )
    parser.add_argument(
        "--sample-chunks",
        type=int,
        default=60,
        help="最多抽样多少个 chunk",
    )
    parser.add_argument(
        "--snippet-chars",
        type=int,
        default=1200,
        help="每个 chunk 送入 teacher model 的最大字符数",
    )
    parser.add_argument(
        "--qas-per-chunk",
        type=int,
        default=2,
        help="每个 chunk 生成多少条 Q&A",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=120,
        help="训练样本总数上限",
    )
    parser.add_argument(
        "--mode",
        choices=["grounded", "plain"],
        default="grounded",
        help="grounded=问题输入带上下文，更适合 RAG 微调；plain=只保留问答",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="messages 格式下写入的 system prompt",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", ""),
        help="teacher model 名称",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:18000"),
        help="teacher model API 地址",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
        help="teacher model API Key",
    )
    parser.add_argument(
        "--provider",
        default=os.getenv("LLM_PROVIDER", "openai"),
        help="teacher model provider",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("EVAL_GENERATION_TIMEOUT", os.getenv("MODEL_REQUEST_TIMEOUT", "600"))),
        help="teacher model 请求超时秒数",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=int(os.getenv("EVAL_GENERATION_MAX_TOKENS", "4096")),
        help="每次 teacher model 输出的最大 token 数",
    )
    return parser.parse_args()


def _load_local_samples(source_dir: Path, limit: int, snippet_chars: int) -> list[dict[str, str]]:
    dataset_file = source_dir / "cleaned_dataset.jsonl"
    samples: list[dict[str, str]] = []

    if dataset_file.is_file():
        for line in dataset_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            content = str(payload.get("content", "")).strip()
            if not content:
                continue
            source = str(payload.get("source", "")).strip() or str(dataset_file.resolve())
            samples.append(
                {
                    "source": source,
                    "source_name": Path(source).name,
                    "book": "",
                    "chunk_title": str(payload.get("chunk_title") or payload.get("llm_title") or "").strip(),
                    "parent_chunk_title": str(payload.get("parent_chunk_title") or "").strip(),
                    "parent_chunk_id": "",
                    "snippet": content[:snippet_chars],
                }
            )
            if len(samples) >= limit:
                break
        return samples

    allowed_ext = {".md", ".txt", ".rst", ".json", ".jsonl"}
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed_ext:
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        samples.append(
            {
                "source": str(path.resolve()),
                "source_name": path.name,
                "book": "",
                "chunk_title": "",
                "parent_chunk_title": "",
                "parent_chunk_id": "",
                "snippet": text[:snippet_chars],
            }
        )
        if len(samples) >= limit:
            break
    return samples


def build_teacher_prompt(sample: dict[str, str], qas_per_chunk: int) -> str:
    title = sample.get("parent_chunk_title") or sample.get("chunk_title") or sample.get("book") or "(无标题)"
    return (
        "你是一个企业知识蒸馏助手。请基于下面单个知识片段，"
        f"生成 {qas_per_chunk} 条高质量中文单轮问答训练样本，用于微调一个“结合检索上下文回答问题”的助手。\n\n"
        "严格要求：\n"
        "1) 每条 question 必须能仅依据该片段回答，禁止跨片段补充背景知识。\n"
        "2) question 必须像真实用户提问，清晰、具体、单意图。\n"
        "3) answer 必须准确、完整，但不要啰嗦，不要出现“根据上下文/根据文档”这类套话。\n"
        "4) 优先覆盖时间、阈值、流程、限制条件、责任角色、编号、代号、例外情况等高信息密度事实。\n"
        "5) 不同 question 尽量问不同信息点，不要换个说法重复同一事实。\n"
        "6) evidence 必须摘自原文的 1-2 句连续片段，便于人工审计。\n"
        "7) topic 用 2-12 个字概括主题；difficulty 只能是 easy / medium / hard。\n"
        "8) 严格只输出 JSON 数组，不要解释，不要 Markdown，不要代码块。\n\n"
        "输出字段：question, answer, evidence, topic, difficulty\n\n"
        f"source: {sample['source_name']}\n"
        f"title: {title}\n"
        f"content:\n{sample['snippet']}\n"
    )


def parse_teacher_output(raw: str) -> list[dict[str, str]]:
    text = raw.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("teacher model 输出不是 JSON 数组")

    items: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if not question or not answer:
            continue
        items.append(
            {
                "question": question,
                "answer": answer,
                "evidence": str(item.get("evidence", "")).strip(),
                "topic": str(item.get("topic", "")).strip(),
                "difficulty": str(item.get("difficulty", "medium")).strip() or "medium",
            }
        )
    return items


def build_grounded_user_message(question: str, context: str) -> str:
    return (
        "请基于以下知识库上下文回答问题。若上下文不足以支持确定答案，请明确说明信息不足。\n\n"
        f"【上下文】\n{context}\n\n"
        f"【问题】\n{question}"
    )


def materialize_record(
    *,
    example: dict[str, str],
    sample: dict[str, str],
    record_id: str,
    output_format: str,
    mode: str,
    system_prompt: str,
) -> dict[str, Any]:
    question = example["question"]
    answer = example["answer"]
    context = sample["snippet"]

    metadata: dict[str, Any] = {
        "id": record_id,
        "source": sample["source"],
        "source_name": sample["source_name"],
        "chunk_title": sample.get("chunk_title", ""),
        "parent_chunk_title": sample.get("parent_chunk_title", ""),
        "question": question,
        "answer": answer,
        "context": context,
        "topic": example.get("topic", ""),
        "difficulty": example.get("difficulty", "medium"),
        "evidence": example.get("evidence", ""),
        "mode": mode,
    }

    if output_format == "raw":
        return metadata

    if output_format == "alpaca":
        return {
            **metadata,
            "instruction": question,
            "input": context if mode == "grounded" else "",
            "output": answer,
        }

    user_content = build_grounded_user_message(question, context) if mode == "grounded" else question
    return {
        **metadata,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ],
    }


def load_samples(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.kb_id.strip():
        samples = list_indexed_chunks(
            base_url=args.rag_base_url,
            api_key=args.rag_api_key,
            kb_id=args.kb_id.strip(),
            limit=args.sample_chunks,
            timeout=args.timeout,
            snippet_chars=args.snippet_chars,
        )
        if not samples:
            raise ValueError(f"知识库 {args.kb_id!r} 没有可抽样的已索引 chunk")
        return samples

    if args.source_dir.strip():
        source_dir = Path(args.source_dir)
        if not source_dir.exists():
            raise FileNotFoundError(f"source_dir 不存在: {source_dir}")
        if not source_dir.is_dir():
            raise NotADirectoryError(f"source_dir 不是目录: {source_dir}")
        samples = _load_local_samples(source_dir, args.sample_chunks, args.snippet_chars)
        if not samples:
            raise ValueError(f"目录 {source_dir!r} 没有可蒸馏的文本样本")
        return samples

    raise ValueError("请指定 --kb-id 或 --source-dir")


def generate_dataset(args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.model.strip():
        raise ValueError("请通过 --model 或环境变量 LLM_MODEL 指定 teacher model")

    samples = load_samples(args)
    dataset: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    print(f"开始蒸馏训练集: 样本 chunk 数={len(samples)}，每块 {args.qas_per_chunk} 条，输出格式={args.format}")

    for idx, sample in enumerate(samples, start=1):
        if len(dataset) >= args.max_examples:
            break

        prompt = build_teacher_prompt(sample, args.qas_per_chunk)
        raw = invoke_llm(
            prompt=prompt,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            timeout=args.timeout,
            provider=args.provider,
            max_output_tokens=args.max_output_tokens,
        )
        examples = parse_teacher_output(raw)

        kept = 0
        for local_idx, example in enumerate(examples, start=1):
            key = (sample["source"], example["question"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            record_id = f"sft_{idx:04d}_{local_idx:02d}"
            dataset.append(
                materialize_record(
                    example=example,
                    sample=sample,
                    record_id=record_id,
                    output_format=args.format,
                    mode=args.mode,
                    system_prompt=args.system_prompt,
                )
            )
            kept += 1
            if len(dataset) >= args.max_examples:
                break

        print(
            f"  [{idx}/{len(samples)}] {sample['source_name']} -> 生成 {len(examples)} 条，保留 {kept} 条，累计 {len(dataset)} 条"
        )

    if not dataset:
        raise ValueError("蒸馏结果为空，请检查 teacher model 输出或放宽采样范围。")
    return dataset


def main() -> int:
    args = parse_args()
    dataset = generate_dataset(args)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in dataset),
        encoding="utf-8",
    )

    print(f"\n已生成训练集: {output_path}")
    print(f"样本数: {len(dataset)}")
    print(f"格式: {args.format}")
    print(f"模式: {args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
