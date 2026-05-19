#!/usr/bin/env python3
"""Minimal official-style Qwen3.6 NVFP4 smoke for local merged checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoProcessor, AutoTokenizer, Qwen3_5MoeForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official-style Qwen3.6 NVFP4 smoke")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-format", choices=["messages", "raw"], default="messages")
    parser.add_argument("--num-calibration-samples", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mtp-from", default="")
    parser.add_argument("--save-compressed", action="store_true")
    parser.add_argument("--pipeline", default="", choices=["", "basic", "sequential"])
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    return rows


def stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts)
    return str(content).strip()


def row_to_messages(row: dict[str, Any], dataset_format: str) -> list[dict[str, Any]]:
    if dataset_format == "messages" and isinstance(row.get("messages"), list):
        messages = []
        for m in row["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip()
            content = stringify_content(m.get("content", ""))
            if role and content:
                messages.append({"role": role, "content": content})
        if messages:
            return messages

    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or row.get("query") or row.get("prompt") or "").strip()
    answer = str(row.get("answer") or row.get("output") or row.get("response") or "").strip()
    user = question if not context else f"{context}\n\n{question}"
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def build_dataset(rows: list[dict[str, Any]], processor: Any, tokenizer: Any, args: argparse.Namespace) -> Dataset:
    rng = random.Random(args.seed)
    rows = list(rows)
    rng.shuffle(rows)
    rows = rows[: args.num_calibration_samples]
    features = []
    for row in rows:
        messages = row_to_messages(row, args.dataset_format)
        processor_messages = [
            {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
            for m in messages
        ]
        try:
            encoded = processor.apply_chat_template(
                processor_messages,
                tokenize=True,
                return_dict=True,
                add_generation_prompt=False,
                processor_kwargs={
                    "return_tensors": "pt",
                    "padding": False,
                    "truncation": True,
                    "max_length": args.max_seq_length,
                    "add_special_tokens": False,
                },
            )
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            encoded = tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=args.max_seq_length,
                padding=False,
            )
        sample: dict[str, list[int]] = {}
        for key, value in encoded.items():
            if hasattr(value, "squeeze"):
                value = value.squeeze(0).tolist()
            sample[key] = list(value)
        if sample.get("input_ids"):
            features.append(sample)
    if not features:
        raise RuntimeError("No calibration features produced")
    return Dataset.from_list(features)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Official-style NVFP4 smoke started")
    print(f"  model: {args.model_name_or_path}")
    print(f"  data: {args.data_path}")
    print(f"  output: {output_dir}")
    print(f"  samples: {args.num_calibration_samples}")
    print(f"  max_seq_length: {args.max_seq_length}")
    print(f"  pipeline: {args.pipeline or '(llmcompressor default)'}")

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        dtype="auto",
        trust_remote_code=args.trust_remote_code,
    )
    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)

    rows = load_jsonl(Path(args.data_path))
    ds = build_dataset(rows, processor, tokenizer, args)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="NVFP4",
        ignore=[
            "re:.*lm_head",
            "re:visual.*",
            "re:model.visual.*",
            "re:.*mlp.gate$",
            "re:.*embed_tokens$",
            "re:.*shared_expert_gate$",
            "re:.*linear_attn.*",
        ],
    )

    def data_collator(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        assert len(batch) == 1
        return {key: torch.tensor(value) for key, value in batch[0].items()}

    kwargs = {
        "model": model,
        "recipe": recipe,
        "dataset": ds,
        "max_seq_length": args.max_seq_length,
        "num_calibration_samples": len(ds),
        "moe_calibrate_all_experts": True,
        "data_collator": data_collator,
    }
    if args.pipeline:
        kwargs["pipeline"] = args.pipeline
    oneshot(**kwargs)

    print(f"Saving to: {output_dir}")
    if args.save_compressed:
        model.save_pretrained(str(output_dir), save_compressed=True)
    else:
        model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    if args.copy_mtp_from:
        from compressed_tensors.utils import save_mtp_tensors_to_checkpoint

        save_mtp_tensors_to_checkpoint(source_model=args.copy_mtp_from, dest_dir=str(output_dir))

    (output_dir / "official_smoke_manifest.json").write_text(
        json.dumps(
            {
                "source_model": args.model_name_or_path,
                "data_path": args.data_path,
                "num_calibration_samples": len(ds),
                "max_seq_length": args.max_seq_length,
                "pipeline": args.pipeline or "llmcompressor_default",
                "save_compressed": args.save_compressed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Official-style NVFP4 smoke completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
