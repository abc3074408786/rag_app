#!/usr/bin/env python3
"""Quantize a Hugging Face causal LM with NVIDIA ModelOpt NVFP4."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ModelOpt NVFP4 PTQ for HF causal LM")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-format", choices=["messages", "alpaca", "raw"], default="messages")
    parser.add_argument("--num-calibration-samples", type=int, default=160)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--device-map", default="cuda", help="from_pretrained device_map: cuda or auto")
    parser.add_argument("--max-gpu-memory", default="", help="Optional GPU max memory, e.g. 56GiB")
    parser.add_argument("--max-cpu-memory", default="", help="Optional CPU max memory, e.g. 90GiB")
    parser.add_argument("--offload-folder", default="", help="Optional accelerate offload folder")
    parser.add_argument("--max-shard-size", default="5GB", help="HF save_pretrained shard size for export")
    parser.add_argument(
        "--config",
        choices=["default", "awq-lite", "awq-full", "mlp-weight-only", "mlp-only"],
        default="default",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def row_to_text(row: dict, dataset_format: str, tokenizer) -> str:
    if dataset_format == "raw":
        return str(row.get("text") or row.get("content") or "")
    if dataset_format == "alpaca":
        instruction = str(row.get("instruction") or row.get("question") or "").strip()
        inp = str(row.get("input") or row.get("context") or "").strip()
        output = str(row.get("output") or row.get("answer") or "").strip()
        user = instruction if not inp else f"{instruction}\n\n{inp}"
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": output}]
    else:
        messages = row.get("messages") or []
        if not messages:
            context = str(row.get("context") or "").strip()
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "").strip()
            user = question if not context else f"{context}\n\n{question}"
            messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)


def get_quant_config(name: str):
    import modelopt.torch.quantization as mtq

    return {
        "default": mtq.NVFP4_DEFAULT_CFG,
        "awq-lite": mtq.NVFP4_AWQ_LITE_CFG,
        "awq-full": mtq.NVFP4_AWQ_FULL_CFG,
        "mlp-weight-only": mtq.NVFP4_MLP_WEIGHT_ONLY_CFG,
        "mlp-only": mtq.NVFP4_MLP_ONLY_CFG,
    }[name]


def copy_sidecars(model_dir: Path, output_dir: Path) -> None:
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "image_processor_config.json",
    ):
        src = model_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)


def main() -> int:
    args = parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    model_dir = Path(args.model_name_or_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("ModelOpt NVFP4 quantization started")
    print(f"  model: {model_dir}")
    print(f"  data: {args.data_path}")
    print(f"  output: {output_dir}")
    print(f"  config: {args.config}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_memory = None
    if args.max_gpu_memory or args.max_cpu_memory:
        max_memory = {}
        if args.max_gpu_memory:
            max_memory[0] = args.max_gpu_memory
        if args.max_cpu_memory:
            max_memory["cpu"] = args.max_cpu_memory

    load_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "torch_dtype": torch.bfloat16,
        "device_map": args.device_map,
        "low_cpu_mem_usage": True,
    }
    if max_memory:
        load_kwargs["max_memory"] = max_memory
    if args.offload_folder:
        load_kwargs["offload_folder"] = args.offload_folder

    print(f"  device_map: {args.device_map}")
    if max_memory:
        print(f"  max_memory: {max_memory}")
    if args.offload_folder:
        print(f"  offload_folder: {args.offload_folder}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        **load_kwargs,
    )
    model.eval()

    rows = read_jsonl(Path(args.data_path))[: args.num_calibration_samples]
    texts = [row_to_text(row, args.dataset_format, tokenizer) for row in rows]
    encoded = [
        tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )
        for text in texts
    ]
    print(f"  calibration samples: {len(encoded)}")

    def forward_loop(calib_model) -> None:
        with torch.inference_mode():
            for idx, batch in enumerate(encoded, start=1):
                batch = {k: v.to("cuda") for k, v in batch.items()}
                calib_model(**batch)
                if idx % 10 == 0 or idx == len(encoded):
                    print(f"  calibrated {idx}/{len(encoded)}", flush=True)

    mtq.quantize(model, get_quant_config(args.config), forward_loop)
    mtq.print_quant_summary(model)

    original_save_pretrained = model.save_pretrained

    def save_pretrained_with_small_shards(*save_args, **save_kwargs):
        save_kwargs.setdefault("max_shard_size", args.max_shard_size)
        return original_save_pretrained(*save_args, **save_kwargs)

    model.save_pretrained = save_pretrained_with_small_shards
    print(f"  export max_shard_size: {args.max_shard_size}")
    export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=output_dir)
    tokenizer.save_pretrained(str(output_dir))
    copy_sidecars(model_dir, output_dir)

    manifest = {
        "quantizer": "modelopt.torch.quantization",
        "config": args.config,
        "model_name_or_path": str(model_dir),
        "data_path": args.data_path,
        "dataset_format": args.dataset_format,
        "num_calibration_samples": len(encoded),
        "max_seq_length": args.max_seq_length,
    }
    (output_dir / "modelopt_quantization_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("ModelOpt NVFP4 quantization completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
