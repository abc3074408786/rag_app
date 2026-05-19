#!/usr/bin/env python3
"""Experimental NVFP4-like PTQ flow using llmcompressor.

This script is designed for the DGX Spark workflow in this repository:

1. Generate a local SFT/calibration dataset in messages/alpaca/raw JSONL.
2. Fine-tune a trainable HF base model with LoRA.
3. Merge LoRA back into a full HF model directory.
4. Quantize that merged model into a compressed-tensors checkpoint.

This is not the NVIDIA official NVFP4 export path. For DGX Spark / NVIDIA
runtime-aligned NVFP4 quantization, prefer scripts/quantize_modelopt_nvfp4.py,
which uses NVIDIA TensorRT Model Optimizer (ModelOpt). This file is kept as an
experimental compatibility path for compressed-tensors / llmcompressor testing.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = (
    "You are an enterprise knowledge-base assistant. Answer strictly from the "
    "provided context. If the context is insufficient, say so clearly."
)

DEFAULT_IGNORE_PATTERNS = [
    "re:.*lm_head",
    "re:.*visual.*",
    "re:.*model.visual.*",
    "re:.*embed_tokens",
    "re:.*mlp.gate",
    "re:.*shared_expert_gate",
    "re:.*linear_attn.*",
]

# Qwen3.5/3.6 MoE expert MLP blocks expose gate_proj/up_proj/down_proj as
# separate Linear modules. A generic "targets=Linear" NVFP4 PTQ pass can
# quantize their paired w1/w3 paths independently, which is fast but has shown
# severe accuracy loss with vLLM's current NVFP4 MoE runtime. Keep these expert
# projections in higher precision by default and make full expert quantization
# an explicit opt-in.
DEFAULT_MOE_EXPERT_IGNORE_PATTERNS = [
    r"re:.*mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$",
    r"re:.*mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experimental llmcompressor compressed-tensors PTQ path; prefer ModelOpt for official NVFP4"
    )
    parser.add_argument("--model-name-or-path", required=True, help="Merged HF model directory")
    parser.add_argument("--data-path", required=True, help="Calibration dataset JSONL/JSON path")
    parser.add_argument("--output-dir", required=True, help="Output directory for NVFP4 checkpoint")
    parser.add_argument(
        "--dataset-format",
        choices=["auto", "messages", "alpaca", "raw"],
        default="auto",
        help="Calibration dataset format",
    )
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="Default system prompt")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Calibration sequence length")
    parser.add_argument(
        "--num-calibration-samples",
        type=int,
        default=128,
        help="Maximum number of calibration samples to use",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--targets",
        default="Linear",
        help="Quantization targets passed to QuantizationModifier, comma-separated or single token",
    )
    parser.add_argument(
        "--ignore-pattern",
        action="append",
        default=[],
        help="Extra ignore pattern for QuantizationModifier; repeatable",
    )
    parser.add_argument(
        "--clear-default-ignore",
        action="store_true",
        help="Do not apply the built-in Qwen-style ignore list",
    )
    parser.add_argument(
        "--quantize-moe-experts",
        dest="quantize_moe_experts",
        action="store_true",
        help=(
            "Allow NVFP4 quantization of MoE expert gate/up/down projections. "
            "Disabled by default because generic per-Linear PTQ can produce "
            "bad expert scale pairings on Qwen3.5/3.6 MoE checkpoints."
        ),
    )
    parser.add_argument(
        "--no-quantize-moe-experts",
        dest="quantize_moe_experts",
        action="store_false",
        help="Keep MoE expert gate/up/down projections in higher precision.",
    )
    parser.set_defaults(quantize_moe_experts=False)
    parser.add_argument(
        "--pipeline",
        choices=["independent", "sequential", "basic", "datafree"],
        default="sequential",
        help="llmcompressor oneshot pipeline",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Model load dtype before quantization",
    )
    parser.add_argument(
        "--device-map",
        default="",
        help="Optional device_map forwarded to from_pretrained, e.g. auto",
    )
    parser.add_argument(
        "--offload-folder",
        default="",
        help="Optional offload folder forwarded to from_pretrained",
    )
    parser.add_argument(
        "--copy-mtp-from",
        default="",
        help="Optional source model path used with compressed_tensors.utils.save_mtp_tensors_to_checkpoint",
    )
    parser.add_argument(
        "--moe-calibrate-all-experts",
        dest="moe_calibrate_all_experts",
        action="store_true",
        help="Enable all-expert MoE calibration",
    )
    parser.add_argument(
        "--no-moe-calibrate-all-experts",
        dest="moe_calibrate_all_experts",
        action="store_false",
        help="Disable all-expert MoE calibration",
    )
    parser.set_defaults(moe_calibrate_all_experts=True)
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow remote model code")
    return parser.parse_args()


def ensure_quantization_deps() -> dict[str, Any]:
    try:
        import torch
        from datasets import Dataset
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on host env
        raise SystemExit(
            "Missing NVFP4 quantization dependencies. Set "
            "LORA_PIP_REQUIREMENTS=/workspace/requirements-quantize.txt and rerun "
            "inside the DGX Spark training container."
        ) from exc

    return {
        "torch": torch,
        "Dataset": Dataset,
        "oneshot": oneshot,
        "QuantizationModifier": QuantizationModifier,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoProcessor": AutoProcessor,
        "AutoTokenizer": AutoTokenizer,
    }


def load_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Calibration dataset not found: {file_path}")

    if file_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                records.append(payload)
        return records

    payload = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        return [payload]
    raise ValueError(f"Unsupported calibration dataset structure: {file_path}")


def detect_dataset_format(record: dict[str, Any], hint: str) -> str:
    if hint != "auto":
        return hint
    if isinstance(record.get("messages"), list):
        return "messages"
    if "instruction" in record and ("output" in record or "response" in record):
        return "alpaca"
    if (
        any(key in record for key in ("question", "query", "prompt"))
        and any(key in record for key in ("answer", "output", "response", "reference_answer"))
    ):
        return "raw"
    raise ValueError("Unable to detect dataset format. Pass --dataset-format explicitly.")


def build_grounded_user_message(question: str, context: str) -> str:
    return (
        "Answer the question using only the following knowledge-base context. "
        "If the context is insufficient, say so clearly.\n\n"
        f"[Context]\n{context}\n\n"
        f"[Question]\n{question}"
    )


def stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(str(item["content"]).strip())
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def normalize_record_to_messages(
    record: dict[str, Any],
    *,
    dataset_format: str,
    default_system_prompt: str,
) -> list[dict[str, str]]:
    if dataset_format == "messages":
        raw_messages = record.get("messages")
        if not isinstance(raw_messages, list):
            raise ValueError("messages sample is missing the messages list")
        messages: list[dict[str, str]] = []
        has_system = False
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            content = stringify_content(item.get("content", ""))
            if not role or not content:
                continue
            if role == "system":
                has_system = True
            messages.append({"role": role, "content": content})
        if not messages:
            raise ValueError("messages sample is empty")
        if default_system_prompt and not has_system:
            messages.insert(0, {"role": "system", "content": default_system_prompt})
        return messages

    if dataset_format == "alpaca":
        instruction = str(record.get("instruction", "")).strip()
        answer = str(record.get("output", record.get("response", ""))).strip()
        input_text = str(record.get("input", "")).strip()
        if not instruction or not answer:
            raise ValueError("alpaca sample is missing instruction/output")
        user_message = instruction if not input_text else f"{instruction}\n\n[Extra Input]\n{input_text}"
        return [
            {"role": "system", "content": default_system_prompt},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer},
        ]

    if dataset_format == "raw":
        question = str(record.get("question") or record.get("query") or record.get("prompt") or "").strip()
        answer = str(
            record.get("answer")
            or record.get("output")
            or record.get("response")
            or record.get("reference_answer")
            or ""
        ).strip()
        context = str(record.get("context") or record.get("input") or record.get("content") or "").strip()
        if not question or not answer:
            raise ValueError("raw sample is missing question/answer")
        user_message = build_grounded_user_message(question, context) if context else question
        return [
            {"role": "system", "content": default_system_prompt},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer},
        ]

    raise ValueError(f"Unsupported dataset format: {dataset_format}")


def render_messages_fallback(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for message in messages:
        role = message["role"].title()
        lines.append(f"{role}:\n{message['content']}\n")
    return "\n".join(lines).strip()


def render_messages(chat_template_source: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(chat_template_source, "apply_chat_template") and getattr(chat_template_source, "chat_template", None):
        template_messages = messages
        if chat_template_source.__class__.__name__.endswith("Processor"):
            template_messages = [
                {
                    "role": message["role"],
                    "content": [{"type": "text", "text": message["content"]}],
                }
                for message in messages
            ]
        return chat_template_source.apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    return render_messages_fallback(messages)


def build_calibration_samples(
    records: list[dict[str, Any]],
    *,
    dataset_format: str,
    tokenizer: Any,
    chat_template_source: Any,
    default_system_prompt: str,
    max_seq_length: int,
    num_calibration_samples: int,
    seed: int,
) -> list[dict[str, list[int]]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if num_calibration_samples > 0:
        shuffled = shuffled[:num_calibration_samples]

    features: list[dict[str, list[int]]] = []
    for record in shuffled:
        messages = normalize_record_to_messages(
            record,
            dataset_format=dataset_format,
            default_system_prompt=default_system_prompt,
        )
        text = render_messages(chat_template_source, messages)
        tokenized = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )
        input_ids = list(tokenized["input_ids"])
        attention_mask = list(tokenized["attention_mask"])
        if input_ids:
            features.append({"input_ids": input_ids, "attention_mask": attention_mask})
    if not features:
        raise ValueError("No usable calibration samples were produced")
    return features


def parse_targets(raw_value: str) -> list[str] | str:
    parts = [item.strip() for item in raw_value.split(",") if item.strip()]
    if not parts:
        raise ValueError("targets must not be empty")
    return parts if len(parts) > 1 else parts[0]


def resolve_ignore_patterns(args: argparse.Namespace) -> list[str]:
    patterns = [] if args.clear_default_ignore else list(DEFAULT_IGNORE_PATTERNS)
    if not args.quantize_moe_experts:
        patterns.extend(DEFAULT_MOE_EXPERT_IGNORE_PATTERNS)
    patterns.extend(item.strip() for item in args.ignore_pattern if item and item.strip())
    return patterns


def resolve_torch_dtype(torch: Any, dtype_name: str) -> Any:
    if dtype_name == "auto":
        return "auto"
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def load_qwen35_moe_text_model(
    model_name_or_path: str,
    *,
    dtype_value: Any,
    load_kwargs: dict[str, Any],
) -> Any:
    try:
        from transformers import Qwen3_5MoeForCausalLM
    except Exception:
        try:
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
        except Exception as exc:
            raise RuntimeError(
                "Current transformers stack does not include Qwen3.5/3.6 MoE text classes. "
                f"Model: {model_name_or_path}. "
                "This usually happens when /workspace/requirements-quantize.txt installs "
                "transformers 4.57.x into the target deps dir. That stack does not ship "
                "transformers.models.qwen3_5_moe, so Qwen3.6-35B-A3B cannot even be loaded. "
                "Use /workspace/requirements-quantize-vllm-latest.txt for this model, or another "
                "runtime that provides transformers 5.x with Qwen3.5/3.6 MoE support."
            ) from exc

    if dtype_value == "auto":
        try:
            return Qwen3_5MoeForCausalLM.from_pretrained(model_name_or_path, dtype="auto", **load_kwargs)
        except TypeError:
            return Qwen3_5MoeForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

    try:
        return Qwen3_5MoeForCausalLM.from_pretrained(model_name_or_path, dtype=dtype_value, **load_kwargs)
    except TypeError:
        return Qwen3_5MoeForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype_value,
            **load_kwargs,
        )


def load_qwen35_moe_conditional_model(
    model_name_or_path: str,
    *,
    dtype_value: Any,
    load_kwargs: dict[str, Any],
) -> Any:
    try:
        from transformers import Qwen3_5MoeForConditionalGeneration
    except Exception:
        try:
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                Qwen3_5MoeForConditionalGeneration,
            )
        except Exception as exc:
            raise RuntimeError(
                "Current transformers stack does not include Qwen3.5/3.6 MoE conditional-generation classes. "
                f"Model: {model_name_or_path}. "
                "This usually happens when /workspace/requirements-quantize.txt installs "
                "transformers 4.57.x into the target deps dir. That stack does not ship "
                "transformers.models.qwen3_5_moe, so Qwen3.6-35B-A3B cannot even be loaded. "
                "Use /workspace/requirements-quantize-vllm-latest.txt for this model, or another "
                "runtime that provides transformers 5.x with Qwen3.5/3.6 MoE support."
            ) from exc

    if dtype_value == "auto":
        try:
            return Qwen3_5MoeForConditionalGeneration.from_pretrained(
                model_name_or_path,
                dtype="auto",
                **load_kwargs,
            )
        except TypeError:
            return Qwen3_5MoeForConditionalGeneration.from_pretrained(
                model_name_or_path,
                **load_kwargs,
            )

    try:
        return Qwen3_5MoeForConditionalGeneration.from_pretrained(
            model_name_or_path,
            dtype=dtype_value,
            **load_kwargs,
        )
    except TypeError:
        return Qwen3_5MoeForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype_value,
            **load_kwargs,
        )


def load_model(AutoModelForCausalLM: Any, torch: Any, args: argparse.Namespace) -> Any:
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
    }
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    if args.offload_folder:
        load_kwargs["offload_folder"] = args.offload_folder

    dtype_value = resolve_torch_dtype(torch, args.dtype)
    config_path = Path(args.model_name_or_path) / "config.json"
    if config_path.exists():
        try:
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config_data = {}
        model_type = str(config_data.get("model_type", "")).strip()
        architectures = config_data.get("architectures") or []
        if (
            model_type == "qwen3_5_moe"
            or "Qwen3_5MoeForConditionalGeneration" in architectures
        ):
            return load_qwen35_moe_conditional_model(
                args.model_name_or_path,
                dtype_value=dtype_value,
                load_kwargs=load_kwargs,
            )
        if model_type == "qwen3_5_moe_text" or "Qwen3_5MoeForCausalLM" in architectures:
            return load_qwen35_moe_text_model(
                args.model_name_or_path,
                dtype_value=dtype_value,
                load_kwargs=load_kwargs,
            )

    try:
        if dtype_value == "auto":
            return AutoModelForCausalLM.from_pretrained(args.model_name_or_path, dtype="auto", **load_kwargs)
        return AutoModelForCausalLM.from_pretrained(args.model_name_or_path, dtype=dtype_value, **load_kwargs)
    except TypeError:
        if dtype_value == "auto":
            return AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **load_kwargs)
        return AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype_value,
            **load_kwargs,
        )


def maybe_load_processor(AutoProcessor: Any, model_name_or_path: str, trust_remote_code: bool) -> Any | None:
    try:
        return AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    except Exception:
        return None


def maybe_copy_mtp_tensors(source_model: str, output_dir: Path) -> None:
    try:
        from compressed_tensors.utils import save_mtp_tensors_to_checkpoint
    except ImportError:
        print("Skipping MTP tensor copy because compressed_tensors.utils is unavailable")
        return

    try:
        save_mtp_tensors_to_checkpoint(source_model=source_model, dest_dir=str(output_dir))
        print(f"Copied MTP tensors from: {source_model}")
    except Exception as exc:  # pragma: no cover - depends on checkpoint layout
        print(f"Skipping MTP tensor copy: {exc}")


def validate_saved_nvfp4_checkpoint(output_dir: Path) -> dict[str, Any]:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - depends on host env
        raise RuntimeError(
            "safetensors is required to validate the saved NVFP4 checkpoint. "
            "Install the quantization requirements and rerun."
        ) from exc

    model_files = sorted(output_dir.glob("model*.safetensors"))
    if not model_files:
        raise RuntimeError(f"No safetensors shards found under: {output_dir}")

    weight_scale_tensors = 0
    zero_weight_scale_tensors = 0
    weight_global_scale_tensors = 0
    nonpositive_weight_global_scale_tensors = 0
    invalid_weight_global_scale_tensors = 0

    for shard in model_files:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.endswith(".weight_scale"):
                    tensor = handle.get_tensor(key).reshape(-1).float()
                    weight_scale_tensors += 1
                    if int((tensor != 0).sum().item()) == 0:
                        zero_weight_scale_tensors += 1
                elif key.endswith(".weight_global_scale"):
                    tensor = handle.get_tensor(key).reshape(-1).float()
                    weight_global_scale_tensors += 1
                    values = [float(item) for item in tensor.tolist()]
                    if any(not math.isfinite(value) for value in values):
                        invalid_weight_global_scale_tensors += 1
                    if any(value <= 0 for value in values):
                        nonpositive_weight_global_scale_tensors += 1

    summary = {
        "weight_scale_tensors": weight_scale_tensors,
        "zero_weight_scale_tensors": zero_weight_scale_tensors,
        "weight_global_scale_tensors": weight_global_scale_tensors,
        "nonpositive_weight_global_scale_tensors": nonpositive_weight_global_scale_tensors,
        "invalid_weight_global_scale_tensors": invalid_weight_global_scale_tensors,
    }

    if weight_scale_tensors == 0 or weight_global_scale_tensors == 0:
        raise RuntimeError(
            "Saved checkpoint is missing NVFP4 scale tensors. "
            f"Validation summary: {summary}"
        )

    if zero_weight_scale_tensors or nonpositive_weight_global_scale_tensors or invalid_weight_global_scale_tensors:
        raise RuntimeError(
            "Saved NVFP4 checkpoint failed validation. "
            "Detected zeroed weight_scale tensors or invalid/non-positive "
            "weight_global_scale tensors, which usually means the "
            "llmcompressor/compressed-tensors stack produced a broken export. "
            f"Validation summary: {summary}"
        )

    return summary


def build_manifest(
    args: argparse.Namespace,
    *,
    dataset_format: str,
    used_samples: int,
    targets: list[str] | str,
    ignore_patterns: list[str],
) -> dict[str, Any]:
    return {
        "source_model": args.model_name_or_path,
        "calibration_data_path": args.data_path,
        "dataset_format": dataset_format,
        "num_calibration_samples": used_samples,
        "max_seq_length": args.max_seq_length,
        "quantization": {
            "scheme": "NVFP4",
            "targets": targets,
            "ignore": ignore_patterns,
            "pipeline": args.pipeline,
            "moe_calibrate_all_experts": args.moe_calibrate_all_experts,
            "quantize_moe_experts": args.quantize_moe_experts,
        },
        "dtype": args.dtype,
        "copy_mtp_from": args.copy_mtp_from,
    }


def run_quantization(args: argparse.Namespace) -> int:
    deps = ensure_quantization_deps()
    torch = deps["torch"]
    Dataset = deps["Dataset"]
    oneshot = deps["oneshot"]
    QuantizationModifier = deps["QuantizationModifier"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    AutoProcessor = deps["AutoProcessor"]
    AutoTokenizer = deps["AutoTokenizer"]

    records = load_records(args.data_path)
    if not records:
        raise ValueError("Calibration dataset is empty")

    dataset_format = detect_dataset_format(records[0], args.dataset_format)
    targets = parse_targets(args.targets)
    ignore_patterns = resolve_ignore_patterns(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("NVFP4 quantization started")
    print(f"  Source model: {args.model_name_or_path}")
    print(f"  Calibration data: {args.data_path}")
    print(f"  Dataset format: {dataset_format}")
    print(f"  Max seq length: {args.max_seq_length}")
    print(f"  Requested calibration samples: {args.num_calibration_samples}")
    print(f"  Targets: {targets}")
    print(f"  Quantize MoE experts: {args.quantize_moe_experts}")
    print(f"  Pipeline: {args.pipeline}")
    print(f"  Output dir: {output_dir}")
    print()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token is None:
        raise ValueError("Tokenizer has no pad_token/eos_token/unk_token available")
    tokenizer.padding_side = "right"

    processor = maybe_load_processor(AutoProcessor, args.model_name_or_path, args.trust_remote_code)
    chat_template_source = tokenizer
    if processor is not None and getattr(processor, "chat_template", None):
        chat_template_source = processor

    calibration_features = build_calibration_samples(
        records,
        dataset_format=dataset_format,
        tokenizer=tokenizer,
        chat_template_source=chat_template_source,
        default_system_prompt=args.system_prompt,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=args.num_calibration_samples,
        seed=args.seed,
    )
    calibration_dataset = Dataset.from_list(calibration_features)

    def data_collator(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in features)
        batch_input_ids = []
        batch_attention_mask = []
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            batch_input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad_len)
            batch_attention_mask.append(item["attention_mask"] + [0] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        }

    model = load_model(AutoModelForCausalLM, torch, args)
    recipe = QuantizationModifier(
        targets=targets,
        scheme="NVFP4",
        ignore=ignore_patterns,
    )

    oneshot_kwargs: dict[str, Any] = {
        "model": model,
        "dataset": calibration_dataset,
        "recipe": recipe,
        "max_seq_length": args.max_seq_length,
        "num_calibration_samples": len(calibration_features),
        "data_collator": data_collator,
        "moe_calibrate_all_experts": args.moe_calibrate_all_experts,
    }
    oneshot_signature = inspect.signature(oneshot)
    if "pipeline" in oneshot_signature.parameters:
        oneshot_kwargs["pipeline"] = args.pipeline

    oneshot(**oneshot_kwargs)

    print(f"\nSaving compressed NVFP4 checkpoint to: {output_dir}")
    model.save_pretrained(str(output_dir), save_compressed=True)
    tokenizer.save_pretrained(str(output_dir))
    if processor is not None:
        processor.save_pretrained(str(output_dir))
    if args.copy_mtp_from:
        maybe_copy_mtp_tensors(args.copy_mtp_from, output_dir)

    manifest = build_manifest(
        args,
        dataset_format=dataset_format,
        used_samples=len(calibration_features),
        targets=targets,
        ignore_patterns=ignore_patterns,
    )
    validation_summary = validate_saved_nvfp4_checkpoint(output_dir)
    manifest["validation"] = {
        "saved_checkpoint": "passed",
        **validation_summary,
    }
    print(f"NVFP4 validation passed: {validation_summary}")
    (output_dir / "quantization_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("NVFP4 quantization completed")
    print(f"  Saved model: {output_dir}")
    return 0


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return run_quantization(args)


if __name__ == "__main__":
    raise SystemExit(main())
