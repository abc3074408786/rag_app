#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 LoRA adapter 到基础模型，输出完整离线模型目录。"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 LoRA adapter 到基础模型")
    parser.add_argument("--base-model", required=True, help="基础模型目录")
    parser.add_argument("--adapter-path", required=True, help="LoRA adapter 目录")
    parser.add_argument("--output-dir", required=True, help="合并后的完整模型输出目录")
    parser.add_argument("--trust-remote-code", action="store_true", help="允许远程代码")
    parser.add_argument("--save-tokenizer-from", default="", help="优先从该目录保存 tokenizer，默认 adapter -> base")
    parser.add_argument(
        "--model-class",
        choices=["auto", "causal-lm", "qwen3_5_moe_conditional"],
        default="auto",
        help="基础模型加载类。qwen3_5_moe_conditional 会保留完整 qwen3_5_moe 配置结构",
    )
    return parser.parse_args()


def load_base_model(args: argparse.Namespace):
    from transformers import AutoModelForCausalLM

    if args.model_class == "causal-lm":
        return AutoModelForCausalLM.from_pretrained(
            args.base_model,
            trust_remote_code=args.trust_remote_code,
        )

    config_path = Path(args.base_model) / "config.json"
    model_type = ""
    if config_path.exists():
        try:
            model_type = str(json.loads(config_path.read_text(encoding="utf-8")).get("model_type", ""))
        except Exception:
            model_type = ""

    use_conditional = args.model_class == "qwen3_5_moe_conditional" or (
        args.model_class == "auto" and model_type == "qwen3_5_moe"
    )
    if not use_conditional:
        return AutoModelForCausalLM.from_pretrained(
            args.base_model,
            trust_remote_code=args.trust_remote_code,
        )

    try:
        from transformers import Qwen3_5MoeForConditionalGeneration
    except Exception:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeForConditionalGeneration,
        )

    return Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
    )


def prepare_adapter_path(args: argparse.Namespace, temp_root: Path | None) -> str:
    if args.model_class != "qwen3_5_moe_conditional":
        return args.adapter_path

    adapter_dir = Path(args.adapter_path)
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    if not adapter_weights.exists():
        return args.adapter_path

    try:
        from safetensors.torch import load_file, save_file
    except ImportError:
        return args.adapter_path

    if temp_root is None:
        return args.adapter_path

    remapped_dir = temp_root / "adapter"
    shutil.copytree(adapter_dir, remapped_dir)

    state_dict = load_file(str(adapter_weights), device="cpu")
    remapped_state_dict = {}
    remapped_count = 0
    for key, value in state_dict.items():
        new_key = key.replace(
            "base_model.model.model.layers.",
            "base_model.model.model.language_model.layers.",
        )
        if new_key != key:
            remapped_count += 1
        remapped_state_dict[new_key] = value

    if remapped_count:
        save_file(remapped_state_dict, str(remapped_dir / "adapter_model.safetensors"))
        print(f"  Adapter key remap: {remapped_count} tensors")
        return str(remapped_dir)

    return args.adapter_path


def copy_processor_sidecars(base_model: str, output_dir: Path) -> None:
    sidecar_names = [
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "image_processor_config.json",
    ]
    base_dir = Path(base_model)
    copied = []
    for name in sidecar_names:
        source = base_dir / name
        if source.exists():
            shutil.copy2(source, output_dir / name)
            copied.append(name)
    if copied:
        print(f"  Processor sidecars copied: {', '.join(copied)}")


def maybe_copy_mtp_tensors(base_model: str, output_dir: Path) -> None:
    try:
        from compressed_tensors.utils import save_mtp_tensors_to_checkpoint
    except ImportError:
        return

    try:
        save_mtp_tensors_to_checkpoint(source_model=base_model, dest_dir=str(output_dir))
        print("  MTP tensors copied")
    except Exception as exc:
        print(f"  MTP tensor copy skipped: {exc}")


def main() -> int:
    args = parse_args()
    try:
        from peft import PeftModel
        from transformers import AutoProcessor, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on host env
        raise SystemExit(
            "缺少合并依赖。请先安装匹配 DGX Spark 环境的 PyTorch，"
            "然后执行: pip install -r requirements-train.txt"
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("开始合并 LoRA adapter")
    print(f"  基础模型: {args.base_model}")
    print(f"  Adapter: {args.adapter_path}")
    print(f"  输出目录: {output_dir}")
    print(f"  加载类: {args.model_class}")
    print()

    base_model = load_base_model(args)
    with tempfile.TemporaryDirectory(prefix="merge_lora_") as tmp:
        adapter_path = prepare_adapter_path(args, Path(tmp))
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            trust_remote_code=args.trust_remote_code,
        )
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(str(output_dir), safe_serialization=True)

    tokenizer_source = args.save_tokenizer_from or args.adapter_path or args.base_model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer.save_pretrained(str(output_dir))
    try:
        processor = AutoProcessor.from_pretrained(
            tokenizer_source,
            trust_remote_code=args.trust_remote_code,
        )
        processor.save_pretrained(str(output_dir))
    except Exception:
        pass
    copy_processor_sidecars(args.base_model, output_dir)
    maybe_copy_mtp_tensors(args.base_model, output_dir)

    print(f"合并完成，完整模型已保存到: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
