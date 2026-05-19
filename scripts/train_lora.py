#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LoRA 微调入口：直接消费 messages/alpaca/raw JSONL 训练集。

设计目标：
1. 默认兼容 DGX Spark 上的本地模型目录；
2. 直接读取前一步蒸馏出的 `messages` / `alpaca` / `raw` 格式 JSONL；
3. 默认使用标准 LoRA，4bit/QLoRA 仅作为可选项；
4. 训练完成后输出 adapter 目录，供 merge_lora.py 合并为完整模型。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = (
    "你是企业知识库助手。请严格依据提供的上下文回答问题，"
    "若上下文不足以支持确定答案，请明确说明信息不足。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA 微调本地模型")
    parser.add_argument("--model-name-or-path", required=True, help="基础模型本地目录或 HF 名称")
    parser.add_argument("--data-path", required=True, help="训练集 JSONL/JSON 路径")
    parser.add_argument("--output-dir", required=True, help="LoRA adapter 输出目录")
    parser.add_argument(
        "--dataset-format",
        choices=["auto", "messages", "alpaca", "raw"],
        default="auto",
        help="训练集格式，默认 auto",
    )
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="缺省 system prompt")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="最大序列长度")
    parser.add_argument("--validation-split", type=float, default=0.05, help="验证集比例，0 表示不切分")
    parser.add_argument("--max-train-samples", type=int, default=0, help="训练样本上限，0 表示全部")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="验证样本上限，0 表示全部")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="auto",
        help="LoRA target modules，逗号分隔；默认 auto",
    )

    parser.add_argument("--trust-remote-code", action="store_true", help="允许远程代码")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="启用梯度检查点")
    parser.add_argument("--load-in-4bit", action="store_true", help="启用 4bit 量化加载（可选）")
    parser.add_argument("--fp16", action="store_true", help="强制 fp16")
    parser.add_argument("--bf16", action="store_true", help="强制 bf16")
    parser.add_argument(
        "--train-on-prompt",
        action="store_true",
        help="对全部 token 计算 loss；默认仅训练 assistant 响应",
    )
    parser.add_argument("--resume-from-checkpoint", default="", help="从 checkpoint 恢复训练")
    parser.add_argument("--report-to", default="none", help="TrainingArguments.report_to")
    parser.add_argument("--merge-output-dir", default="", help="训练完成后直接合并 LoRA 并输出完整模型目录")
    return parser.parse_args()


def load_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"训练集不存在: {file_path}")

    if file_path.suffix.lower() == ".jsonl":
        records = []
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
    raise ValueError(f"无法解析训练集格式: {file_path}")


def detect_dataset_format(record: dict[str, Any], hint: str = "auto") -> str:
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
    raise ValueError("无法自动识别训练集格式，请显式传入 --dataset-format")


def _stringify_content(content: Any) -> str:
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


def build_grounded_user_message(question: str, context: str) -> str:
    return (
        "请基于以下知识库上下文回答问题。若上下文不足以支持确定答案，请明确说明信息不足。\n\n"
        f"【上下文】\n{context}\n\n"
        f"【问题】\n{question}"
    )


def normalize_record_to_messages(
    record: dict[str, Any],
    *,
    dataset_format: str,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    if dataset_format == "messages":
        raw_messages = record.get("messages")
        if not isinstance(raw_messages, list):
            raise ValueError("messages 格式样本缺少 messages 数组")
        messages: list[dict[str, str]] = []
        has_system = False
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            content = _stringify_content(item.get("content", ""))
            if not role or not content:
                continue
            if role == "system":
                has_system = True
            messages.append({"role": role, "content": content})
        if not messages:
            raise ValueError("messages 格式样本为空")
        if default_system_prompt and not has_system:
            messages.insert(0, {"role": "system", "content": default_system_prompt})
        return messages

    if dataset_format == "alpaca":
        instruction = str(record.get("instruction", "")).strip()
        answer = str(record.get("output", record.get("response", ""))).strip()
        if not instruction or not answer:
            raise ValueError("alpaca 格式样本缺少 instruction/output")
        user_message = instruction
        input_text = str(record.get("input", "")).strip()
        if input_text:
            user_message = f"{instruction}\n\n【补充输入】\n{input_text}"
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
            raise ValueError("raw 格式样本缺少 question/answer")
        user_message = build_grounded_user_message(question, context) if context else question
        return [
            {"role": "system", "content": default_system_prompt},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer},
        ]

    raise ValueError(f"不支持的训练集格式: {dataset_format}")


def render_messages_fallback(messages: list[dict[str, str]]) -> str:
    role_map = {"system": "System", "user": "User", "assistant": "Assistant"}
    lines: list[str] = []
    for message in messages:
        role = role_map.get(message["role"], message["role"].title())
        lines.append(f"{role}:\n{message['content']}\n")
    return "\n".join(lines).strip()


def render_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    return render_messages_fallback(messages)


def tokenize_conversation(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_seq_length: int,
    train_on_prompt: bool,
) -> dict[str, list[int]]:
    full_text = render_messages(tokenizer, messages)
    tokenized = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )
    input_ids = list(tokenized["input_ids"])
    attention_mask = list(tokenized["attention_mask"])

    if train_on_prompt:
        labels = list(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    labels = [-100] * len(input_ids)
    prefix_messages: list[dict[str, str]] = []
    for message in messages:
        role = message["role"]
        if role != "assistant":
            prefix_messages.append(message)
            continue

        before_text = render_messages(tokenizer, prefix_messages) if prefix_messages else ""
        upto_text = render_messages(tokenizer, prefix_messages + [message])
        before_ids = tokenizer(
            before_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )["input_ids"] if before_text else []
        upto_ids = tokenizer(
            upto_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )["input_ids"]

        start = min(len(before_ids), len(input_ids))
        end = min(len(upto_ids), len(input_ids))
        for idx in range(start, end):
            labels[idx] = input_ids[idx]
        prefix_messages.append(message)

    if all(label == -100 for label in labels):
        labels = list(input_ids)

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def split_records(
    records: list[dict[str, Any]],
    *,
    validation_split: float,
    seed: int,
    max_train_samples: int,
    max_eval_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = list(records)
    random.Random(seed).shuffle(items)

    eval_records: list[dict[str, Any]] = []
    if validation_split > 0 and len(items) > 1:
        eval_size = max(1, int(len(items) * validation_split))
        eval_size = min(eval_size, len(items) - 1)
        eval_records = items[:eval_size]
        train_records = items[eval_size:]
    else:
        train_records = items

    if max_train_samples > 0:
        train_records = train_records[:max_train_samples]
    if max_eval_samples > 0:
        eval_records = eval_records[:max_eval_samples]
    return train_records, eval_records


def resolve_target_modules(model: Any, target_modules: str) -> list[str] | str:
    if target_modules.strip() and target_modules.strip().lower() != "auto":
        return [item.strip() for item in target_modules.split(",") if item.strip()]

    import torch

    linear_suffixes: set[str] = set()
    unsafe_suffixes: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            suffix = name.split(".")[-1]
            if suffix == "lm_head":
                continue
            if hasattr(module, "weight") and getattr(module, "weight") is not None:
                linear_suffixes.add(suffix)
            else:
                unsafe_suffixes.add(suffix)

    linear_suffixes -= unsafe_suffixes

    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "query_key_value",
        "dense",
        "fc1",
        "fc2",
        "c_attn",
        "c_proj",
    ]
    selected = [name for name in preferred if name in linear_suffixes]
    if unsafe_suffixes:
        print(
            "WARN 自动 LoRA target_modules 跳过了不兼容的线性层后缀: "
            + ",".join(sorted(unsafe_suffixes))
        )
    if selected:
        print("自动选择的 LoRA target_modules: " + ",".join(selected))
        return selected
    if linear_suffixes:
        selected = sorted(linear_suffixes)
        print("自动选择的 LoRA target_modules: " + ",".join(selected))
        return selected
    if unsafe_suffixes:
        raise ValueError(
            "自动检测到的线性层都不兼容 LoRA 注入。"
            "这通常说明当前模型目录是量化/打包后的推理权重，"
            "请改用可训练的 HF 权重，或显式传入 --target-modules q_proj,k_proj,v_proj,o_proj 之类的安全子集。"
        )
    return "all-linear"


def _module_name_matches(name: str, target_modules: list[str] | str) -> bool:
    if isinstance(target_modules, str):
        return target_modules == "all-linear"
    return any(name == target or name.endswith(f".{target}") for target in target_modules)


def validate_target_modules_for_lora(model: Any, target_modules: list[str] | str) -> None:
    import torch

    matched: list[str] = []
    incompatible: list[str] = []

    for name, module in model.named_modules():
        if not _module_name_matches(name, target_modules):
            continue
        matched.append(name)
        if isinstance(module, torch.nn.Linear):
            if not hasattr(module, "weight") or getattr(module, "weight") is None:
                incompatible.append(name)

    if not matched:
        raise ValueError(
            "没有找到与 --target-modules 匹配的模块。"
            "请检查模块名是否与当前模型结构一致。"
        )

    if incompatible:
        preview = ", ".join(incompatible[:8])
        extra = "" if len(incompatible) <= 8 else f" 等 {len(incompatible)} 个模块"
        raise ValueError(
            "目标模块不兼容标准 LoRA 注入："
            f"{preview}{extra}。"
            "这些模块缺少标准 weight 属性，通常说明当前模型目录是 NVFP4/打包后的推理权重，"
            "不是可直接用 transformers+peft 微调的 HF 训练权重。"
            "请改用未量化的 BF16/FP16 基座模型，或更换支持该权重格式的训练栈。"
        )


def ensure_training_deps() -> dict[str, Any]:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
            default_data_collator,
        )
    except ImportError as exc:  # pragma: no cover - depends on host env
        raise SystemExit(
            "缺少训练依赖。请先安装匹配 DGX Spark 环境的 PyTorch，"
            "然后执行: pip install -r requirements-train.txt"
        ) from exc

    return {
        "torch": torch,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "get_peft_model": get_peft_model,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
        "default_data_collator": default_data_collator,
    }


def build_manifest(
    args: argparse.Namespace,
    *,
    dataset_format: str,
    train_examples: int,
    eval_examples: int,
    target_modules: list[str] | str,
) -> dict[str, Any]:
    return {
        "base_model": args.model_name_or_path,
        "data_path": args.data_path,
        "dataset_format": dataset_format,
        "train_examples": train_examples,
        "eval_examples": eval_examples,
        "max_seq_length": args.max_seq_length,
        "train_on_prompt": args.train_on_prompt,
        "load_in_4bit": args.load_in_4bit,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
        },
        "optimization": {
            "batch_size": args.per_device_train_batch_size,
            "grad_accumulation": args.gradient_accumulation_steps,
            "epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
        },
    }


def run_training(args: argparse.Namespace) -> int:
    deps = ensure_training_deps()
    torch = deps["torch"]
    LoraConfig = deps["LoraConfig"]
    get_peft_model = deps["get_peft_model"]
    prepare_model_for_kbit_training = deps["prepare_model_for_kbit_training"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    AutoTokenizer = deps["AutoTokenizer"]
    BitsAndBytesConfig = deps["BitsAndBytesConfig"]
    Trainer = deps["Trainer"]
    TrainingArguments = deps["TrainingArguments"]

    records = load_records(args.data_path)
    if not records:
        raise ValueError("训练集为空")

    dataset_format = detect_dataset_format(records[0], args.dataset_format)
    train_records, eval_records = split_records(
        records,
        validation_split=args.validation_split,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
    if not train_records:
        raise ValueError("训练集切分后为空")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("LoRA 训练启动")
    print(f"  基础模型: {args.model_name_or_path}")
    print(f"  训练集: {args.data_path}")
    print(f"  训练格式: {dataset_format}")
    print(f"  训练样本: {len(train_records)}")
    print(f"  验证样本: {len(eval_records)}")
    print(f"  输出目录: {output_dir}")
    print(f"  4bit 加载: {'是' if args.load_in_4bit else '否'}")
    print()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 or torch.cuda.is_available() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    elif args.bf16:
        model_kwargs["torch_dtype"] = torch.bfloat16
    elif args.fp16:
        model_kwargs["torch_dtype"] = torch.float16
    elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        **model_kwargs,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    target_modules = resolve_target_modules(model, args.target_modules)
    validate_target_modules_for_lora(model, target_modules)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_features = [
        tokenize_conversation(
            tokenizer,
            normalize_record_to_messages(
                item,
                dataset_format=dataset_format,
                default_system_prompt=args.system_prompt,
            ),
            max_seq_length=args.max_seq_length,
            train_on_prompt=args.train_on_prompt,
        )
        for item in train_records
    ]
    eval_features = [
        tokenize_conversation(
            tokenizer,
            normalize_record_to_messages(
                item,
                dataset_format=dataset_format,
                default_system_prompt=args.system_prompt,
            ),
            max_seq_length=args.max_seq_length,
            train_on_prompt=args.train_on_prompt,
        )
        for item in eval_records
    ]

    class SupervisedDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.items[idx]

    class CausalLMCollator:
        def __init__(self, pad_token_id: int) -> None:
            self.pad_token_id = pad_token_id

        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
            max_len = max(len(item["input_ids"]) for item in features)
            batch_input_ids = []
            batch_attention_mask = []
            batch_labels = []
            for item in features:
                pad_len = max_len - len(item["input_ids"])
                batch_input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
                batch_attention_mask.append(item["attention_mask"] + [0] * pad_len)
                batch_labels.append(item["labels"] + [-100] * pad_len)
            return {
                "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
            }

    train_dataset = SupervisedDataset(train_features)
    eval_dataset = SupervisedDataset(eval_features) if eval_features else None
    collator = CausalLMCollator(tokenizer.pad_token_id)

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "eval_steps": args.eval_steps if eval_dataset else None,
        "bf16": args.bf16 or (not args.fp16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "fp16": args.fp16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "report_to": args.report_to if args.report_to != "none" else [],
        "remove_unused_columns": False,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "seed": args.seed,
    }
    evaluation_value = "steps" if eval_dataset else "no"
    training_signature = inspect.signature(TrainingArguments.__init__)
    if "evaluation_strategy" in training_signature.parameters:
        training_kwargs["evaluation_strategy"] = evaluation_value
    elif "eval_strategy" in training_signature.parameters:
        training_kwargs["eval_strategy"] = evaluation_value
    else:
        raise ValueError(
            "当前 transformers 版本的 TrainingArguments 不支持 evaluation_strategy/eval_strategy，"
            "无法配置验证流程。请升级/降级 transformers，或调整训练镜像。"
        )

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    trainer_signature = inspect.signature(Trainer.__init__)
    if "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    if args.merge_output_dir:
        merged_output_dir = Path(args.merge_output_dir)
        merged_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n开始直接合并训练后的 LoRA adapter -> {merged_output_dir}")
        merged_model = trainer.model.merge_and_unload()
        merged_model.save_pretrained(str(merged_output_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_output_dir))
        print(f"完整模型已保存到: {merged_output_dir}")

    manifest = build_manifest(
        args,
        dataset_format=dataset_format,
        train_examples=len(train_dataset),
        eval_examples=len(eval_dataset) if eval_dataset else 0,
        target_modules=target_modules,
    )
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n训练完成，LoRA adapter 已保存到: {output_dir}")
    return 0


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
