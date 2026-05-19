#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""切换 .env.dgx-spark 中的 LLM 到指定 merged 模型目录。"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._envfile import (
    derive_served_model_name,
    map_host_path_to_container,
    read_env_map,
    resolve_host_path,
    update_env_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="切换 DGX Spark 的 LLM 模型配置到 merged 模型")
    parser.add_argument(
        "--env-file",
        default=".env.dgx-spark",
        help="要更新的环境文件，默认 .env.dgx-spark",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="merged 后的宿主机模型目录，必须位于 HOST_MODEL_DIR 挂载目录下",
    )
    parser.add_argument(
        "--served-model-name",
        default="",
        help="显式指定 VLLM_LLM_MODEL / VLLM_LLM_SERVED_MODEL_NAME，默认由目录名推断",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要写入的配置，不实际修改文件",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="在模型目录写入 offline_runtime_manifest.json，记录切换结果",
    )
    return parser.parse_args()


def sanitize_llm_extra_args(raw_args: str) -> tuple[str, bool]:
    if not raw_args.strip():
        return raw_args, False

    tokens = shlex.split(raw_args)
    cleaned: list[str] = []
    removed = False

    zero_arg_flags = {
        "--enable-lora",
        "--enable-lora-bias",
        "--fully-sharded-loras",
    }
    single_value_flags = {
        "--max-lora-rank",
        "--max-loras",
        "--max-cpu-loras",
        "--lora-extra-vocab-size",
        "--lora-dtype",
        "--lora-modules",
        "--default-mm-loras",
    }
    multi_value_flags = {
        "--lora-target-modules",
        "--long-lora-scaling-factors",
    }

    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token in zero_arg_flags:
            removed = True
            idx += 1
            continue
        if token in single_value_flags:
            removed = True
            idx += 2
            continue
        if token in multi_value_flags:
            removed = True
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("-"):
                idx += 1
            continue
        cleaned.append(token)
        idx += 1

    return shlex.join(cleaned), removed


def plan_switch(
    env_file: str | Path,
    model_dir: str | Path,
    *,
    served_model_name: str = "",
) -> dict[str, Any]:
    env_path = Path(env_file).resolve()
    env_map = read_env_map(env_path)
    host_model_dir = resolve_host_path(env_path, env_map.get("HOST_MODEL_DIR", ""), default="./models")
    target_host_dir = Path(model_dir).resolve()

    if not target_host_dir.exists():
        raise FileNotFoundError(f"模型目录不存在: {target_host_dir}")
    if not target_host_dir.is_dir():
        raise NotADirectoryError(f"模型路径不是目录: {target_host_dir}")
    if not (target_host_dir / "config.json").exists():
        raise FileNotFoundError(f"模型目录缺少 config.json: {target_host_dir}")

    target_container_path = map_host_path_to_container(
        target_host_dir,
        host_mount_path=host_model_dir,
        container_mount_path="/models",
    )
    name = served_model_name.strip() or derive_served_model_name(target_host_dir.name)

    updates = {
        "VLLM_LLM_MODEL_PATH": target_container_path,
        "VLLM_LLM_SERVED_MODEL_NAME": name,
        "VLLM_LLM_MODEL": name,
    }
    cleaned_extra_args, removed_lora_flags = sanitize_llm_extra_args(env_map.get("VLLM_LLM_EXTRA_ARGS", ""))
    if removed_lora_flags:
        updates["VLLM_LLM_EXTRA_ARGS"] = cleaned_extra_args
    return {
        "env_file": str(env_path),
        "host_model_dir": str(host_model_dir),
        "target_host_dir": str(target_host_dir),
        "target_container_path": target_container_path,
        "served_model_name": name,
        "removed_runtime_lora": removed_lora_flags,
        "updates": updates,
    }


def main() -> int:
    args = parse_args()
    plan = plan_switch(
        args.env_file,
        args.model_dir,
        served_model_name=args.served_model_name,
    )

    print("DGX Spark 模型切换")
    print(f"  环境文件: {plan['env_file']}")
    print(f"  宿主机模型目录: {plan['target_host_dir']}")
    print(f"  容器内模型路径: {plan['target_container_path']}")
    print(f"  服务模型名: {plan['served_model_name']}")
    if plan.get("removed_runtime_lora"):
        print("  运行时 LoRA: 已从 VLLM_LLM_EXTRA_ARGS 中移除")
    print()

    if args.dry_run:
        print("Dry-run：以下键会被更新")
        for key, value in plan["updates"].items():
            print(f"  {key}={value}")
        return 0

    changes = update_env_file(args.env_file, plan["updates"])
    print("已写入 .env 配置：")
    for key, old_value, new_value in changes:
        before = old_value if old_value is not None else "<missing>"
        print(f"  {key}: {before} -> {new_value}")

    if args.write_manifest:
        manifest_path = Path(plan["target_host_dir"]) / "offline_runtime_manifest.json"
        manifest = {
            "base_env_file": plan["env_file"],
            "served_model_name": plan["served_model_name"],
            "host_model_dir": plan["target_host_dir"],
            "container_model_path": plan["target_container_path"],
        }
        try:
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  runtime manifest: {manifest_path}")
        except PermissionError as exc:
            print(f"  WARN runtime manifest skipped: {exc}")

    print()
    print("下一步在 DGX Spark 上执行：")
    print(
        "docker compose --env-file "
        f"{shlex.quote(args.env_file)} "
        "-f docker-compose.dgx-spark.yml up -d --force-recreate "
        "vllm-llm rag-api clawx-proxy"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
