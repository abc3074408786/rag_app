#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查 DGX Spark 离线运行是否就绪。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._envfile import map_container_path_to_host, read_env_map, resolve_host_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 DGX Spark 离线运行所需资产是否齐备")
    parser.add_argument(
        "--env-file",
        default=".env.dgx-spark",
        help="环境文件路径，默认 .env.dgx-spark",
    )
    return parser.parse_args()


def _model_check(name: str, host_path: Path) -> dict[str, Any]:
    exists = host_path.is_dir()
    config_exists = (host_path / "config.json").is_file() if exists else False
    detail = "目录存在且包含 config.json" if exists and config_exists else "目录缺失或缺少 config.json"
    return {
        "name": name,
        "required": True,
        "path": str(host_path),
        "ok": exists and config_exists,
        "detail": detail,
    }


def _path_check(name: str, path: Path, *, required: bool, expect_file: bool = False) -> dict[str, Any]:
    ok = path.is_file() if expect_file else path.exists()
    detail = "存在" if ok else "缺失"
    return {
        "name": name,
        "required": required,
        "path": str(path),
        "ok": ok,
        "detail": detail,
    }


def build_offline_report(env_file: str | Path) -> dict[str, Any]:
    env_path = Path(env_file).resolve()
    env = read_env_map(env_path)

    host_model_dir = resolve_host_path(env_path, env.get("HOST_MODEL_DIR", ""), default="./models")
    host_storage_dir = resolve_host_path(env_path, env.get("HOST_STORAGE_DIR", ""), default="./storage")
    host_kb_dir = resolve_host_path(env_path, env.get("HOST_KB_DATA_DIR", ""), default="./kb_data")
    host_hf_cache_dir = resolve_host_path(env_path, env.get("HOST_HF_CACHE_DIR", ""), default="./hf_cache")

    checks: list[dict[str, Any]] = [
        _path_check("host_model_dir", host_model_dir, required=True),
        _path_check("host_storage_dir", host_storage_dir, required=True),
        _path_check("host_kb_data_dir", host_kb_dir, required=True),
        _path_check("host_hf_cache_dir", host_hf_cache_dir, required=False),
    ]

    llm_model_dir = map_container_path_to_host(
        env.get("VLLM_LLM_MODEL_PATH", "/models"),
        host_mount_path=host_model_dir,
        container_mount_path="/models",
    )
    embed_model_dir = map_container_path_to_host(
        env.get("VLLM_EMBED_MODEL_PATH", "/models"),
        host_mount_path=host_model_dir,
        container_mount_path="/models",
    )
    rerank_model_dir = map_container_path_to_host(
        env.get("VLLM_RERANK_MODEL_PATH", "/models"),
        host_mount_path=host_model_dir,
        container_mount_path="/models",
    )
    checks.extend(
        [
            _model_check("llm_model", llm_model_dir),
            _model_check("embed_model", embed_model_dir),
            _model_check("rerank_model", rerank_model_dir),
        ]
    )

    chroma_dir = map_container_path_to_host(
        env.get("CHROMA_PERSIST_DIR", "/storage/chroma"),
        host_mount_path=host_storage_dir,
        container_mount_path="/storage",
    )
    bm25_index = map_container_path_to_host(
        env.get("BM25_INDEX_PATH", "/storage/bm25/index.pkl"),
        host_mount_path=host_storage_dir,
        container_mount_path="/storage",
    )
    audit_dir = map_container_path_to_host(
        env.get("AUDIT_LOG_DIR", "/storage/audit"),
        host_mount_path=host_storage_dir,
        container_mount_path="/storage",
    )
    checks.extend(
        [
            _path_check("chroma_storage", chroma_dir, required=True),
            _path_check("bm25_index", bm25_index, required=True, expect_file=True),
            _path_check("audit_dir", audit_dir, required=False),
        ]
    )

    failures = [item for item in checks if item["required"] and not item["ok"]]
    warnings = [item for item in checks if not item["required"] and not item["ok"]]
    return {
        "env_file": str(env_path),
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "ready": not failures,
    }


def main() -> int:
    args = parse_args()
    report = build_offline_report(args.env_file)

    print("DGX Spark 离线就绪检查")
    print(f"  环境文件: {report['env_file']}")
    print()

    for item in report["checks"]:
        level = "OK" if item["ok"] else ("WARN" if not item["required"] else "ERROR")
        print(f"[{level}] {item['name']}: {item['path']}")
        print(f"       {item['detail']}")

    print()
    print(f"必需项失败: {len(report['failures'])}")
    print(f"可选项缺失: {len(report['warnings'])}")
    print(f"离线就绪: {'是' if report['ready'] else '否'}")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
