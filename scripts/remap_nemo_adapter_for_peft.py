#!/usr/bin/env python3
"""Remap NeMo AutoModel LoRA safetensors keys to PEFT default-adapter keys."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)

    state_dict = load_file(str(src / "adapter_model.safetensors"), device="cpu")
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith("model.") or key.startswith("lm_head."):
            new_key = f"base_model.model.{key}"
        else:
            new_key = key
        remapped[new_key] = value

    save_file(remapped, str(dst / "adapter_model.safetensors"))
    print(f"remapped {len(state_dict)} tensors -> {dst}")
    for key in list(remapped)[:8]:
        print(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
