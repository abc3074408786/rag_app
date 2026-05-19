#!/usr/bin/env python3
"""Simple LLM throughput benchmark for the local vLLM OpenAI-compatible endpoint.

This benchmark measures end-to-end latency and estimates token/s from the API's
usage counters. It does not attempt to reproduce the engine's internal prompt
throughput metric; instead it gives a practical client-side measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_BASE_URL = os.getenv("VLLM_LLM_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
DEFAULT_API_KEY = os.getenv("VLLM_API_KEY", "change-me-vllm")
DEFAULT_MODEL = os.getenv("VLLM_LLM_SERVED_MODEL_NAME", os.getenv("VLLM_LLM_MODEL", "Qwen3.6-35B-A3B-NVFP4"))
DEFAULT_PROMPT = "请用中文简短解释什么是 RAG，并给一个简单例子。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the local vLLM chat endpoint.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL without endpoint suffix.")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Bearer API key.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Served model name.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="User prompt to send.")
    parser.add_argument("--runs", type=int, default=3, help="Number of benchmark runs.")
    parser.add_argument("--max-tokens", type=int, default=128, help="Requested max output tokens.")
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout in seconds.")
    return parser.parse_args()


def post_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any], float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }

    request = urllib.request.Request(
        url=f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request failed: {exc}") from exc
    elapsed = time.perf_counter() - start

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response: {body[:500]!r}") from exc

    return parsed, elapsed


def main() -> int:
    args = parse_args()

    print("=== LLM Benchmark ===")
    print(f"Base URL: {args.base_url}")
    print(f"Model:    {args.model}")
    print(f"Runs:     {args.runs}")
    print(f"Prompt:   {args.prompt}")
    print(f"Max toks: {args.max_tokens}")
    print("")

    elapsed_values: list[float] = []
    completion_tps_values: list[float] = []
    total_tps_values: list[float] = []
    prompt_tokens_values: list[int] = []
    completion_tokens_values: list[int] = []

    for run_index in range(1, args.runs + 1):
        response_json, elapsed = post_chat_completion(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )

        usage = response_json.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        completion_tps = (completion_tokens / elapsed) if elapsed > 0 else 0.0
        total_tps = (total_tokens / elapsed) if elapsed > 0 else 0.0

        elapsed_values.append(elapsed)
        completion_tps_values.append(completion_tps)
        total_tps_values.append(total_tps)
        prompt_tokens_values.append(prompt_tokens)
        completion_tokens_values.append(completion_tokens)

        print(
            f"Run {run_index}: "
            f"elapsed={elapsed:.2f}s, "
            f"prompt_tokens={prompt_tokens}, "
            f"completion_tokens={completion_tokens}, "
            f"completion_tps={completion_tps:.2f}, "
            f"total_tps={total_tps:.2f}"
        )

    print("")
    print("=== Summary ===")
    print(f"Avg elapsed:         {statistics.mean(elapsed_values):.2f}s")
    print(f"Median elapsed:      {statistics.median(elapsed_values):.2f}s")
    print(f"Avg prompt tokens:   {statistics.mean(prompt_tokens_values):.1f}")
    print(f"Avg completion toks: {statistics.mean(completion_tokens_values):.1f}")
    print(f"Avg completion tps:  {statistics.mean(completion_tps_values):.2f}")
    print(f"Median completion:   {statistics.median(completion_tps_values):.2f}")
    print(f"Avg total tps:       {statistics.mean(total_tps_values):.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
