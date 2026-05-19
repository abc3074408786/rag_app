#!/usr/bin/env python3
"""Concurrent client-side benchmark for the local vLLM OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import os
import queue
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_BASE_URL = os.getenv("VLLM_LLM_BASE_URL", "http://127.0.0.1:18000").rstrip("/")
DEFAULT_API_KEY = os.getenv("VLLM_API_KEY", "change-me-vllm")
DEFAULT_MODEL = os.getenv("VLLM_LLM_SERVED_MODEL_NAME", os.getenv("VLLM_LLM_MODEL", "Qwen3.6-35B-A3B-NVFP4"))
DEFAULT_PROMPT = "请只输出：OK"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent benchmark for the local vLLM chat endpoint.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", help="Read the prompt from a UTF-8 text file.")
    parser.add_argument(
        "--prompt-repeat-chars",
        type=int,
        default=0,
        help="Repeat the prompt until it reaches about this many characters; useful for long-context tests.",
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser.parse_args()


def resolve_prompt(args: argparse.Namespace) -> str:
    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as file:
            prompt = file.read()

    if args.prompt_repeat_chars > 0 and len(prompt) < args.prompt_repeat_chars:
        separator = "\n\n"
        unit = prompt.rstrip() or DEFAULT_PROMPT
        repeated: list[str] = []
        current_len = 0
        while current_len < args.prompt_repeat_chars:
            repeated.append(unit)
            current_len += len(unit) + len(separator)
        prompt = separator.join(repeated)[: args.prompt_repeat_chars]

    return prompt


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

    return json.loads(body), elapsed


def worker(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    result_queue: queue.Queue,
) -> None:
    try:
        response_json, elapsed = post_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        usage = response_json.get("usage", {})
        result_queue.put(
            {
                "elapsed": elapsed,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        )
    except Exception as exc:  # pragma: no cover - surfacing benchmark failures
        result_queue.put({"error": str(exc)})


def main() -> int:
    args = parse_args()
    prompt = resolve_prompt(args)

    print("=== Concurrent LLM Benchmark ===")
    print(f"Base URL:    {args.base_url}")
    print(f"Model:       {args.model}")
    print(f"Concurrency: {args.concurrency}")
    print(f"Rounds:      {args.rounds}")
    print(f"Prompt:      {prompt[:120]!r}{'...' if len(prompt) > 120 else ''}")
    print(f"Prompt chars:{len(prompt)}")
    print(f"Max toks:    {args.max_tokens}")
    print("")

    aggregate_tps_values: list[float] = []
    wall_times: list[float] = []

    for round_index in range(1, args.rounds + 1):
        result_queue: queue.Queue = queue.Queue()
        threads: list[threading.Thread] = []

        start = time.perf_counter()
        for _ in range(args.concurrency):
            thread = threading.Thread(
                target=worker,
                kwargs={
                    "base_url": args.base_url,
                    "api_key": args.api_key,
                    "model": args.model,
                    "prompt": prompt,
                    "max_tokens": args.max_tokens,
                    "timeout": args.timeout,
                    "result_queue": result_queue,
                },
                daemon=True,
            )
            thread.start()
            threads.append(thread)

        for thread in threads:
            thread.join()
        wall_elapsed = time.perf_counter() - start
        wall_times.append(wall_elapsed)

        results = [result_queue.get() for _ in range(args.concurrency)]
        errors = [item["error"] for item in results if "error" in item]
        if errors:
            raise RuntimeError("; ".join(errors))

        total_prompt_tokens = sum(item["prompt_tokens"] for item in results)
        total_completion_tokens = sum(item["completion_tokens"] for item in results)
        aggregate_completion_tps = total_completion_tokens / wall_elapsed if wall_elapsed > 0 else 0.0
        aggregate_total_tps = (total_prompt_tokens + total_completion_tokens) / wall_elapsed if wall_elapsed > 0 else 0.0
        aggregate_tps_values.append(aggregate_completion_tps)

        per_request_elapsed = ", ".join(f"{item['elapsed']:.2f}s" for item in results)
        print(
            f"Round {round_index}: "
            f"wall={wall_elapsed:.2f}s, "
            f"per_request=[{per_request_elapsed}], "
            f"completion_tokens={total_completion_tokens}, "
            f"aggregate_completion_tps={aggregate_completion_tps:.2f}, "
            f"aggregate_total_tps={aggregate_total_tps:.2f}"
        )

    print("")
    print("=== Summary ===")
    print(f"Avg wall time:              {statistics.mean(wall_times):.2f}s")
    print(f"Avg aggregate completion:   {statistics.mean(aggregate_tps_values):.2f} token/s")
    print(f"Median aggregate completion:{statistics.median(aggregate_tps_values):.2f} token/s")
    print(f"Peak aggregate completion:  {max(aggregate_tps_values):.2f} token/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
