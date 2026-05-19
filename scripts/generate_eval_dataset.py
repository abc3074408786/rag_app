#!/usr/bin/env python3
"""使用 LLM 自动生成 RAG 评测数据集。

输出格式与 benchmark_rag.py 兼容：
[
  {
    "query": "...",
    "expected_keywords": ["..."],
    "expected_sources": ["..."]
  }
]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from rag_vllm import VLLMChatClient
except ImportError:  # pragma: no cover - fallback for host environments without project deps
    VLLMChatClient = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动生成 RAG 评测集 JSON")
    parser.add_argument(
        "--source-dir",
        default="",
        help="知识库目录（用于抽样文件和主题）",
    )
    parser.add_argument(
        "--kb-id",
        default="",
        help="从已索引知识库抽样生成评测集；适合父子索引。指定后可不传 --source-dir",
    )
    parser.add_argument(
        "--rag-base-url",
        default=os.getenv("RAG_API_URL", "http://127.0.0.1:8010"),
        help="RAG API 地址，用于 --kb-id 模式读取已索引分块",
    )
    parser.add_argument(
        "--rag-api-key",
        default=os.getenv("RAG_API_KEY", "change-me"),
        help="RAG API Key，用于 --kb-id 模式读取已索引分块",
    )
    parser.add_argument(
        "--output",
        default="eval/generated_test_set.json",
        help="输出 JSON 路径",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=30,
        help="生成题目数量",
    )
    parser.add_argument(
        "--sample-files",
        type=int,
        default=40,
        help="最多采样多少个文件名供模型参考",
    )
    parser.add_argument(
        "--sample-chunks",
        type=int,
        default=80,
        help="--kb-id 模式下最多抽样多少个已索引分块",
    )
    parser.add_argument(
        "--snippet-chars",
        type=int,
        default=700,
        help="--kb-id 模式下每个索引分块最多送入模型的字符数",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=int(os.getenv("EVAL_GENERATION_MAX_TOKENS", "8192")),
        help="生成评测集时允许模型输出的最大 token 数",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", ""),
        help="生成数据集使用的模型（默认读 LLM_MODEL）",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:18000"),
        help="LLM 服务地址（默认读 LLM_BASE_URL）",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
        help="API Key（默认读 VLLM_API_KEY/OPENAI_API_KEY）",
    )
    parser.add_argument(
        "--provider",
        default=os.getenv("LLM_PROVIDER", "openai"),
        help="模型提供商（默认读 LLM_PROVIDER）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("EVAL_GENERATION_TIMEOUT", os.getenv("MODEL_REQUEST_TIMEOUT", "600"))),
        help="模型请求超时秒数（默认读 EVAL_GENERATION_TIMEOUT/MODEL_REQUEST_TIMEOUT）",
    )
    return parser.parse_args()


def list_candidate_files(source_dir: Path, limit: int) -> list[str]:
    allowed_ext = {
        ".md",
        ".txt",
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".csv",
        ".json",
        ".jsonl",
    }
    files: list[str] = []
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in allowed_ext:
            continue
        rel = path.relative_to(source_dir).as_posix()
        files.append(rel)
        if len(files) >= limit:
            break
    return files


def build_prompt(file_samples: list[str], count: int) -> str:
    files_text = "\n".join(f"- {item}" for item in file_samples) if file_samples else "- (无文件样本)"
    return (
        "你是 RAG 评测专家。请基于给定知识库文件名，生成一组高质量测试问题，"
        "用于评估单知识库问答准确度。\n\n"
        f"目标数量：{count} 条。\n"
        "请覆盖多类型问题：事实型、流程型、对比型、边界/限制、排障型。\n"
        "每条都必须包含：\n"
        '1) "query"：用户问题\n'
        '2) "expected_keywords"：2-5 个关键词\n'
        '3) "expected_sources"：1-2 个最可能命中的源文件（必须来自下方文件列表）\n\n'
        "严格只输出 JSON 数组，不要解释，不要 Markdown。\n\n"
        "文件列表：\n"
        f"{files_text}\n"
    )


def get_json(url: str, api_key: str, *, timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"X-API-Key": api_key},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
        raise RuntimeError(f"读取 RAG API 超时或连接失败: {url} ({exc})") from exc


def invoke_llm(
    *,
    prompt: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    provider: str,
    max_output_tokens: int,
) -> str:
    if VLLMChatClient is not None:
        client = VLLMChatClient(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            temperature=0.2,
            provider=provider,
        )
        return client.invoke(
            [("human", prompt)],
            max_tokens=max_output_tokens,
            disable_thinking=True,
        )

    root = base_url.rstrip("/")
    endpoint = f"{root}/chat/completions" if root.endswith("/v1") else f"{root}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": max_output_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
        raise RuntimeError(
            "LLM 请求超时或连接失败。可尝试增大 --timeout，或减少 "
            "--sample-chunks / --snippet-chars / --count / --max-output-tokens。"
            f" 当前 base_url={base_url!r}, timeout={timeout}s。原始错误: {exc}"
        ) from exc
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM 响应没有 choices: {data}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not content and message.get("reasoning"):
        raise RuntimeError(
            "LLM 只返回了 reasoning，没有返回最终 JSON。"
            "请减少 --sample-chunks 或 --snippet-chars，或增大 --max-output-tokens。"
        )
    if not content:
        raise RuntimeError(f"LLM 响应没有 message.content: {data}")
    return str(content)


def list_indexed_chunks(
    *,
    base_url: str,
    api_key: str,
    kb_id: str,
    limit: int,
    timeout: float,
    snippet_chars: int,
) -> list[dict[str, str]]:
    """从知识库已索引分块中抽样。

    父子索引下，该接口返回的是子块集合中的分块，并带有 parent_chunk_id /
    parent_chunk_title 元数据；这比只看原始文件名更接近真实检索输入。
    """
    safe_kb_id = urllib.parse.quote(kb_id, safe="")
    root_url = f"{base_url.rstrip('/')}/v1/knowledge-bases/{safe_kb_id}/documents"
    first_url = f"{root_url}?limit=1&offset=0"
    first_page = get_json(first_url, api_key, timeout=timeout)
    total = int(first_page.get("total") or 0)
    if total <= 0:
        return []

    if total <= limit:
        url = f"{root_url}?limit={min(total, 200)}&offset=0"
        data = get_json(url, api_key, timeout=timeout)
        documents = data.get("documents") or []
    else:
        if limit == 1:
            offsets = [0]
        else:
            offsets = [round(i * (total - 1) / (limit - 1)) for i in range(limit)]
        documents = []
        seen_offsets: set[int] = set()
        for offset in offsets:
            if offset in seen_offsets:
                continue
            seen_offsets.add(offset)
            url = f"{root_url}?limit=1&offset={offset}"
            data = get_json(url, api_key, timeout=timeout)
            documents.extend(data.get("documents") or [])

    samples: list[dict[str, str]] = []
    for item in documents[:limit]:
        source = str(item.get("source") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        if not source or not snippet:
            continue
        samples.append(
            {
                "source": source,
                "source_name": Path(source).name,
                "book": str(item.get("book") or metadata.get("book") or "").strip(),
                "chunk_title": str(metadata.get("chunk_title") or "").strip(),
                "parent_chunk_title": str(
                    item.get("parent_chunk_title") or metadata.get("parent_chunk_title") or ""
                ).strip(),
                "parent_chunk_id": str(
                    item.get("parent_chunk_id") or metadata.get("parent_chunk_id") or ""
                ).strip(),
                "snippet": snippet[:snippet_chars],
            }
        )
    return samples


def build_index_prompt(chunk_samples: list[dict[str, str]], count: int) -> str:
    sample_text = []
    for idx, item in enumerate(chunk_samples, 1):
        title = item["parent_chunk_title"] or item["chunk_title"] or item["book"] or "(无标题)"
        sample_text.append(
            "\n".join(
                [
                    f"样本 {idx}:",
                    f"- source: {item['source_name']}",
                    f"- chunk_title: {item['chunk_title'] or '(无)'}",
                    f"- parent_chunk_title: {item['parent_chunk_title'] or '(无)'}",
                    f"- parent_chunk_id: {item['parent_chunk_id'] or '(无)'}",
                    f"- title: {title}",
                    f"- content: {item['snippet']}",
                ]
            )
        )
    chunks_text = "\n\n".join(sample_text) if sample_text else "(无索引分块样本)"
    return (
        "你是一个严格的 RAG 评测数据生成器。请基于下面这些已经进入 RAG 索引的分块内容，"
        f"生成 {count} 条可自动评测、适合 chunk 级定位的中文问答测试集。\n\n"
        "题型覆盖：在目标数量允许时，尽量覆盖定位类、事实类、流程/规则类、边界/排除类问题。\n\n"
        f"目标数量：{count} 条。\n"
        "要求：\n"
        "1) 每条样本必须对应一个最主要的 chunk，问题必须能从该 chunk 中直接回答。\n"
        "2) query 必须尽量是单句、单意图、可稳定评测的问题，不要开放式评论题。\n"
        "3) expected_keywords 必须来自分块原文，选择 2-5 个能验证答案的关键词、数值、代号或短语。\n"
        "4) expected_sources 必须使用样本里的 source 文件名，不能改写路径，不能写不存在的文件。\n"
        "5) expected_chunk_title 必须写 chunk 的标题或分块名称。\n"
        "6) expected_chunk_text 必须是能唯一识别该 chunk 的原文片段，长度控制在 1-3 句。\n"
        "7) reference_answer 必须严格基于 chunk 内容，不得加入未出现的常识、推测或跨 chunk 信息。\n"
        "8) 如果一个问题明显涉及多个 chunk，请跳过，不要强行拆成单 chunk。\n"
        "9) 优先生成能通过 chunk_title 或 parent_chunk_title 唯一定位的题。\n"
        "10) 避免使用“这个”“那个”“如何评价”这类过于模糊的问法。\n"
        "11) 避免生成只能靠背景知识回答的问题。\n"
        "12) 尽量覆盖事实型、流程型、限制条件、时间/阈值、责任人/代号、定位类等问题。\n"
        "13) 严格只输出 JSON 数组，不要解释，不要 Markdown，不要前后缀文字。\n"
        "14) 如果包含引用字段，请统一使用 source 字段表示来源文件名，使用 citation 字段表示可解析的引用文本，避免混用不同风格。\n\n"
        "输出格式：\n"
        '[{"id":"qa_001","query":"...","expected_keywords":["..."],"expected_sources":["..."],"expected_chunk_title":"...","expected_chunk_text":"...","reference_answer":"...","citation":"[1] source=... page=...","topic":"...","difficulty":"easy","version":"2026-05"}]\n\n'
        "已索引分块样本：\n"
        f"{chunks_text}\n"
    )


def parse_dataset(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("模型输出不是 JSON 数组")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx + 1} 项不是对象")
        query = str(item.get("query", "")).strip()
        if not query:
            raise ValueError(f"第 {idx + 1} 项缺少 query")
        expected_keywords = item.get("expected_keywords", [])
        expected_sources = item.get("expected_sources", [])
        if not isinstance(expected_keywords, list):
            expected_keywords = []
        if not isinstance(expected_sources, list):
            expected_sources = []
        normalized.append(
            {
                "id": str(item.get("id", f"qa_{idx + 1:03d}")).strip() or f"qa_{idx + 1:03d}",
                "query": query,
                "expected_keywords": [str(x).strip() for x in expected_keywords if str(x).strip()],
                "expected_sources": [str(x).strip() for x in expected_sources if str(x).strip()],
                "expected_chunk_title": str(item.get("expected_chunk_title", "")).strip(),
                "expected_chunk_text": str(item.get("expected_chunk_text", "")).strip(),
                "reference_answer": str(item.get("reference_answer", "")).strip(),
                "topic": str(item.get("topic", "")).strip(),
                "difficulty": str(item.get("difficulty", "medium")).strip(),
                "version": str(item.get("version", "2026-05")).strip(),
            }
        )
    return normalized


def main() -> int:
    args = parse_args()
    if not args.model.strip():
        raise ValueError("请通过 --model 或环境变量 LLM_MODEL 指定模型")

    if args.kb_id.strip():
        chunk_samples = list_indexed_chunks(
            base_url=args.rag_base_url,
            api_key=args.rag_api_key,
            kb_id=args.kb_id.strip(),
            limit=args.sample_chunks,
            timeout=args.timeout,
            snippet_chars=args.snippet_chars,
        )
        if not chunk_samples:
            raise ValueError(f"知识库 {args.kb_id!r} 没有可抽样的已索引分块")
        prompt = build_index_prompt(chunk_samples, args.count)
    else:
        if not args.source_dir.strip():
            raise ValueError("请指定 --source-dir，或使用 --kb-id 从已索引知识库抽样")
        source_dir = Path(args.source_dir)
        if not source_dir.exists():
            raise FileNotFoundError(f"source_dir 不存在: {source_dir}")
        if not source_dir.is_dir():
            raise NotADirectoryError(f"source_dir 不是目录: {source_dir}")
        file_samples = list_candidate_files(source_dir, args.sample_files)
        prompt = build_prompt(file_samples, args.count)

    raw = invoke_llm(
        prompt=prompt,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        provider=args.provider,
        max_output_tokens=args.max_output_tokens,
    )
    dataset = parse_dataset(raw)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"已生成评测集: {output_path}")
    print(f"样本数: {len(dataset)}")
    print("下一步可直接运行:")
    print(f"python scripts/benchmark_rag.py --test-set {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

