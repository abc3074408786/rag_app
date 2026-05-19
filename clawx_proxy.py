"""Clawx → vLLM 兼容性代理。

该代理解决 Clawx 默认发出的请求与当前 vLLM 服务端不兼容的问题：

- 将 `developer` 角色消息改写为 `system`
- 去掉 tool-calling 相关字段（除非上游明确配置支持）
- 剥离 model id 中的 `vllm/` 前缀
- 将 `max_completion_tokens` 映射为 `max_tokens`
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
import uuid
from typing import Any, Iterable

import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


LOGGER = logging.getLogger("clawx_proxy")
logging.basicConfig(
    level=os.getenv("CLAWX_PROXY_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

TARGET_BASE_URL = os.getenv("CLAWX_PROXY_TARGET_BASE_URL", "http://vllm-llm:8000").rstrip("/")
LISTEN_HOST = os.getenv("CLAWX_PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.getenv("CLAWX_PROXY_PORT", "18010"))
REQUEST_TIMEOUT = float(os.getenv("CLAWX_PROXY_TIMEOUT_SECONDS", "600"))
UPSTREAM_API_KEY = os.getenv("CLAWX_PROXY_UPSTREAM_API_KEY", "").strip()
MAX_OUTPUT_TOKENS = int(os.getenv("CLAWX_PROXY_MAX_OUTPUT_TOKENS", "2048"))
MAX_CHAT_OUTPUT_TOKENS = int(os.getenv("CLAWX_PROXY_MAX_CHAT_OUTPUT_TOKENS", "2048"))
MAX_CHAT_INPUT_CHARS = int(os.getenv("CLAWX_PROXY_MAX_CHAT_INPUT_CHARS", "160000"))
MAX_CHAT_MESSAGES = int(os.getenv("CLAWX_PROXY_MAX_CHAT_MESSAGES", "64"))
MAX_SINGLE_MESSAGE_CHARS = int(os.getenv("CLAWX_PROXY_MAX_SINGLE_MESSAGE_CHARS", "80000"))
MAX_TOOL_DESCRIPTION_CHARS = int(os.getenv("CLAWX_PROXY_MAX_TOOL_DESCRIPTION_CHARS", "160"))
MAX_CHAT_TOOLS = int(os.getenv("CLAWX_PROXY_MAX_CHAT_TOOLS", "8"))
TOOL_ALLOWLIST = {
    item.strip()
    for item in os.getenv("CLAWX_PROXY_TOOL_ALLOWLIST", "exec").split(",")
    if item.strip()
}
EMERGENCY_CHAT_OUTPUT_TOKENS = int(os.getenv("CLAWX_PROXY_EMERGENCY_CHAT_OUTPUT_TOKENS", "256"))
EMERGENCY_CHAT_MESSAGES = int(os.getenv("CLAWX_PROXY_EMERGENCY_CHAT_MESSAGES", "8"))
EMERGENCY_SINGLE_MESSAGE_CHARS = int(os.getenv("CLAWX_PROXY_EMERGENCY_SINGLE_MESSAGE_CHARS", "12000"))
DISABLE_THINKING = os.getenv("CLAWX_PROXY_DISABLE_THINKING", "true").strip().lower() in {"1", "true", "yes", "y", "on"}
RESPONSES_VIA_CHAT = os.getenv("CLAWX_PROXY_RESPONSES_VIA_CHAT", "true").strip().lower() in {"1", "true", "yes", "y", "on"}

DROP_TOP_LEVEL_FIELDS = {
    "parallel_tool_calls",
}

DROP_MESSAGE_FIELDS_BY_ROLE = {
}

DROP_MESSAGE_ROLES = {"function"}

SESSION = requests.Session()
app = FastAPI(title="Clawx Compatibility Proxy", version="1.0.0")


def _sanitize_messages(messages: list[Any]) -> tuple[list[Any], list[str]]:
    sanitized: list[Any] = []
    changes: list[str] = []

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            sanitized.append(message)
            continue

        item = copy.deepcopy(message)
        role = item.get("role")

        if role == "developer":
            item["role"] = "system"
            changes.append(f"messages[{index}].role developer->system")
            role = "system"

        if role in DROP_MESSAGE_ROLES:
            changes.append(f"messages[{index}] dropped unsupported role={role}")
            continue

        for field in DROP_MESSAGE_FIELDS_BY_ROLE.get(role, set()):
            if field in item:
                item.pop(field, None)
                changes.append(f"messages[{index}].{field} removed")

        if role == "assistant" and item.get("content") is None:
            item["content"] = ""
            changes.append(f"messages[{index}].content null->empty-string")

        if role == "assistant" and not _message_has_visible_content(item):
            changes.append(f"messages[{index}] dropped empty assistant message")
            continue

        sanitized.append(item)

    return sanitized, changes


def _extract_text_length(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, str):
                total += len(part)
            elif isinstance(part, dict):
                total += len(str(part.get("text", "")))
        return total
    if isinstance(content, dict):
        return len(str(content.get("text", "")))
    return len(str(content))


def _message_has_visible_content(message: dict[str, Any]) -> bool:
    return _extract_text_length(message.get("content")) > 0 or bool(message.get("tool_calls"))


def _message_text_length(message: Any) -> int:
    if not isinstance(message, dict):
        return len(str(message))
    return _extract_text_length(message.get("content"))


def _truncate_text_middle(text: str, limit: int) -> str:
    if len(text) <= limit or limit < 32:
        return text[:limit]
    keep_each_side = max((limit - 32) // 2, 1)
    return f"{text[:keep_each_side]}\n...[truncated]...\n{text[-keep_each_side:]}"


def _truncate_message_content(message: Any) -> tuple[Any, list[str]]:
    if not isinstance(message, dict):
        return message, []

    item = copy.deepcopy(message)
    changes: list[str] = []
    content = item.get("content")

    if isinstance(content, str) and len(content) > MAX_SINGLE_MESSAGE_CHARS:
        item["content"] = _truncate_text_middle(content, MAX_SINGLE_MESSAGE_CHARS)
        changes.append("message content truncated")
    elif isinstance(content, list):
        updated_parts: list[Any] = []
        changed = False
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and len(part["text"]) > MAX_SINGLE_MESSAGE_CHARS:
                part_copy = copy.deepcopy(part)
                part_copy["text"] = _truncate_text_middle(part["text"], MAX_SINGLE_MESSAGE_CHARS)
                updated_parts.append(part_copy)
                changed = True
            else:
                updated_parts.append(part)
        if changed:
            item["content"] = updated_parts
            changes.append("message content truncated")

    return item, changes


def _trim_chat_messages(messages: list[Any]) -> tuple[list[Any], list[str]]:
    if not messages:
        return messages, []

    changes: list[str] = []
    normalized: list[Any] = []
    for message in messages:
        truncated_message, truncate_changes = _truncate_message_content(message)
        normalized.append(truncated_message)
        changes.extend(truncate_changes)

    normalized = [message for message in normalized if not (isinstance(message, dict) and message.get("role") == "assistant" and not _message_has_visible_content(message))]

    system_prefix: list[Any] = []
    remaining = normalized
    if normalized and isinstance(normalized[0], dict) and normalized[0].get("role") == "system":
        system_prefix = [normalized[0]]
        remaining = normalized[1:]

    if len(remaining) > MAX_CHAT_MESSAGES:
        changes.append(f"trimmed chat history from {len(remaining)} to last {MAX_CHAT_MESSAGES} non-system messages")
        remaining = remaining[-MAX_CHAT_MESSAGES:]

    kept_reversed: list[Any] = []
    running_chars = sum(_message_text_length(item) for item in system_prefix)
    for message in reversed(remaining):
        message_chars = _message_text_length(message)
        if kept_reversed and running_chars + message_chars > MAX_CHAT_INPUT_CHARS:
            continue
        kept_reversed.append(message)
        running_chars += message_chars

    if kept_reversed:
        remaining = list(reversed(kept_reversed))

    trimmed = system_prefix + remaining
    if len(trimmed) < len(normalized):
        changes.append(f"trimmed message chars to about {running_chars}")

    if len(trimmed) >= 2 and isinstance(trimmed[1], dict) and trimmed[1].get("role") == "assistant":
        for index in range(2, len(trimmed)):
            candidate = trimmed[index]
            if isinstance(candidate, dict) and candidate.get("role") == "user":
                trimmed = system_prefix + trimmed[index:]
                changes.append("dropped leading assistant-only history without preceding user turn")
                break

    return trimmed, changes


def _compact_schema_descriptions(value: Any) -> tuple[Any, bool]:
    if isinstance(value, dict):
        changed = False
        compacted: dict[str, Any] = {}
        for key, item in value.items():
            if key == "description" and isinstance(item, str) and len(item) > MAX_TOOL_DESCRIPTION_CHARS:
                compacted[key] = _truncate_text_middle(item, MAX_TOOL_DESCRIPTION_CHARS)
                changed = True
                continue
            child, child_changed = _compact_schema_descriptions(item)
            compacted[key] = child
            changed = changed or child_changed
        return compacted, changed
    if isinstance(value, list):
        changed = False
        compacted_list: list[Any] = []
        for item in value:
            child, child_changed = _compact_schema_descriptions(item)
            compacted_list.append(child)
            changed = changed or child_changed
        return compacted_list, changed
    return value, False


def _tool_name(tool: Any) -> str | None:
    if not isinstance(tool, dict):
        return None
    function = tool.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]
    if isinstance(tool.get("name"), str):
        return tool["name"]
    return None


def _compact_tools(tools: Any) -> tuple[Any, list[str]]:
    if not isinstance(tools, list):
        return tools, []

    changes: list[str] = []
    selected_tools = tools
    if TOOL_ALLOWLIST:
        allowlisted = [tool for tool in tools if (_tool_name(tool) or "") in TOOL_ALLOWLIST]
        if allowlisted:
            selected_tools = allowlisted
            changes.append(
                f"tools filtered from {len(tools)} to {len(selected_tools)} by allowlist={','.join(sorted(TOOL_ALLOWLIST))}"
            )

    if len(selected_tools) > MAX_CHAT_TOOLS:
        selected_tools = selected_tools[:MAX_CHAT_TOOLS]
        changes.append(f"tools limited to first {MAX_CHAT_TOOLS}")

    compacted_tools: list[Any] = []
    for index, tool in enumerate(selected_tools):
        if not isinstance(tool, dict):
            compacted_tools.append(tool)
            continue

        compacted, changed = _compact_schema_descriptions(tool)
        compacted_tools.append(compacted)
        if changed:
            changes.append(f"tools[{index}] descriptions compacted")

    return compacted_tools, changes


def _ensure_user_query(messages: list[Any]) -> tuple[list[Any], list[str]]:
    if any(isinstance(message, dict) and message.get("role") == "user" for message in messages):
        return messages, []

    fallback = {
        "role": "user",
        "content": "Continue the task using the available recent context.",
    }
    return messages + [fallback], ["inserted fallback user query"]


def _emergency_truncate_message(message: Any) -> Any:
    if not isinstance(message, dict):
        return message
    item = copy.deepcopy(message)
    content = item.get("content")
    if isinstance(content, str) and len(content) > EMERGENCY_SINGLE_MESSAGE_CHARS:
        item["content"] = _truncate_text_middle(content, EMERGENCY_SINGLE_MESSAGE_CHARS)
    elif isinstance(content, list):
        updated_parts: list[Any] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and len(part["text"]) > EMERGENCY_SINGLE_MESSAGE_CHARS:
                part_copy = copy.deepcopy(part)
                part_copy["text"] = _truncate_text_middle(part["text"], EMERGENCY_SINGLE_MESSAGE_CHARS)
                updated_parts.append(part_copy)
            else:
                updated_parts.append(part)
        item["content"] = updated_parts
    return item


def _emergency_shrink_chat_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    shrunk = copy.deepcopy(payload)
    changes = [
        f"emergency max_tokens={EMERGENCY_CHAT_OUTPUT_TOKENS}",
        f"emergency messages={EMERGENCY_CHAT_MESSAGES}",
        f"emergency single_message_chars={EMERGENCY_SINGLE_MESSAGE_CHARS}",
    ]
    shrunk["max_tokens"] = EMERGENCY_CHAT_OUTPUT_TOKENS

    messages = shrunk.get("messages")
    if isinstance(messages, list):
        system_prefix: list[Any] = []
        remaining = messages
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
            system_prefix = [_emergency_truncate_message(messages[0])]
            remaining = messages[1:]
        remaining = [_emergency_truncate_message(message) for message in remaining[-EMERGENCY_CHAT_MESSAGES:]]
        shrunk_messages, user_changes = _ensure_user_query(system_prefix + remaining)
        shrunk["messages"] = shrunk_messages
        changes.extend(user_changes)

    if "tools" in shrunk:
        shrunk["tools"], tool_changes = _compact_tools(shrunk["tools"])
        changes.extend(tool_changes)

    message_chars, tool_chars, total_chars = _payload_text_chars(shrunk)
    changes.append(
        f"emergency payload budget messages_chars={message_chars} tools_chars={tool_chars} total_chars={total_chars}"
    )
    return shrunk, changes


def _is_context_length_error(response: requests.Response) -> bool:
    if response.status_code != 400:
        return False
    body = response.text[:4000].lower()
    return "maximum context length" in body or "please reduce the length of the input prompt" in body


def _payload_text_chars(payload: dict[str, Any]) -> tuple[int, int, int]:
    messages = payload.get("messages")
    message_chars = 0
    if isinstance(messages, list):
        message_chars = sum(_message_text_length(message) for message in messages)

    tools = payload.get("tools")
    tool_chars = 0
    if tools is not None:
        tool_chars = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))

    return message_chars, tool_chars, message_chars + tool_chars


def sanitize_chat_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    sanitized = copy.deepcopy(payload)
    changes: list[str] = []

    model = sanitized.get("model")
    if isinstance(model, str) and model.startswith("vllm/"):
        sanitized["model"] = model.split("/", 1)[1]
        changes.append("model stripped vllm/ prefix")

    if "max_completion_tokens" in sanitized:
        if "max_tokens" not in sanitized:
            sanitized["max_tokens"] = sanitized["max_completion_tokens"]
            changes.append("max_completion_tokens mapped to max_tokens")
        sanitized.pop("max_completion_tokens", None)

    if "max_tokens" in sanitized:
        try:
            current = int(sanitized["max_tokens"])
            if current > MAX_CHAT_OUTPUT_TOKENS:
                sanitized["max_tokens"] = MAX_CHAT_OUTPUT_TOKENS
                changes.append(f"max_tokens capped to {MAX_CHAT_OUTPUT_TOKENS}")
        except (TypeError, ValueError):
            sanitized["max_tokens"] = MAX_CHAT_OUTPUT_TOKENS
            changes.append(f"max_tokens normalized to {MAX_CHAT_OUTPUT_TOKENS}")
    else:
        sanitized["max_tokens"] = MAX_CHAT_OUTPUT_TOKENS
        changes.append(f"max_tokens defaulted to {MAX_CHAT_OUTPUT_TOKENS}")

    for field in DROP_TOP_LEVEL_FIELDS:
        if field in sanitized:
            sanitized.pop(field, None)
            changes.append(f"{field} removed")

    if DISABLE_THINKING:
        chat_template_kwargs = dict(sanitized.get("chat_template_kwargs") or {})
        if chat_template_kwargs.get("enable_thinking") is not False:
            chat_template_kwargs["enable_thinking"] = False
            sanitized["chat_template_kwargs"] = chat_template_kwargs
            changes.append("thinking disabled")

    messages = sanitized.get("messages")
    if isinstance(messages, list):
        sanitized["messages"], message_changes = _sanitize_messages(messages)
        changes.extend(message_changes)
        sanitized["messages"], trim_changes = _trim_chat_messages(sanitized["messages"])
        changes.extend(trim_changes)
        sanitized["messages"], user_changes = _ensure_user_query(sanitized["messages"])
        changes.extend(user_changes)

    if "tools" in sanitized:
        sanitized["tools"], tool_changes = _compact_tools(sanitized["tools"])
        changes.extend(tool_changes)
        if not sanitized["tools"]:
            sanitized.pop("tools", None)
            sanitized.pop("tool_choice", None)
            changes.append("empty tools removed")

    tool_choice = sanitized.get("tool_choice")
    if isinstance(tool_choice, dict):
        selected_tool_names = {
            name for name in (_tool_name(tool) for tool in sanitized.get("tools") or []) if name
        }
        choice_function = tool_choice.get("function")
        choice_name = choice_function.get("name") if isinstance(choice_function, dict) else None
        if choice_name and choice_name not in selected_tool_names:
            sanitized["tool_choice"] = "auto"
            changes.append("tool_choice reset to auto after tool filtering")

    message_chars, tool_chars, total_chars = _payload_text_chars(sanitized)
    changes.append(
        f"payload budget messages_chars={message_chars} tools_chars={tool_chars} total_chars={total_chars} max_tokens={sanitized.get('max_tokens')}"
    )

    return sanitized, changes


def _sanitize_responses_items(items: list[Any]) -> tuple[list[Any], list[str]]:
    sanitized: list[Any] = []
    changes: list[str] = []

    for index, item in enumerate(items):
        if not isinstance(item, dict):
            sanitized.append(item)
            continue

        candidate = copy.deepcopy(item)
        role = candidate.get("role")
        item_type = candidate.get("type")

        if role == "developer":
            candidate["role"] = "system"
            changes.append(f"input[{index}].role developer->system")
            role = "system"

        if role in DROP_MESSAGE_ROLES or item_type in {"function_call", "function_call_output"}:
            changes.append(f"input[{index}] dropped unsupported role/type")
            continue

        if role == "assistant" and candidate.get("content") is None:
            candidate["content"] = ""
            changes.append(f"input[{index}].content null->empty-string")

        sanitized.append(candidate)

    return sanitized, changes


def sanitize_responses_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    sanitized = copy.deepcopy(payload)
    changes: list[str] = []

    model = sanitized.get("model")
    if isinstance(model, str) and model.startswith("vllm/"):
        sanitized["model"] = model.split("/", 1)[1]
        changes.append("model stripped vllm/ prefix")

    if "max_output_tokens" in sanitized:
        try:
            current = int(sanitized["max_output_tokens"])
            if current > MAX_OUTPUT_TOKENS:
                sanitized["max_output_tokens"] = MAX_OUTPUT_TOKENS
                changes.append(f"max_output_tokens capped to {MAX_OUTPUT_TOKENS}")
        except (TypeError, ValueError):
            sanitized["max_output_tokens"] = MAX_OUTPUT_TOKENS
            changes.append(f"max_output_tokens normalized to {MAX_OUTPUT_TOKENS}")
    elif "max_completion_tokens" in sanitized:
        try:
            current = int(sanitized["max_completion_tokens"])
            sanitized["max_output_tokens"] = min(current, MAX_OUTPUT_TOKENS)
        except (TypeError, ValueError):
            sanitized["max_output_tokens"] = MAX_OUTPUT_TOKENS
        changes.append("max_completion_tokens mapped to max_output_tokens")

    for field in DROP_TOP_LEVEL_FIELDS:
        if field in sanitized:
            sanitized.pop(field, None)
            changes.append(f"{field} removed")

    if DISABLE_THINKING:
        chat_template_kwargs = dict(sanitized.get("chat_template_kwargs") or {})
        if chat_template_kwargs.get("enable_thinking") is not False:
            chat_template_kwargs["enable_thinking"] = False
            sanitized["chat_template_kwargs"] = chat_template_kwargs
            changes.append("thinking disabled")

    input_items = sanitized.get("input")
    if isinstance(input_items, list):
        sanitized["input"], item_changes = _sanitize_responses_items(input_items)
        changes.extend(item_changes)

    return sanitized, changes


def _normalize_responses_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if text is None:
                    text = part.get("content")
                if text is not None:
                    parts.append(str(text))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        text = content.get("text")
        if text is None:
            text = content.get("content")
        return "" if text is None else str(text)
    return str(content)


def responses_payload_to_chat_payload(payload: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, str]] = []

    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    input_items = payload.get("input")
    if isinstance(input_items, str):
        messages.append({"role": "user", "content": input_items})
    elif isinstance(input_items, list):
        for item in input_items:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            role = item.get("role") or "user"
            if role == "developer":
                role = "system"
            if role in DROP_MESSAGE_ROLES:
                continue
            content = _normalize_responses_content(item.get("content"))
            if content:
                messages.append({"role": str(role), "content": content})

    if not messages:
        messages.append({"role": "user", "content": ""})

    chat_payload: dict[str, Any] = {
        "model": payload.get("model"),
        "messages": messages,
    }
    if "max_output_tokens" in payload:
        chat_payload["max_tokens"] = payload["max_output_tokens"]
    elif "max_completion_tokens" in payload:
        chat_payload["max_tokens"] = payload["max_completion_tokens"]
    for field in ("temperature", "top_p", "stream", "tools", "tool_choice", "parallel_tool_calls"):
        if field in payload:
            chat_payload[field] = payload[field]
    return chat_payload


def chat_response_to_responses_payload(chat_json: dict[str, Any], *, requested_model: Any) -> dict[str, Any]:
    choice = (chat_json.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if content is None:
        content = ""

    response_id = f"resp_{uuid.uuid4().hex[:16]}"
    created_at = int(chat_json.get("created") or time.time())
    output_item = {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": str(content), "annotations": []}],
    }
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "model": chat_json.get("model") or requested_model,
        "output": [output_item],
        "output_text": str(content),
        "parallel_tool_calls": True,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "usage": chat_json.get("usage"),
    }


def stream_responses_payload(response_payload: dict[str, Any]):
    output_item = (response_payload.get("output") or [{}])[0]
    content_part = (output_item.get("content") or [{}])[0]
    text = str(content_part.get("text") or response_payload.get("output_text") or "")
    item_id = output_item.get("id") or f"msg_{uuid.uuid4().hex[:16]}"

    events = [
        ("response.created", {**response_payload, "status": "in_progress", "output": []}),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**output_item, "id": item_id, "content": []},
            },
        ),
        (
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            },
        ),
        (
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": text,
            },
        ),
        (
            "response.content_part.done",
            {
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": text, "annotations": []},
            },
        ),
        ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": output_item}),
        ("response.completed", response_payload),
    ]

    for event_name, event_payload in events:
        yield f"event: {event_name}\n"
        yield f"data: {json.dumps(event_payload, ensure_ascii=False)}\n\n"


def build_upstream_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    excluded = {"host", "content-length", "connection"}
    upstream_headers: dict[str, str] = {}
    has_authorization = False
    for name, value in headers:
        if name.lower() in excluded:
            continue
        if name.lower() == "authorization":
            has_authorization = True
        upstream_headers[name] = value
    if UPSTREAM_API_KEY and not has_authorization:
        upstream_headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    return upstream_headers


def build_downstream_headers(headers: requests.structures.CaseInsensitiveDict[str]) -> dict[str, str]:
    excluded = {"content-length", "transfer-encoding", "connection", "content-encoding"}
    return {name: value for name, value in headers.items() if name.lower() not in excluded}


def stream_response_chunks(response: requests.Response):
    try:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                yield chunk
    finally:
        response.close()


@app.get("/health")
def health() -> dict[str, str]:
    try:
        response = SESSION.get(f"{TARGET_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        return {"status": "ok", "target": TARGET_BASE_URL}
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"Upstream unavailable: {exc}") from exc


@app.get("/v1/models")
@app.get("/models")
def list_models(request: Request):
    upstream = SESSION.get(
        f"{TARGET_BASE_URL}/v1/models",
        headers=build_upstream_headers(request.headers.items()),
        params=request.query_params,
        timeout=REQUEST_TIMEOUT,
    )
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers=build_downstream_headers(upstream.headers),
    )


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    try:
        payload = await request.json()
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    sanitized_payload, changes = sanitize_chat_payload(payload)
    if changes:
        LOGGER.info("Sanitized Clawx payload: %s", "; ".join(changes))

    headers = build_upstream_headers(request.headers.items())
    content_type = headers.get("Content-Type", headers.get("content-type", "application/json"))

    try:
        upstream = SESSION.post(
            f"{TARGET_BASE_URL}/v1/chat/completions",
            headers=headers,
            json=sanitized_payload,
            timeout=REQUEST_TIMEOUT,
            stream=sanitized_payload.get("stream") is True,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}") from exc

    if _is_context_length_error(upstream):
        upstream.close()
        retry_payload, retry_changes = _emergency_shrink_chat_payload(sanitized_payload)
        LOGGER.warning("Retrying Clawx payload after context error: %s", "; ".join(retry_changes))
        try:
            upstream = SESSION.post(
                f"{TARGET_BASE_URL}/v1/chat/completions",
                headers=headers,
                json=retry_payload,
                timeout=REQUEST_TIMEOUT,
                stream=retry_payload.get("stream") is True,
            )
        except requests.RequestException as exc:
            raise HTTPException(status_code=502, detail=f"Upstream retry failed: {exc}") from exc

    if "text/event-stream" in upstream.headers.get("content-type", ""):
        return StreamingResponse(
            stream_response_chunks(upstream),
            status_code=upstream.status_code,
            media_type="text/event-stream",
            headers=build_downstream_headers(upstream.headers),
        )

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=content_type if upstream.headers.get("content-type") is None else upstream.headers.get("content-type"),
        headers=build_downstream_headers(upstream.headers),
    )


@app.post("/v1/responses")
@app.post("/responses")
async def responses(request: Request):
    try:
        payload = await request.json()
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    if RESPONSES_VIA_CHAT:
        chat_payload = responses_payload_to_chat_payload(payload)
        requested_stream = chat_payload.pop("stream", False) is True
        sanitized_payload, changes = sanitize_chat_payload(chat_payload)
        if changes:
            LOGGER.info("Translated Clawx responses payload via chat: %s", "; ".join(changes))

        headers = build_upstream_headers(request.headers.items())
        try:
            upstream = SESSION.post(
                f"{TARGET_BASE_URL}/v1/chat/completions",
                headers=headers,
                json=sanitized_payload,
                timeout=REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}") from exc

        if _is_context_length_error(upstream):
            upstream.close()
            retry_payload, retry_changes = _emergency_shrink_chat_payload(sanitized_payload)
            LOGGER.warning("Retrying Clawx responses payload after context error: %s", "; ".join(retry_changes))
            try:
                upstream = SESSION.post(
                    f"{TARGET_BASE_URL}/v1/chat/completions",
                    headers=headers,
                    json=retry_payload,
                    timeout=REQUEST_TIMEOUT,
                )
            except requests.RequestException as exc:
                raise HTTPException(status_code=502, detail=f"Upstream retry failed: {exc}") from exc

        if upstream.status_code >= 400:
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type"),
                headers=build_downstream_headers(upstream.headers),
            )

        try:
            chat_json = upstream.json()
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=f"Invalid upstream JSON response: {exc}") from exc

        response_payload = chat_response_to_responses_payload(chat_json, requested_model=payload.get("model"))
        if requested_stream:
            return StreamingResponse(
                stream_responses_payload(response_payload),
                status_code=upstream.status_code,
                media_type="text/event-stream",
            )

        return JSONResponse(content=response_payload, status_code=upstream.status_code)

    sanitized_payload, changes = sanitize_responses_payload(payload)
    if changes:
        LOGGER.info("Sanitized Clawx responses payload: %s", "; ".join(changes))

    headers = build_upstream_headers(request.headers.items())

    try:
        upstream = SESSION.post(
            f"{TARGET_BASE_URL}/v1/responses",
            headers=headers,
            json=sanitized_payload,
            timeout=REQUEST_TIMEOUT,
            stream=sanitized_payload.get("stream") is True,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}") from exc

    if "text/event-stream" in upstream.headers.get("content-type", ""):
        return StreamingResponse(
            stream_response_chunks(upstream),
            status_code=upstream.status_code,
            media_type="text/event-stream",
            headers=build_downstream_headers(upstream.headers),
        )

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers=build_downstream_headers(upstream.headers),
    )


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def pass_through(path: str, request: Request):
    upstream_url = f"{TARGET_BASE_URL}/{path}"
    body = await request.body()

    try:
        upstream = SESSION.request(
            method=request.method,
            url=upstream_url,
            headers=build_upstream_headers(request.headers.items()),
            params=request.query_params,
            data=body,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}") from exc

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
        headers=build_downstream_headers(upstream.headers),
    )


if __name__ == "__main__":
    uvicorn.run(app, host=LISTEN_HOST, port=LISTEN_PORT)
