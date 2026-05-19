"""Utilities for marking and validating desensitized knowledge-base sources."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DESENSITIZED_MARKER_FILENAME = ".rag_desensitized"


class DesensitizationRequiredError(ValueError):
    """Raised when an index source is missing the desensitization marker."""


def require_desensitized_source_enabled(default: bool = False) -> bool:
    """Return whether indexing should require a desensitization marker."""
    value = os.getenv("RAG_REQUIRE_DESENSITIZED_SOURCE")
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def desensitized_marker_path(source_dir: str | Path) -> Path:
    return Path(source_dir).resolve() / DESENSITIZED_MARKER_FILENAME


def has_desensitized_marker(source_dir: str | Path) -> bool:
    return desensitized_marker_path(source_dir).is_file()


def validate_desensitized_source_dir(source_dir: str | Path) -> None:
    """Require a source directory to have been produced by the desensitizer."""
    source_path = Path(source_dir).resolve()
    if has_desensitized_marker(source_path):
        return
    marker = desensitized_marker_path(source_path)
    raise DesensitizationRequiredError(
        "索引源目录缺少脱敏标记，已拒绝索引。"
        f"请先运行 scripts/desensitize.py 输出到该目录，或确认风险后设置 "
        f"RAG_REQUIRE_DESENSITIZED_SOURCE=false。缺少标记: {marker}"
    )


def write_desensitized_marker(
    output_dir: str | Path,
    *,
    mode: str,
    content_field: str,
    files_processed: int,
    jsonl_content_only: bool = False,
    jsonl_preserve_fields: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a marker file after all files in an output directory are desensitized."""
    marker = desensitized_marker_path(output_dir)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "desensitized_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "jsonl_content_field": content_field,
        "jsonl_content_only": jsonl_content_only,
        "jsonl_preserve_fields": jsonl_preserve_fields or [],
        "files_processed": files_processed,
    }
    if extra:
        payload.update(extra)
    marker.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return marker
