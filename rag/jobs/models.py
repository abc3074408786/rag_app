"""Data models for indexing jobs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal


JobStatus = Literal["queued", "running", "succeeded", "failed"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class IndexJobRecord:
    job_id: str
    source_dir: str
    mode: str
    recreate: bool
    enable_llm_extraction: bool | None
    status: JobStatus
    submitted_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    worker_id: str | None = None


def record_to_view(record: IndexJobRecord) -> dict[str, Any]:
    return {
        "job_id": record.job_id,
        "source_dir": record.source_dir,
        "mode": record.mode,
        "recreate": record.recreate,
        "enable_llm_extraction": record.enable_llm_extraction,
        "status": record.status,
        "submitted_at": record.submitted_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "result": record.result,
        "error": record.error,
    }
