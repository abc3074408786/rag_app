from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from rag.desensitization import require_desensitized_source_enabled

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    def load_dotenv(*args, **kwargs) -> bool:
        """在未安装 python-dotenv 时退化为空操作。"""
        return False


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class ApiSettings:
    host: str
    port: int
    global_api_keys: list[str]
    audit_log_dir: Path
    qa_snippet_chars: int
    job_backend: str
    job_db_path: Path
    job_postgres_dsn: str | None
    job_embedded_worker: bool
    job_queue_backend: str
    job_queue_redis_url: str | None
    job_queue_redis_list_name: str
    job_poll_interval: float
    require_desensitized_source: bool


def load_api_settings() -> ApiSettings:
    load_dotenv()  # 从 .env 文件加载环境变量

    explicit_single_key = os.getenv("RAG_API_KEY", "").strip()
    configured_key_list = _split_csv(os.getenv("RAG_API_KEYS", ""))
    keys = configured_key_list.copy()

    if explicit_single_key:
        keys.append(explicit_single_key)
    if not keys:
        keys = ["dev-local-key"]

    job_backend = os.getenv("RAG_JOB_BACKEND", "sqlite").strip().lower() or "sqlite"
    if job_backend not in {"sqlite", "memory", "postgres"}:
        raise ValueError("RAG_JOB_BACKEND must be one of 'sqlite', 'memory', or 'postgres'")

    job_embedded_worker = _env_bool("RAG_JOB_EMBEDDED_WORKER", True)
    if job_backend == "memory" and not job_embedded_worker:
        raise ValueError("RAG_JOB_BACKEND=memory requires RAG_JOB_EMBEDDED_WORKER=true")

    job_postgres_dsn = os.getenv("RAG_JOB_POSTGRES_DSN", "").strip() or None
    if job_backend == "postgres" and not job_postgres_dsn:
        raise ValueError("RAG_JOB_POSTGRES_DSN is required when RAG_JOB_BACKEND=postgres")

    job_queue_backend = os.getenv("RAG_JOB_QUEUE_BACKEND", "polling").strip().lower() or "polling"
    if job_queue_backend not in {"polling", "redis"}:
        raise ValueError("RAG_JOB_QUEUE_BACKEND must be either 'polling' or 'redis'")

    job_queue_redis_url = os.getenv("RAG_JOB_QUEUE_REDIS_URL", "").strip() or None
    if job_queue_backend == "redis" and not job_queue_redis_url:
        raise ValueError("RAG_JOB_QUEUE_REDIS_URL is required when RAG_JOB_QUEUE_BACKEND=redis")

    return ApiSettings(
        host=os.getenv("RAG_API_HOST", "0.0.0.0"),
        port=_env_int("RAG_API_PORT", 8000),
        global_api_keys=keys,
        audit_log_dir=Path(os.getenv("AUDIT_LOG_DIR", "./storage/audit")).resolve(),
        qa_snippet_chars=max(120, _env_int("QA_SNIPPET_CHARS", 600)),
        job_backend=job_backend,
        job_db_path=Path(os.getenv("RAG_JOB_DB_PATH", "./storage/jobs.sqlite3")).resolve(),
        job_postgres_dsn=job_postgres_dsn,
        job_embedded_worker=job_embedded_worker,
        job_queue_backend=job_queue_backend,
        job_queue_redis_url=job_queue_redis_url,
        job_queue_redis_list_name=os.getenv("RAG_JOB_QUEUE_REDIS_LIST_NAME", "rag:index-jobs"),
        job_poll_interval=max(0.1, _env_float("RAG_JOB_POLL_INTERVAL", 0.5)),
        require_desensitized_source=require_desensitized_source_enabled(default=False),
    )
