from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from rag.jobs.models import IndexJobRecord, now_iso


SELECT_JOB_COLUMNS = """
    job_id,
    source_dir,
    mode,
    recreate,
    enable_llm_extraction,
    status,
    submitted_at,
    started_at,
    finished_at,
    result_json,
    error,
    worker_id
"""


class JobStore(ABC):
    @abstractmethod
    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        raise NotImplementedError

    @abstractmethod
    def get(self, job_id: str) -> IndexJobRecord | None:
        raise NotImplementedError

    @abstractmethod
    def delete(self, job_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def claim_next(self, worker_id: str) -> IndexJobRecord | None:
        raise NotImplementedError

    @abstractmethod
    def mark_succeeded(self, job_id: str, result: dict[str, object]) -> IndexJobRecord | None:
        raise NotImplementedError

    @abstractmethod
    def mark_failed(self, job_id: str, error: str) -> IndexJobRecord | None:
        raise NotImplementedError

    @abstractmethod
    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        raise NotImplementedError

    @abstractmethod
    def healthcheck(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        return None


class InMemoryJobStore(JobStore):
    def __init__(self) -> None:
        self._jobs: dict[str, IndexJobRecord] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        record = _new_record(
            source_dir=source_dir,
            mode=mode,
            recreate=recreate,
            enable_llm_extraction=enable_llm_extraction,
        )
        with self._lock:
            self._jobs[record.job_id] = record
        return _clone_record(record)

    def get(self, job_id: str) -> IndexJobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return _clone_record(record) if record else None

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def claim_next(self, worker_id: str) -> IndexJobRecord | None:
        with self._lock:
            for record in self._jobs.values():
                if record.status != "queued":
                    continue
                record.status = "running"
                record.started_at = record.started_at or now_iso()
                record.worker_id = worker_id
                return _clone_record(record)
        return None

    def mark_succeeded(self, job_id: str, result: dict[str, object]) -> IndexJobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            record.status = "succeeded"
            record.result = deepcopy(result)
            record.error = None
            record.finished_at = now_iso()
            return _clone_record(record)

    def mark_failed(self, job_id: str, error: str) -> IndexJobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            record.status = "failed"
            record.error = error
            record.finished_at = now_iso()
            return _clone_record(record)

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        with self._lock:
            records = list(self._jobs.values())
        if status:
            records = [r for r in records if r.status == status]
        records.sort(key=lambda r: r.submitted_at, reverse=True)
        return [_clone_record(r) for r in records[offset : offset + limit]]

    def healthcheck(self) -> bool:
        return True


class SqliteJobStore(JobStore):
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        record = _new_record(
            source_dir=source_dir,
            mode=mode,
            recreate=recreate,
            enable_llm_extraction=enable_llm_extraction,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id,
                    source_dir,
                    mode,
                    recreate,
                    enable_llm_extraction,
                    status,
                    submitted_at,
                    started_at,
                    finished_at,
                    result_json,
                    error,
                    worker_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.source_dir,
                    record.mode,
                    int(record.recreate),
                    None if record.enable_llm_extraction is None else int(record.enable_llm_extraction),
                    record.status,
                    record.submitted_at,
                    record.started_at,
                    record.finished_at,
                    None,
                    None,
                    None,
                ),
            )
        return record

    def get(self, job_id: str) -> IndexJobRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    {SELECT_JOB_COLUMNS}
                FROM jobs
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
        return _row_to_record(row) if row else None

    def delete(self, job_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        return cursor.rowcount == 1

    def claim_next(self, worker_id: str) -> IndexJobRecord | None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT job_id
                FROM jobs
                WHERE status = 'queued'
                ORDER BY submitted_at, job_id
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None

            started_at = now_iso()
            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    started_at = COALESCE(started_at, ?),
                    worker_id = ?,
                    finished_at = NULL,
                    error = NULL
                WHERE job_id = ?
                  AND status = 'queued'
                """,
                (started_at, worker_id, row["job_id"]),
            )
            if cursor.rowcount != 1:
                conn.execute("ROLLBACK")
                return None

            claimed_row = conn.execute(
                f"""
                SELECT
                    {SELECT_JOB_COLUMNS}
                FROM jobs
                WHERE job_id = ?
                """,
                (row["job_id"],),
            ).fetchone()
            conn.execute("COMMIT")
            return _row_to_record(claimed_row) if claimed_row else None
        except Exception:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except Exception:
                pass  # 忽略回滚失败，确保连接能被关闭
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass  # 确保即使关闭失败也不会抛出异常

    def mark_succeeded(self, job_id: str, result: dict[str, object]) -> IndexJobRecord | None:
        finished_at = now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'succeeded',
                    finished_at = ?,
                    result_json = ?,
                    error = NULL
                WHERE job_id = ?
                """,
                (finished_at, json.dumps(result, ensure_ascii=False), job_id),
            )
        return self.get(job_id)

    def mark_failed(self, job_id: str, error: str) -> IndexJobRecord | None:
        finished_at = now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    finished_at = ?,
                    error = ?
                WHERE job_id = ?
                """,
                (finished_at, error, job_id),
            )
        return self.get(job_id)

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        sql = f"SELECT {SELECT_JOB_COLUMNS} FROM jobs"
        params: list[object] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY submitted_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def healthcheck(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1").fetchone()
        except sqlite3.Error:
            return False
        return True

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source_dir TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    recreate INTEGER NOT NULL,
                    enable_llm_extraction INTEGER,
                    status TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    result_json TEXT,
                    error TEXT,
                    worker_id TEXT
                )
                """
            )
            _sqlite_add_column_if_missing(conn, "jobs", "enable_llm_extraction", "INTEGER")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_status_submitted_at
                ON jobs (status, submitted_at)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn


class PostgresJobStore(JobStore):
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        try:
            import psycopg
            from psycopg.rows import dict_row
            from psycopg.types.json import Jsonb
        except ImportError as exc:
            raise RuntimeError(
                "The postgres job backend requires the 'psycopg[binary]' package to be installed."
            ) from exc

        self._psycopg = psycopg
        self._dict_row = dict_row
        self._jsonb = Jsonb
        self._error_cls = psycopg.Error
        self._initialize()

    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        record = _new_record(
            source_dir=source_dir,
            mode=mode,
            recreate=recreate,
            enable_llm_extraction=enable_llm_extraction,
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO jobs (
                    job_id,
                    source_dir,
                    mode,
                    recreate,
                    enable_llm_extraction,
                    status,
                    submitted_at,
                    started_at,
                    finished_at,
                    result_json,
                    error,
                    worker_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    record.job_id,
                    record.source_dir,
                    record.mode,
                    record.recreate,
                    record.enable_llm_extraction,
                    record.status,
                    record.submitted_at,
                    record.started_at,
                    record.finished_at,
                    None,
                    None,
                    None,
                ),
            )
        return record

    def get(self, job_id: str) -> IndexJobRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    {SELECT_JOB_COLUMNS}
                FROM jobs
                WHERE job_id = %s
                """,
                (job_id,),
            )
            row = cur.fetchone()
        return _row_to_record(row) if row else None

    def delete(self, job_id: str) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM jobs WHERE job_id = %s", (job_id,))
            return cur.rowcount == 1

    def claim_next(self, worker_id: str) -> IndexJobRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT job_id
                FROM jobs
                WHERE status = 'queued'
                ORDER BY submitted_at, job_id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """
            )
            row = cur.fetchone()
            if row is None:
                return None

            started_at = now_iso()
            cur.execute(
                f"""
                UPDATE jobs
                SET status = 'running',
                    started_at = COALESCE(started_at, %s),
                    worker_id = %s,
                    finished_at = NULL,
                    error = NULL
                WHERE job_id = %s
                RETURNING
                    {SELECT_JOB_COLUMNS}
                """,
                (started_at, worker_id, row["job_id"]),
            )
            claimed_row = cur.fetchone()
        return _row_to_record(claimed_row) if claimed_row else None

    def mark_succeeded(self, job_id: str, result: dict[str, object]) -> IndexJobRecord | None:
        finished_at = now_iso()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = 'succeeded',
                    finished_at = %s,
                    result_json = %s,
                    error = NULL
                WHERE job_id = %s
                """,
                (finished_at, self._jsonb(result), job_id),
            )
        return self.get(job_id)

    def mark_failed(self, job_id: str, error: str) -> IndexJobRecord | None:
        finished_at = now_iso()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    finished_at = %s,
                    error = %s
                WHERE job_id = %s
                """,
                (finished_at, error, job_id),
            )
        return self.get(job_id)

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        sql = f"SELECT {SELECT_JOB_COLUMNS} FROM jobs"
        params: list[object] = []
        if status:
            sql += " WHERE status = %s"
            params.append(status)
        sql += " ORDER BY submitted_at DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [_row_to_record(r) for r in rows]

    def healthcheck(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        except self._error_cls:
            return False
        return True

    def _initialize(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source_dir TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    recreate BOOLEAN NOT NULL,
                    status TEXT NOT NULL,
                    submitted_at TIMESTAMPTZ NOT NULL,
                    started_at TIMESTAMPTZ,
                    finished_at TIMESTAMPTZ,
                    result_json JSONB,
                    error TEXT,
                    worker_id TEXT
                )
                """
            )
            cur.execute(
                """
                ALTER TABLE jobs
                ADD COLUMN IF NOT EXISTS enable_llm_extraction BOOLEAN
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_status_submitted_at
                ON jobs (status, submitted_at)
                """
            )

    def _connect(self):
        return self._psycopg.connect(self.dsn, row_factory=self._dict_row)


def create_job_store(
    *,
    backend: str,
    db_path: Path,
    postgres_dsn: str | None = None,
) -> JobStore:
    normalized = backend.strip().lower()
    if normalized == "memory":
        return InMemoryJobStore()
    if normalized == "sqlite":
        return SqliteJobStore(db_path)
    if normalized == "postgres":
        if not postgres_dsn:
            raise ValueError("The postgres job backend requires a DSN.")
        return PostgresJobStore(postgres_dsn)
    raise ValueError(f"Unsupported job backend: {backend}")


def _new_record(
    *,
    source_dir: str,
    mode: str,
    recreate: bool,
    enable_llm_extraction: bool | None = None,
) -> IndexJobRecord:
    return IndexJobRecord(
        job_id=uuid.uuid4().hex,
        source_dir=source_dir,
        mode=mode,
        recreate=recreate,
        enable_llm_extraction=enable_llm_extraction,
        status="queued",
        submitted_at=now_iso(),
    )


def _deserialize_result(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise TypeError(f"Unsupported job result payload type: {type(value)!r}")


def _row_to_record(row: Mapping[str, Any]) -> IndexJobRecord:
    enable_llm_value = _mapping_get(row, "enable_llm_extraction")
    return IndexJobRecord(
        job_id=str(row["job_id"]),
        source_dir=str(row["source_dir"]),
        mode=str(row["mode"]),
        recreate=bool(row["recreate"]),
        enable_llm_extraction=None if enable_llm_value is None else bool(enable_llm_value),
        status=str(row["status"]),
        submitted_at=str(row["submitted_at"]),
        started_at=str(row["started_at"]) if row["started_at"] else None,
        finished_at=str(row["finished_at"]) if row["finished_at"] else None,
        result=_deserialize_result(row["result_json"]),
        error=str(row["error"]) if row["error"] else None,
        worker_id=str(row["worker_id"]) if row["worker_id"] else None,
    )


def _clone_record(record: IndexJobRecord) -> IndexJobRecord:
    return IndexJobRecord(
        job_id=record.job_id,
        source_dir=record.source_dir,
        mode=record.mode,
        recreate=record.recreate,
        enable_llm_extraction=record.enable_llm_extraction,
        status=record.status,
        submitted_at=record.submitted_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
        result=deepcopy(record.result),
        error=record.error,
        worker_id=record.worker_id,
    )


def _mapping_get(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError):
        return default


def _sqlite_add_column_if_missing(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_definition: str,
) -> None:
    columns = {
        str(row["name"])
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name in columns:
        return
    conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition}")
