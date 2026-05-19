from __future__ import annotations

import pytest


def test_in_memory_job_store_round_trip() -> None:
    from rag.jobs.store import InMemoryJobStore

    store = InMemoryJobStore()
    created = store.submit(source_dir="/tmp/data", mode="full", recreate=True)

    fetched = store.get(created.job_id)
    assert fetched is not None
    assert fetched.status == "queued"

    claimed = store.claim_next("worker-1")
    assert claimed is not None
    assert claimed.job_id == created.job_id
    assert claimed.status == "running"
    assert claimed.worker_id == "worker-1"

    finished = store.mark_succeeded(created.job_id, {"chunks": 12})
    assert finished is not None
    assert finished.status == "succeeded"
    assert finished.result == {"chunks": 12}


def test_sqlite_job_store_persists_across_instances(tmp_path) -> None:
    from rag.jobs.store import SqliteJobStore

    db_path = tmp_path / "jobs.sqlite3"
    first = SqliteJobStore(db_path)
    created = first.submit(source_dir="/tmp/data", mode="incremental", recreate=False)

    second = SqliteJobStore(db_path)
    fetched = second.get(created.job_id)
    assert fetched is not None
    assert fetched.job_id == created.job_id
    assert fetched.status == "queued"

    claimed = second.claim_next("worker-2")
    assert claimed is not None
    assert claimed.job_id == created.job_id
    assert claimed.status == "running"

    failed = second.mark_failed(created.job_id, "boom")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error == "boom"


def test_load_api_settings_rejects_memory_backend_without_embedded_worker(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.setenv("RAG_JOB_BACKEND", "memory")
    monkeypatch.setenv("RAG_JOB_EMBEDDED_WORKER", "false")

    with pytest.raises(ValueError, match="RAG_JOB_BACKEND=memory requires RAG_JOB_EMBEDDED_WORKER=true"):
        load_api_settings()


def test_load_api_settings_rejects_invalid_queue_backend(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.delenv("RAG_JOB_BACKEND", raising=False)
    monkeypatch.setenv("RAG_JOB_QUEUE_BACKEND", "kafka")

    with pytest.raises(ValueError, match="RAG_JOB_QUEUE_BACKEND must be either 'polling' or 'redis'"):
        load_api_settings()


def test_load_api_settings_requires_redis_url_for_redis_queue(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.setenv("RAG_JOB_QUEUE_BACKEND", "redis")
    monkeypatch.delenv("RAG_JOB_QUEUE_REDIS_URL", raising=False)

    with pytest.raises(ValueError, match="RAG_JOB_QUEUE_REDIS_URL is required when RAG_JOB_QUEUE_BACKEND=redis"):
        load_api_settings()


def test_load_api_settings_requires_postgres_dsn_for_postgres_backend(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.setenv("RAG_JOB_BACKEND", "postgres")
    monkeypatch.delenv("RAG_JOB_POSTGRES_DSN", raising=False)

    with pytest.raises(ValueError, match="RAG_JOB_POSTGRES_DSN is required when RAG_JOB_BACKEND=postgres"):
        load_api_settings()


def test_load_api_settings_does_not_require_desensitized_source_by_default(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.delenv("RAG_REQUIRE_DESENSITIZED_SOURCE", raising=False)

    settings = load_api_settings()

    assert settings.require_desensitized_source is False


def test_load_api_settings_can_enable_desensitized_source_requirement(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.setenv("RAG_REQUIRE_DESENSITIZED_SOURCE", "true")

    settings = load_api_settings()

    assert settings.require_desensitized_source is True


def test_load_api_settings_can_disable_desensitized_source_requirement(monkeypatch) -> None:
    from rag.api.settings import load_api_settings

    monkeypatch.setenv("RAG_REQUIRE_DESENSITIZED_SOURCE", "false")

    settings = load_api_settings()

    assert settings.require_desensitized_source is False


def test_create_job_store_requires_postgres_dsn(tmp_path) -> None:
    from rag.jobs.store import create_job_store

    with pytest.raises(ValueError, match="The postgres job backend requires a DSN."):
        create_job_store(
            backend="postgres",
            db_path=tmp_path / "jobs.sqlite3",
            postgres_dsn=None,
        )
