from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from rag.api.settings import ApiSettings
from rag.config import RagConfig
from rag.jobs.executor import IndexJobExecutor
from rag.jobs.models import IndexJobRecord
from rag.jobs.queue import JobQueue, create_job_queue
from rag.jobs.store import JobStore, create_job_store
from rag.utils.logger import get_logger


class IndexWorker:
    def __init__(
        self,
        *,
        queue: JobQueue,
        executor: IndexJobExecutor,
        worker_id: str | None = None,
        poll_timeout: float = 0.5,
    ) -> None:
        self.queue = queue
        self.executor = executor
        self.worker_id = worker_id or f"index-worker-{uuid.uuid4().hex[:12]}"
        self.poll_timeout = max(0.1, poll_timeout)

    def run_once(self, *, timeout: float | None = None) -> bool:
        record = self.queue.claim_next(
            self.worker_id,
            timeout=timeout if timeout is not None else self.poll_timeout,
        )
        if record is None:
            return False
        self.executor.execute(record)
        return True

    def run_forever(self, *, stop_event: threading.Event | None = None) -> None:
        local_stop_event = stop_event or threading.Event()
        while not local_stop_event.is_set():
            record = self.queue.claim_next(
                self.worker_id,
                timeout=self.poll_timeout,
                stop_event=local_stop_event,
            )
            if record is None:
                continue
            self.executor.execute(record)


class EmbeddedIndexWorker:
    def __init__(self, worker: IndexWorker, *, thread_name: str = "rag-index-worker") -> None:
        self.worker = worker
        self.thread_name = thread_name
        self.logger = get_logger(__name__)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self.worker.run_forever,
            kwargs={"stop_event": self._stop_event},
            daemon=True,
            name=self.thread_name,
        )
        self._thread.start()
        self.logger.info("Embedded index worker started: %s", self.thread_name)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)


@dataclass
class JobRuntime:
    store: JobStore
    queue: JobQueue
    executor: IndexJobExecutor
    poll_timeout: float
    embedded_worker_enabled: bool
    _embedded_worker: EmbeddedIndexWorker | None = None

    def start(self) -> None:
        if self._embedded_worker is not None:
            self._embedded_worker.start()

    def stop(self) -> None:
        if self._embedded_worker is not None:
            self._embedded_worker.stop()
        self.queue.close()
        self.store.close()

    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        record = self.store.submit(
            source_dir=source_dir,
            mode=mode,
            recreate=recreate,
            enable_llm_extraction=enable_llm_extraction,
        )
        self.queue.enqueue(record)
        return record

    def get(self, job_id: str) -> IndexJobRecord | None:
        return self.store.get(job_id)

    def delete(self, job_id: str) -> bool:
        return self.store.delete(job_id)

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        return self.store.list_jobs(limit=limit, offset=offset, status=status)

    def healthcheck(self) -> bool:
        return self.store.healthcheck() and self.queue.healthcheck()

    def create_worker(self, *, worker_id: str | None = None) -> IndexWorker:
        return IndexWorker(
            queue=self.queue,
            executor=self.executor,
            worker_id=worker_id,
            poll_timeout=self.poll_timeout,
        )


def create_job_runtime(
    base_config: RagConfig,
    settings: ApiSettings,
    *,
    embedded_worker: bool | None = None,
    worker_name: str = "rag-api",
) -> JobRuntime:
    embedded = settings.job_embedded_worker if embedded_worker is None else embedded_worker
    if settings.job_backend == "memory" and not embedded:
        raise ValueError(
            "The memory job backend requires an embedded worker. Use sqlite or postgres for standalone workers."
        )

    store = create_job_store(
        backend=settings.job_backend,
        db_path=Path(settings.job_db_path),
        postgres_dsn=settings.job_postgres_dsn,
    )
    queue = create_job_queue(
        backend=settings.job_queue_backend,
        store=store,
        poll_interval=settings.job_poll_interval,
        redis_url=settings.job_queue_redis_url,
        redis_list_name=settings.job_queue_redis_list_name,
    )
    executor = IndexJobExecutor(base_config, store)

    embedded_worker_instance = None
    if embedded:
        embedded_worker_instance = EmbeddedIndexWorker(
            IndexWorker(
                queue=queue,
                executor=executor,
                worker_id=f"{worker_name}-{uuid.uuid4().hex[:8]}",
                poll_timeout=settings.job_poll_interval,
            )
        )

    return JobRuntime(
        store=store,
        queue=queue,
        executor=executor,
        poll_timeout=settings.job_poll_interval,
        embedded_worker_enabled=embedded,
        _embedded_worker=embedded_worker_instance,
    )
