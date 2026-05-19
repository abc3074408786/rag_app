from __future__ import annotations

from typing import Any

from rag.api.settings import ApiSettings, load_api_settings
from rag.config import RagConfig
from rag.jobs.models import IndexJobRecord, record_to_view
from rag.jobs.runtime import JobRuntime, create_job_runtime


class IndexJobManager:
    def __init__(self, base_config: RagConfig, settings: ApiSettings | None = None) -> None:
        self.settings = settings or load_api_settings()
        self.runtime: JobRuntime = create_job_runtime(base_config, self.settings, worker_name="rag-api")

    def start(self) -> None:
        self.runtime.start()

    def stop(self) -> None:
        self.runtime.stop()

    def submit(
        self,
        source_dir: str,
        mode: str,
        recreate: bool,
        enable_llm_extraction: bool | None = None,
    ) -> IndexJobRecord:
        return self.runtime.submit(
            source_dir=source_dir,
            mode=mode,
            recreate=recreate,
            enable_llm_extraction=enable_llm_extraction,
        )

    def get(self, job_id: str) -> IndexJobRecord | None:
        return self.runtime.get(job_id)

    def delete(self, job_id: str) -> bool:
        return self.runtime.delete(job_id)

    def list_jobs(
        self, *, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[IndexJobRecord]:
        return self.runtime.list_jobs(limit=limit, offset=offset, status=status)

    def healthcheck(self) -> bool:
        return self.runtime.healthcheck()

    def health_status(self) -> dict[str, bool]:
        """Return separate health signals for dashboard status cards."""
        store_healthy = self.runtime.store.healthcheck()
        queue_healthy = self.runtime.queue.healthcheck()
        return {
            "store_healthy": store_healthy,
            "queue_healthy": queue_healthy,
            "runtime_healthy": store_healthy and queue_healthy,
            "embedded_worker_enabled": self.runtime.embedded_worker_enabled,
        }

    @staticmethod
    def to_view(record: IndexJobRecord) -> dict[str, Any]:
        return record_to_view(record)
