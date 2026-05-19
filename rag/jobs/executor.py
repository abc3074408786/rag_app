"""Execution of queued indexing jobs."""

from __future__ import annotations

import dataclasses
import traceback
from pathlib import Path

from rag.config import RagConfig
from rag.desensitization import require_desensitized_source_enabled, validate_desensitized_source_dir
from rag.jobs.models import IndexJobRecord
from rag.jobs.store import JobStore
from rag.service import RagService
from rag.utils.logger import get_logger


class IndexJobExecutor:
    def __init__(self, base_config: RagConfig, store: JobStore) -> None:
        self.base_config = base_config
        self.store = store
        self.logger = get_logger(__name__)

    def execute(self, record: IndexJobRecord) -> None:
        try:
            if require_desensitized_source_enabled(default=False):
                validate_desensitized_source_dir(Path(record.source_dir))

            config = self.base_config
            if record.enable_llm_extraction is not None:
                config = dataclasses.replace(
                    self.base_config,
                    enable_llm_extraction=record.enable_llm_extraction,
                )
            service = RagService(config)
            if record.mode == "full":
                stats = service.build_index(record.source_dir, recreate=record.recreate)
            elif record.mode == "incremental":
                stats = service.build_index_incremental(record.source_dir)
            else:
                raise ValueError(f"Unsupported index job mode: {record.mode}")

            if dataclasses.is_dataclass(stats):
                result = dataclasses.asdict(stats)
            elif isinstance(stats, dict):
                result = stats
            else:
                result = {"result": str(stats)}
            result["enable_llm_extraction"] = config.enable_llm_extraction
            self.store.mark_succeeded(record.job_id, result)
        except Exception as exc:
            self.logger.exception("Index job failed: %s", record.job_id)
            self.store.mark_failed(record.job_id, f"{exc}\n{traceback.format_exc()}")
