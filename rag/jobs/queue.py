"""Queue backends for indexing jobs."""

from __future__ import annotations

import threading
import time

from rag.jobs.models import IndexJobRecord
from rag.jobs.store import JobStore


class JobQueue:
    def enqueue(self, record: IndexJobRecord) -> None:
        raise NotImplementedError

    def claim_next(
        self,
        worker_id: str,
        *,
        timeout: float,
        stop_event: threading.Event | None = None,
    ) -> IndexJobRecord | None:
        raise NotImplementedError

    def healthcheck(self) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        return None


class PollingJobQueue(JobQueue):
    def __init__(self, store: JobStore, poll_interval: float = 0.5) -> None:
        self.store = store
        self.poll_interval = max(0.1, poll_interval)

    def enqueue(self, record: IndexJobRecord) -> None:
        return None

    def claim_next(
        self,
        worker_id: str,
        *,
        timeout: float,
        stop_event: threading.Event | None = None,
    ) -> IndexJobRecord | None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            record = self.store.claim_next(worker_id)
            if record is not None:
                return record
            if stop_event is not None and stop_event.is_set():
                return None
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(self.poll_interval, max(0.0, deadline - time.monotonic())))

    def healthcheck(self) -> bool:
        return self.store.healthcheck()


class RedisJobQueue(JobQueue):
    def __init__(
        self,
        store: JobStore,
        *,
        redis_url: str,
        list_name: str,
        poll_interval: float = 0.5,
    ) -> None:
        import redis

        self.store = store
        self.client = None  # 先初始化为 None，防止 close() 时 AttributeError
        try:
            self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        except Exception as exc:
            raise RuntimeError(f"Redis 连接失败: {exc}") from exc
        self.list_name = list_name
        self.poll_interval = max(0.1, poll_interval)

    def enqueue(self, record: IndexJobRecord) -> None:
        self.client.rpush(self.list_name, record.job_id)

    def claim_next(
        self,
        worker_id: str,
        *,
        timeout: float,
        stop_event: threading.Event | None = None,
    ) -> IndexJobRecord | None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            record = self.store.claim_next(worker_id)
            if record is not None:
                return record
            if stop_event is not None and stop_event.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            
            # 使用更精确的超时计算，避免强制为 1 秒
            blpop_timeout = max(0.1, min(remaining, self.poll_interval))
            try:
                result = self.client.blpop(self.list_name, timeout=blpop_timeout)
                if result is None:
                    # 超时，继续循环
                    continue
                # 有新任务通知，继续循环尝试 claim
            except Exception:
                # Redis 操作失败，短暂休眠后重试
                time.sleep(0.1)

    def healthcheck(self) -> bool:
        try:
            self.client.ping()
        except Exception:
            return False
        return self.store.healthcheck()

    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass  # 忽略关闭异常，确保资源清理不会失败


def create_job_queue(
    *,
    backend: str,
    store: JobStore,
    poll_interval: float,
    redis_url: str | None = None,
    redis_list_name: str = "rag:index-jobs",
) -> JobQueue:
    normalized = backend.strip().lower()
    if normalized == "polling":
        return PollingJobQueue(store, poll_interval=poll_interval)
    if normalized == "redis":
        if not redis_url:
            raise ValueError("Redis job queue requires redis_url.")
        return RedisJobQueue(
            store,
            redis_url=redis_url,
            list_name=redis_list_name,
            poll_interval=poll_interval,
        )
    raise ValueError(f"Unsupported job queue backend: {backend}")
