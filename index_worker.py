from __future__ import annotations

import argparse
import os

from rag.api.settings import load_api_settings
from rag.config import load_config
from rag.jobs.runtime import create_job_runtime


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行独立的 RAG 索引工作进程。")
    parser.add_argument(
        "--once",
        action="store_true",
        help="领取并执行最多一个排队中的索引任务，然后退出。",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    settings = load_api_settings()
    if settings.job_backend == "memory":
        raise SystemExit("独立运行 index_worker.py 需要持久化的任务后端（如 sqlite 或 postgres），不支持 memory。")

    runtime = create_job_runtime(
        load_config(),
        settings,
        embedded_worker=False,
        worker_name="index-worker",
    )
    worker = runtime.create_worker(worker_id=f"index-worker-{os.getpid()}")

    try:
        if args.once:
            worker.run_once(timeout=settings.job_poll_interval)
        else:
            worker.run_forever()
    except KeyboardInterrupt:
        return None
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
