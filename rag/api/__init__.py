from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["app"]

if TYPE_CHECKING:
    from fastapi import FastAPI


def __getattr__(name: str):
    if name != "app":
        raise AttributeError(f"module 'rag.api' has no attribute {name!r}")
    from rag.api.main import app

    return app
