from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["QAResult", "RagConfig", "RagService", "SearchRequest", "SearchResult", "load_config"]

if TYPE_CHECKING:
    from rag.config import RagConfig, load_config
    from rag.schemas import QAResult, SearchRequest, SearchResult
    from rag.service import RagService


def __getattr__(name: str):
    if name in {"RagConfig", "load_config"}:
        from rag import config as module
    elif name in {"QAResult", "SearchRequest", "SearchResult"}:
        from rag import schemas as module
    elif name == "RagService":
        from rag import service as module
    else:
        raise AttributeError(f"module 'rag' has no attribute {name!r}")
    return getattr(module, name)
