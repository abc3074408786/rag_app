"""Shared data structures for the RAG service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from langchain_core.documents import Document


SearchStrategy = Literal["hybrid", "vector", "bm25", "exact"]


@dataclass(slots=True)
class IndexStats:
    """Summary produced by a full index build."""

    scanned_files: int = 0
    skipped_files: int = 0
    parsed_units: int = 0
    chunks: int = 0


@dataclass(slots=True)
class RetrievalItem:
    """A retrieved document chunk and its score."""

    document: Document
    score: float
    stage: str


@dataclass(slots=True)
class SearchRequest:
    """Search input accepted by RagService."""

    query: str
    strategy: SearchStrategy = "hybrid"
    rewritten_queries: list[str] = field(default_factory=list)
    metadata_filters: dict[str, Any] | None = None
    top_k: int | None = None
    knowledge_base_ids: list[str] | None = None


@dataclass(slots=True)
class RetrievalPipelineResult:
    """Staged retrieval output produced by the retrieval pipeline."""

    pre_rerank_retrievals: list[RetrievalItem] = field(default_factory=list)
    retrievals: list[RetrievalItem] = field(default_factory=list)


@dataclass(slots=True)
class SearchResult:
    """Search output returned by RagService."""

    query: str
    strategy: SearchStrategy
    retrievals: list[RetrievalItem] = field(default_factory=list)
    rewritten_queries: list[str] = field(default_factory=list)
    pre_rerank_retrievals: list[RetrievalItem] = field(default_factory=list)


@dataclass(slots=True)
class QAResult:
    """Question answering output returned by RagService."""

    answer: str
    retrievals: list[RetrievalItem] = field(default_factory=list)
    references: str = ""
    strategy: SearchStrategy = "hybrid"
    pre_rerank_retrievals: list[RetrievalItem] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

