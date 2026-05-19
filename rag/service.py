from __future__ import annotations

import re
import threading
import time

from rag.config import RagConfig, load_config
from rag.generation import CitationTracker, GenerationPipeline
from rag.indexing import IncrementalIndexStats, IncrementalIndexer, IndexingPipeline
from rag.indexing.bm25_store import BM25Store
from rag.indexing.metadata_manager import MetadataManager
from rag.knowledge_base import KnowledgeBaseManager
from rag.retrieval import RetrievalPipeline
from rag.schemas import IndexStats, QAResult, RetrievalItem, SearchRequest, SearchResult


class RagService:
    def __init__(self, config: RagConfig | None = None) -> None:
        self.config = config or load_config()
        self.indexing_pipeline = IndexingPipeline(self.config)
        self.incremental_indexer = IncrementalIndexer(self.config)
        self.retrieval_pipeline = RetrievalPipeline(self.config)
        self.metadata_manager = MetadataManager(self.config)
        self._generation_pipeline: GenerationPipeline | None = None
        self._citation_tracker: CitationTracker | None = None
        self.kb_manager = KnowledgeBaseManager(self.config)
        self._kb_retrieval_cache: dict[str, RetrievalPipeline] = {}
        self._kb_cache_lock = threading.Lock()

    def build_index(self, source_dir: str, recreate: bool = True) -> IndexStats:
        return self.indexing_pipeline.run(source_dir=source_dir, recreate=recreate)

    def build_index_incremental(self, source_dir: str) -> IncrementalIndexStats:
        return self.incremental_indexer.run(source_dir=source_dir)

    def search(self, request: SearchRequest | str) -> SearchResult:
        if isinstance(request, str):
            request = SearchRequest(query=request)

        rewritten_queries = self._expand_retrieval_queries(
            request.query,
            request.rewritten_queries,
        )
        kb_ids = request.knowledge_base_ids
        pre_rerank_retrievals: list[RetrievalItem] = []
        if kb_ids:
            pre_rerank_retrievals, retrievals = self._search_multi_kb(
                query=request.query,
                kb_ids=kb_ids,
                strategy=request.strategy,
                rewritten_queries=rewritten_queries,
                metadata_filters=request.metadata_filters,
                top_k=request.top_k,
            )
        else:
            pipeline_result = self.retrieval_pipeline.run_detailed(
                request.query,
                strategy=request.strategy,
                rewritten_queries=rewritten_queries,
                metadata_filters=request.metadata_filters,
                top_k=request.top_k,
            )
            pre_rerank_retrievals = pipeline_result.pre_rerank_retrievals
            retrievals = pipeline_result.retrievals
        return SearchResult(
            query=request.query,
            strategy=request.strategy,
            pre_rerank_retrievals=pre_rerank_retrievals,
            retrievals=retrievals,
            rewritten_queries=rewritten_queries,
        )

    def _expand_retrieval_queries(
        self,
        query: str,
        rewritten_queries: list[str] | None = None,
    ) -> list[str]:
        queries = [*(rewritten_queries or [])]
        normalized = query.strip()
        if not normalized:
            return queries

        history_terms = ("创建", "成立", "创立", "开创", "开业", "筹建", "注册", "缘起", "由来", "发展历程", "历史", "过程")
        if any(term in normalized for term in history_terms):
            entities = " ".join(self._extract_query_entities(normalized))
            expanded = (
                f"{normalized} {entities} "
                "成立 创立 创建 开业 筹建 注册 发起 起步 起源 缘起 初创 初期 "
                "发展历程 大事记 时间 地点 人物 团队 创始人 注册资本 "
                "租房 办公室 宿舍 资金 投资 条件简陋 开干 带领 伙伴"
            )
            queries.append(expanded)

        deduped: list[str] = []
        seen: set[str] = {normalized}
        for item in queries:
            item = item.strip()
            if item and item not in seen:
                deduped.append(item)
                seen.add(item)
        return deduped[:3]

    @staticmethod
    def _extract_query_entities(query: str) -> list[str]:
        stopwords = (
            "怎么",
            "如何",
            "什么",
            "哪里",
            "谁",
            "哪个",
            "哪些",
            "为什么",
            "创建",
            "成立",
            "创立",
            "开创",
            "开业",
            "筹建",
            "注册",
            "发展历程",
            "历史",
            "过程",
            "时间",
            "地点",
            "创始人",
            "的是",
            "的是谁",
            "是",
            "的",
            "了",
            "吗",
            "呢",
        )

        cleaned = query
        for word in stopwords:
            cleaned = cleaned.replace(word, " ")

        terms: list[str] = []
        for token in re.findall(r"[\u4e00-\u9fffA-Za-z0-9_-]{2,}", cleaned):
            if token not in terms:
                terms.append(token)
        return terms[:4]

    def ask(
        self,
        query: str,
        *,
        strategy: str = "hybrid",
        metadata_filters: dict | None = None,
        top_k: int | None = None,
        knowledge_base_ids: list[str] | None = None,
        rewritten_queries: list[str] | None = None,
    ) -> QAResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        all_rewritten = list(rewritten_queries or [])

        if self.config.enable_adaptive_rag:
            from rag.retrieval.adaptive_rag import AdaptiveRAGRouter

            router = AdaptiveRAGRouter(self.config)
            route = router.route(query)
            timings["adaptive_route_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if route == "direct":
                g0 = time.perf_counter()
                answer = self._get_generation_pipeline().llm.invoke(
                    [("system", "你是一个友好的助手。"), ("human", query)]
                )
                timings["direct_llm_ms"] = round((time.perf_counter() - g0) * 1000, 2)
                timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return QAResult(
                    answer=answer,
                    retrievals=[],
                    references="",
                    strategy="direct",
                    timings=timings,
                )
            if route == "decompose":
                sub_queries = router.decompose(query)
                all_rewritten.extend(sub_queries)

        hyde_query = None
        if self.config.enable_hyde:
            from rag.retrieval.adaptive_rag import HyDEGenerator

            h0 = time.perf_counter()
            hyde_query = HyDEGenerator(self.config).generate_hypothetical_doc(query)
            timings["hyde_ms"] = round((time.perf_counter() - h0) * 1000, 2)

        search_query = hyde_query or query
        s0 = time.perf_counter()
        search_result = self.search(
            SearchRequest(
                query=search_query,
                strategy=strategy,
                metadata_filters=metadata_filters,
                top_k=top_k,
                knowledge_base_ids=knowledge_base_ids,
                rewritten_queries=all_rewritten or None,
            )
        )
        timings["retrieval_ms"] = round((time.perf_counter() - s0) * 1000, 2)

        if self.config.enable_crag and search_result.retrievals:
            from rag.retrieval.adaptive_rag import CRAGValidator

            c0 = time.perf_counter()
            validator = CRAGValidator(self.config)
            if not validator.check_relevance(query, search_result.retrievals):
                from rag.retrieval.query_rewriter import QueryRewriter

                rewriter = QueryRewriter(self.config)
                retry_queries = rewriter.rewrite(query)
                for attempt in range(self.config.crag_max_retries):
                    retry_result = self.search(
                        SearchRequest(
                            query=query,
                            strategy=strategy,
                            metadata_filters=metadata_filters,
                            top_k=top_k,
                            knowledge_base_ids=knowledge_base_ids,
                            rewritten_queries=retry_queries,
                        )
                    )
                    if validator.check_relevance(query, retry_result.retrievals):
                        search_result = retry_result
                        break
                    search_result = retry_result
            timings["crag_ms"] = round((time.perf_counter() - c0) * 1000, 2)

        retrievals = search_result.retrievals
        if self.config.enable_context_compression and retrievals:
            from rag.generation.context_compressor import ContextCompressor

            cc0 = time.perf_counter()
            compressor = ContextCompressor(self.config)
            retrievals = compressor.compress(query, retrievals)
            timings["context_compression_ms"] = round((time.perf_counter() - cc0) * 1000, 2)

        gen0 = time.perf_counter()
        answer = self._get_generation_pipeline().run(query, retrievals)
        timings["generation_ms"] = round((time.perf_counter() - gen0) * 1000, 2)

        cite0 = time.perf_counter()
        citation_report = self._get_citation_tracker().verify_citations(answer, retrievals)
        timings["citation_ms"] = round((time.perf_counter() - cite0) * 1000, 2)
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return QAResult(
            answer=answer,
            pre_rerank_retrievals=search_result.pre_rerank_retrievals,
            retrievals=retrievals,
            references=citation_report.reference_text,
            strategy=search_result.strategy,
            timings=timings,
        )

    def get_index_metadata(self):
        return self.metadata_manager.get_metadata_stats()

    def list_indexed_sources(self):
        return self.metadata_manager.list_indexed_sources()

    def delete_indexed_source(self, source: str):
        vector_chunks_deleted = self.metadata_manager.delete_by_source(source)
        bm25_chunks_deleted = self._delete_source_from_bm25(source)
        return {
            "source": source,
            "vector_chunks_deleted": vector_chunks_deleted,
            "bm25_chunks_deleted": bm25_chunks_deleted,
            "deleted": vector_chunks_deleted > 0 or bm25_chunks_deleted > 0,
        }

    def _delete_source_from_bm25(self, source: str) -> int:
        bm25_store = BM25Store(self.config.bm25_index_path)
        try:
            bm25_store.load()
        except FileNotFoundError:
            return 0

        kept_docs = [
            doc
            for doc in bm25_store.documents
            if str(doc.metadata.get("source", "")) != source
        ]
        deleted_count = len(bm25_store.documents) - len(kept_docs)
        if deleted_count == 0:
            return 0

        if kept_docs:
            bm25_store.build(kept_docs)
            bm25_store.save()
        elif self.config.bm25_index_path.exists():
            self.config.bm25_index_path.unlink()
        return deleted_count

    def _get_generation_pipeline(self) -> GenerationPipeline:
        if self._generation_pipeline is None:
            self._generation_pipeline = GenerationPipeline(self.config)
        return self._generation_pipeline

    def _get_citation_tracker(self) -> CitationTracker:
        if self._citation_tracker is None:
            self._citation_tracker = CitationTracker()
        return self._citation_tracker

    def _collect_other_kb_source_hashes(self, exclude_kb_id: str) -> set[str]:
        import hashlib
        from pathlib import Path

        hashes: set[str] = set()
        for kb in self.kb_manager.list():
            if kb.id == exclude_kb_id or kb.status != "ready":
                continue
            try:
                cfg = self.kb_manager.get_kb_config(kb)
                from rag.indexing.vector_store import create_embeddings, get_vector_store

                embeddings = create_embeddings(cfg)
                store = get_vector_store(cfg, embeddings)
                collection = store._collection
                result = collection.get(include=["metadatas"])
                if result and result.get("metadatas"):
                    for meta in result["metadatas"]:
                        src = str(meta.get("source", "")).strip()
                        if not src:
                            continue
                        normalized = Path(src).expanduser().resolve()
                        hashes.add(hashlib.md5(str(normalized).encode("utf-8")).hexdigest())
            except Exception:
                continue
        return hashes

    def _dedup_source_dir(self, source_dir: str, existing_hashes: set[str]) -> str | None:
        import hashlib
        import shutil
        import tempfile
        from pathlib import Path

        src_path = Path(source_dir).expanduser().resolve()
        if not src_path.exists():
            return None

        files_to_skip = set()
        for f in src_path.rglob("*"):
            if f.is_file():
                file_hash = hashlib.md5(str(f.resolve()).encode("utf-8")).hexdigest()
                if file_hash in existing_hashes:
                    files_to_skip.add(f)

        if not files_to_skip:
            return None

        import logging

        logger = logging.getLogger(__name__)
        logger.info("跨库去重: 跳过 %d 个已索引文件", len(files_to_skip))

        tmp_dir = Path(tempfile.mkdtemp(prefix="rag_dedup_"))
        for f in src_path.rglob("*"):
            if f.is_file() and f not in files_to_skip:
                rel = f.relative_to(src_path)
                dest = tmp_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(f), str(dest))

        return str(tmp_dir)

    def build_kb_index(
        self,
        kb_id: str,
        source_dir: str | None = None,
        recreate: bool = True,
        enable_llm_extraction: bool | None = None,
    ) -> int:
        kb = self.kb_manager.get(kb_id)
        if kb is None:
            raise KeyError(f"知识库 '{kb_id}' 不存在")

        cfg = self.kb_manager.get_kb_config(kb)
        if cfg is None:
            raise ValueError(f"知识库 '{kb_id}' 配置获取失败")

        if enable_llm_extraction is not None:
            cfg.enable_llm_extraction = enable_llm_extraction

        src = source_dir or kb.source_dir
        if not src:
            raise ValueError(f"知识库 '{kb_id}' 未设置 source_dir")

        dedup_tmp_dir = None
        if kb.dedup_enabled:
            existing_hashes = self._collect_other_kb_source_hashes(kb_id)
            if existing_hashes:
                dedup_tmp_dir = self._dedup_source_dir(src, existing_hashes)
                if dedup_tmp_dir:
                    src = dedup_tmp_dir

        self.kb_manager.set_status(kb_id, "indexing")
        try:
            pipeline = IndexingPipeline(cfg)
            stats = pipeline.run(source_dir=src, recreate=recreate)
            self.kb_manager.set_status(
                kb_id,
                "ready",
                doc_count=stats.parsed_units,
                chunk_count=stats.chunks,
            )
            with self._kb_cache_lock:
                self._kb_retrieval_cache.pop(kb_id, None)
            return stats
        except Exception:
            self.kb_manager.set_status(kb_id, "error")
            raise
        finally:
            if dedup_tmp_dir:
                import logging
                import shutil

                try:
                    shutil.rmtree(dedup_tmp_dir)
                except Exception as cleanup_exc:
                    logging.getLogger(__name__).warning(
                        "清理临时目录 %s 失败: %s", dedup_tmp_dir, cleanup_exc
                    )

    def build_kb_index_incremental(
        self,
        kb_id: str,
        source_dir: str | None = None,
        enable_llm_extraction: bool | None = None,
    ) -> IncrementalIndexStats:
        kb = self.kb_manager.get(kb_id)
        if kb is None:
            raise KeyError(f"知识库 '{kb_id}' 不存在")

        cfg = self.kb_manager.get_kb_config(kb)
        if cfg is None:
            raise ValueError(f"知识库 '{kb_id}' 配置获取失败")

        if enable_llm_extraction is not None:
            cfg.enable_llm_extraction = enable_llm_extraction

        src = source_dir or kb.source_dir
        if not src:
            raise ValueError(f"知识库 '{kb_id}' 未设置 source_dir")

        self.kb_manager.set_status(kb_id, "indexing")
        try:
            indexer = IncrementalIndexer(cfg)
            stats = indexer.run(source_dir=src)
            self.kb_manager.set_status(
                kb_id,
                "ready",
                chunk_count=stats.chunks_total,
            )
            with self._kb_cache_lock:
                self._kb_retrieval_cache.pop(kb_id, None)
            return stats
        except Exception:
            self.kb_manager.set_status(kb_id, "error")
            raise

    def _get_kb_retrieval_pipeline(self, kb_id: str) -> RetrievalPipeline:
        if kb_id in self._kb_retrieval_cache:
            return self._kb_retrieval_cache[kb_id]

        with self._kb_cache_lock:
            if kb_id in self._kb_retrieval_cache:
                return self._kb_retrieval_cache[kb_id]

            kb = self.kb_manager.get(kb_id)
            if kb is None:
                raise KeyError(f"知识库 '{kb_id}' 不存在")

            cfg = self.kb_manager.get_kb_config(kb)
            if cfg is None:
                raise ValueError(f"知识库 '{kb_id}' 配置获取失败")

            pipeline = RetrievalPipeline(cfg)
            self._kb_retrieval_cache[kb_id] = pipeline
            return pipeline

    def _search_multi_kb(
        self,
        query: str,
        kb_ids: list[str],
        strategy: str,
        rewritten_queries: list[str],
        metadata_filters: dict | None,
        top_k: int | None,
    ) -> tuple[list[RetrievalItem], list[RetrievalItem]]:
        from rag.retrieval.reranker import VLLMReranker
        from rag.retrieval.result_optimizer import ResultOptimizer

        all_pre_rerank_hits: list[RetrievalItem] = []
        all_hits: list[RetrievalItem] = []

        for kb_id in kb_ids:
            try:
                pipeline = self._get_kb_retrieval_pipeline(kb_id)
                pipeline_result = pipeline.run_detailed(
                    query,
                    strategy=strategy,
                    rewritten_queries=rewritten_queries,
                    metadata_filters=metadata_filters,
                    top_k=top_k,
                )
                pre_rerank_hits = pipeline_result.pre_rerank_retrievals
                hits = pipeline_result.retrievals
                for hit in [*pre_rerank_hits, *hits]:
                    hit.document.metadata["knowledge_base_id"] = kb_id
                all_pre_rerank_hits.extend(pre_rerank_hits)
                all_hits.extend(hits)
            except Exception as exc:
                import logging

                logging.getLogger(__name__).warning("知识库 '%s' 检索失败: %s", kb_id, exc)
                continue

        if not all_pre_rerank_hits and not all_hits:
            return [], []

        final_top_k = top_k or self.config.final_top_k
        if not all_pre_rerank_hits:
            all_pre_rerank_hits = list(all_hits)

        if len(kb_ids) == 1:
            return all_pre_rerank_hits[:final_top_k], all_hits[:final_top_k]

        optimizer = ResultOptimizer(self.config)
        pre_rerank = optimizer.deduplicate(all_pre_rerank_hits)
        pre_rerank.sort(key=lambda item: item.score, reverse=True)

        final_candidates = optimizer.deduplicate(all_hits)
        final_candidates.sort(key=lambda item: item.score, reverse=True)

        reranker = VLLMReranker(self.config)
        reranked = reranker.rerank(query=query, candidates=final_candidates, top_k=final_top_k)
        final_hits = reranked if reranked else final_candidates[:final_top_k]
        return pre_rerank[:final_top_k], final_hits

