from __future__ import annotations

import re

import chromadb

from rag.config import RagConfig
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.metadata_filter import MetadataFilter
from rag.retrieval.result_optimizer import ResultOptimizer
from rag.retrieval.reranker import VLLMReranker
from rag.schemas import RetrievalItem, RetrievalPipelineResult
from rag.utils.logger import get_logger


class VLRetriever:
    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.logger = get_logger(__name__)
        self._client = None
        self._collection = None
        self._embeddings = None

    def _ensure_initialized(self) -> bool:
        if self._collection is not None:
            return True

        try:
            from rag_vllm import create_vl_embeddings

            self._embeddings = create_vl_embeddings(
                model=self.config.vl_embed_model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.vl_embed_base_url,
                timeout=self.config.model_request_timeout,
            )
            self._client = chromadb.PersistentClient(path=str(self.config.chroma_persist_dir))
            self._collection = self._client.get_collection(self.config.vl_collection_name)
            return True
        except Exception as exc:
            self.logger.warning("VL 检索器初始化失败: %s", exc)
            return False

    def search(self, query: str, top_k: int) -> list[RetrievalItem]:
        if not self._ensure_initialized():
            return []

        try:
            query_vector = self._embeddings.embed_query(query)
            results = self._collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, self._collection.count()),
            )

            items: list[RetrievalItem] = []
            if results and results.get("ids") and results["ids"][0]:
                from langchain_core.documents import Document

                for idx, _doc_id in enumerate(results["ids"][0]):
                    doc_content = ""
                    metadata = {}
                    score = 0.0

                    if results.get("documents") and results["documents"][0]:
                        doc_content = results["documents"][0][idx] or ""
                    if results.get("metadatas") and results["metadatas"][0]:
                        metadata = results["metadatas"][0][idx] or {}
                    if results.get("distances") and results["distances"][0]:
                        score = 1.0 - float(results["distances"][0][idx])

                    doc = Document(page_content=doc_content, metadata=metadata)
                    items.append(
                        RetrievalItem(
                            document=doc,
                            score=score,
                            stage="vl_vector",
                        )
                    )

            return items
        except Exception as exc:
            if self._is_missing_collection_error(exc):
                self._collection = None
                self._client = None
            self.logger.warning("VL 检索失败: %s", exc)
            return []

    @staticmethod
    def _is_missing_collection_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "collection" in message and "does not exist" in message


class RetrievalPipeline:
    def __init__(self, config: RagConfig) -> None:
        self.config = config
        self.hybrid_retriever = HybridRetriever(config)
        self.reranker = VLLMReranker(config)
        self.optimizer = ResultOptimizer(config)
        self.metadata_filter = MetadataFilter()

        self._vl_retriever: VLRetriever | None = None
        if config.enable_vl:
            self._vl_retriever = VLRetriever(config)

    def run(
        self,
        query: str,
        *,
        strategy: str = "hybrid",
        rewritten_queries: list[str] | None = None,
        metadata_filters: dict | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalItem]:
        return self.run_detailed(
            query,
            strategy=strategy,
            rewritten_queries=rewritten_queries,
            metadata_filters=metadata_filters,
            top_k=top_k,
        ).retrievals

    def run_detailed(
        self,
        query: str,
        *,
        strategy: str = "hybrid",
        rewritten_queries: list[str] | None = None,
        metadata_filters: dict | None = None,
        top_k: int | None = None,
    ) -> RetrievalPipelineResult:
        candidate_queries = [query, *(rewritten_queries or [])]
        query_results: list[list[RetrievalItem]] = []

        for item in self._unique(candidate_queries):
            hits = self._run_single(item, strategy)
            if hits:
                query_results.append(hits)

        if self._vl_retriever is not None:
            try:
                vl_hits = self._vl_retriever.search(query, top_k=self.config.vector_top_k)
                if vl_hits:
                    query_results.append(vl_hits)
            except Exception:
                pass

        if not query_results:
            return RetrievalPipelineResult()

        fused = self._rrf_fuse_query_results(query_results)
        deduped = self.optimizer.deduplicate(fused)

        if metadata_filters:
            deduped = self.metadata_filter.filter_results(deduped, metadata_filters)

        top_k = top_k or self.config.final_top_k
        priority_hits = self._limit_unique_hits(
            [
                *self._priority_history_hits(query, deduped, limit=min(3, top_k)),
                *self._parent_context_hits(deduped, limit=min(3, top_k)),
            ],
            top_k,
        )
        pre_rerank = self._merge_priority_hits(priority_hits, deduped, top_k)
        reranked = self.reranker.rerank(
            query=query,
            candidates=deduped,
            top_k=top_k,
        )
        if reranked:
            # Always anchor the top hybrid hits so reranker cannot discard them
            anchor_n = max(1, top_k // 4)
            hybrid_anchors = self._limit_unique_hits(deduped[:anchor_n], top_k)
            effective_priority = self._limit_unique_hits(
                [*priority_hits, *hybrid_anchors], top_k
            )
            final_retrievals = self._merge_priority_hits(effective_priority, reranked, top_k)
        else:
            final_retrievals = pre_rerank
        return RetrievalPipelineResult(
            pre_rerank_retrievals=pre_rerank,
            retrievals=final_retrievals,
        )

    def _run_single(self, query: str, strategy: str) -> list[RetrievalItem]:
        if strategy == "vector":
            return [
                RetrievalItem(document=document, score=float(score), stage="vector")
                for document, score in self.hybrid_retriever.vector_search(
                    query, self.config.vector_top_k
                )
            ]
        if strategy == "bm25":
            return [
                RetrievalItem(document=item.document, score=float(item.score), stage="bm25")
                for item in self.hybrid_retriever.bm25_search(query, self.config.bm25_top_k)
            ]
        if strategy == "exact":
            hits = self._exact_match(query)
            if hits:
                return hits
            return self._run_single(query, "bm25")
        return self.hybrid_retriever.retrieve(query)

    def _exact_match(self, query: str) -> list[RetrievalItem]:
        normalized = query.strip().lower()
        if not normalized:
            return []

        bm25_hits = self.hybrid_retriever.bm25_search(query, self.config.bm25_top_k * 2)
        exact_hits: list[RetrievalItem] = []
        for item in bm25_hits:
            source = str(item.document.metadata.get("source", "")).lower()
            content = item.document.page_content.lower()
            if normalized in source or normalized in content:
                exact_hits.append(
                    RetrievalItem(
                        document=item.document,
                        score=float(item.score),
                        stage="exact",
                    )
                )
        return exact_hits

    def _priority_history_hits(
        self,
        query: str,
        candidates: list[RetrievalItem],
        *,
        limit: int,
    ) -> list[RetrievalItem]:
        if limit <= 0 or not self._is_history_query(query):
            return []

        fact_terms = (
            "成立",
            "创立",
            "创建",
            "开业",
            "筹建",
            "注册",
            "发起",
            "起步",
            "起源",
            "缘起",
            "初创",
            "初期",
            "发展历程",
            "大事记",
            "注册资本",
            "创始",
            "团队",
            "地点",
            "时间",
            "搬迁",
            "移师",
            "落户",
            "开办",
            "办公室",
            "实验室",
            "基地",
            "厂房",
            "园区",
            "租房",
            "租了",
            "宿舍",
            "资金",
            "投资",
            "条件简陋",
            "开干",
            "带领",
            "伙伴",
            "加入",
            "入职",
            "正式加入",
            "加盟",
            "任职",
            "就职",
            "离职",
            "离开",
            "来公司",
            "来到公司",
            "纳税",
            "营收",
            "收入",
            "产值",
            "万元",
            "亿元",
            "平方米",
            "面积",
            "GMP",
            "验收",
            "认证",
            "资质",
            "第几家",
            "第一家",
            "首家",
        )
        entity_terms = self._extract_entity_terms(query)
        # If extraction failed (returned the whole query as one token), treat as no entity filter
        if entity_terms and len(entity_terms) == 1 and len(entity_terms[0]) >= len(query) - 2:
            entity_terms = []
        # Filter out multi-word phrases (>4 chars) — they won't match verbatim in chunk text
        entity_terms = [t for t in entity_terms if len(t) <= 4]
        scored: list[tuple[int, int, int, float, RetrievalItem]] = []

        for item in candidates:
            metadata = item.document.metadata or {}
            meta_text = "\n".join(
                str(metadata.get(key, ""))
                for key in ("source", "file_name", "relative_path", "chunk_title", "chapter", "section")
            )
            text = f"{item.document.page_content}\n{meta_text}"

            entity_score = sum(1 for term in entity_terms if term and term in text)
            # Only skip if BOTH entity and fact/date miss; a strong fact match compensates
            fact_score_early = sum(1 for term in fact_terms if term in text)
            date_score_early = len(re.findall(r"\d{4}年|\d{4}[./-]\d{1,2}|\d{1,2}月\d{1,2}日", text))
            if entity_terms and entity_score <= 0 and fact_score_early <= 0 and date_score_early <= 0:
                continue

            fact_score = fact_score_early
            date_score = date_score_early
            if fact_score <= 0 and date_score <= 0:
                continue

            scored.append((entity_score, fact_score, date_score, float(item.score), item))

        scored.sort(key=lambda row: row[:4], reverse=True)
        return [item for *_, item in scored[:limit]]

    @staticmethod
    def _is_history_query(query: str) -> bool:
        terms = ("创建", "成立", "创立", "开创", "开业", "筹建", "注册", "缘起", "由来", "发展历程", "历史", "过程",
                 "加入", "入职", "加盟", "任职", "就职", "离职", "离开", "什么时候来", "什么时候加入",
                 "纳税", "营收", "收入", "利润", "产值", "销售额", "多少万", "多少亿", "多少元",
                 "面积", "平方米", "多少平", "几万平",
                 "GMP", "验收", "认证", "资质", "第几家", "第一家", "首家")
        return any(term in query for term in terms)

    @staticmethod
    def _extract_entity_terms(query: str) -> list[str]:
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
            # generic query words that aren't useful entities
            "文中",
            "提到",
            "根据",
            "请问",
            "公司",
            "多少",
            "正式",
        )

        try:
            import jieba
            tokens = [t for t in jieba.cut(query) if len(t) >= 2 and t not in stopwords]
            terms: list[str] = []
            for t in tokens:
                if t not in terms:
                    terms.append(t)
            return terms[:8]
        except Exception:
            pass

        cleaned = query
        for word in stopwords:
            cleaned = cleaned.replace(word, " ")

        terms = []
        for token in re.findall(r"[\u4e00-\u9fffA-Za-z0-9_-]{2,}", cleaned):
            if token not in terms:
                terms.append(token)
        return terms[:8]

    @staticmethod
    def _merge_priority_hits(
        priority_hits: list[RetrievalItem],
        results: list[RetrievalItem],
        top_k: int,
    ) -> list[RetrievalItem]:
        if not priority_hits:
            return results[:top_k]

        merged: list[RetrievalItem] = []
        seen: set[str] = set()
        for item in [*priority_hits, *results]:
            key = str(item.document.metadata.get("chunk_id") or hash(item.document.page_content))
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
            if len(merged) >= top_k:
                break
        return merged

    @classmethod
    def _limit_unique_hits(
        cls,
        results: list[RetrievalItem],
        top_k: int,
    ) -> list[RetrievalItem]:
        if top_k <= 0:
            return []

        limited: list[RetrievalItem] = []
        seen: set[str] = set()
        for item in results:
            key = cls._item_key(item)
            if key in seen:
                continue
            seen.add(key)
            limited.append(item)
            if len(limited) >= top_k:
                break
        return limited

    def _rrf_fuse_query_results(
        self,
        query_results: list[list[RetrievalItem]],
    ) -> list[RetrievalItem]:
        fused_scores: dict[str, float] = {}
        doc_map: dict[str, RetrievalItem] = {}

        for query_rank, results in enumerate(query_results, start=1):
            query_weight = 1.0 if query_rank == 1 else 0.95
            for rank, item in enumerate(results, start=1):
                key = self._item_key(item)
                score = query_weight / (self.config.rrf_k + rank)
                fused_scores[key] = fused_scores.get(key, 0.0) + score
                existing = doc_map.get(key)
                if existing is None or float(item.score) > float(existing.score):
                    doc_map[key] = item

        ranked = sorted(fused_scores.items(), key=lambda row: row[1], reverse=True)
        return [
            RetrievalItem(
                document=doc_map[key].document,
                score=score,
                stage="multi_query",
            )
            for key, score in ranked
        ]

    def _parent_context_hits(
        self,
        candidates: list[RetrievalItem],
        *,
        limit: int,
    ) -> list[RetrievalItem]:
        if limit <= 0 or not candidates:
            return []

        if self.config.enable_parent_child_chunking:
            parent_hits = self._fetch_parent_chunks(candidates, limit)
            if parent_hits:
                return parent_hits

        grouped: dict[str, list[RetrievalItem]] = {}
        for item in candidates:
            grouped.setdefault(self._parent_key(item), []).append(item)

        anchors = candidates[: min(len(candidates), max(1, limit * 2))]
        selected: list[RetrievalItem] = []
        seen: set[str] = set()

        for anchor in anchors:
            siblings = grouped.get(self._parent_key(anchor), [])
            if len(siblings) <= 1:
                continue

            anchor_index = self._chunk_order(anchor)
            ordered = sorted(
                siblings,
                key=lambda item: (
                    abs(self._chunk_order(item) - anchor_index),
                    -float(item.score),
                ),
            )
            for sibling in ordered:
                sibling_key = self._item_key(sibling)
                if sibling_key in seen:
                    continue
                selected.append(sibling)
                seen.add(sibling_key)
                if len(selected) >= limit:
                    return selected

        return selected

    def _fetch_parent_chunks(
        self,
        candidates: list[RetrievalItem],
        limit: int,
    ) -> list[RetrievalItem]:
        parent_ids: dict[str, float] = {}
        for item in candidates:
            pid = str(item.document.metadata.get("parent_chunk_id", "")).strip()
            if not pid:
                continue
            if item.document.metadata.get("chunk_type") != "child":
                continue
            if pid not in parent_ids or float(item.score) > parent_ids[pid]:
                parent_ids[pid] = float(item.score)

        if not parent_ids:
            return []

        try:
            parent_collection = self.config.collection_name + "_parents"
            client = chromadb.PersistentClient(path=str(self.config.chroma_persist_dir))
            collection = client.get_collection(parent_collection)

            sorted_pids = sorted(parent_ids.items(), key=lambda x: x[1], reverse=True)[:limit]
            target_ids = [pid for pid, _ in sorted_pids]

            results = collection.get(
                where={"parent_chunk_id": {"$in": target_ids}},
                include=["documents", "metadatas"],
            )
            if not results or not results.get("documents"):
                return []

            from langchain_core.documents import Document

            parent_hits: list[RetrievalItem] = []
            for doc_text, meta in zip(results["documents"], results["metadatas"]):
                if not doc_text:
                    continue
                pid = meta.get("parent_chunk_id", "")
                parent_hits.append(
                    RetrievalItem(
                        document=Document(page_content=doc_text, metadata=meta),
                        score=parent_ids.get(pid, 0.0),
                        stage="parent_expansion",
                    )
                )

            return parent_hits[:limit]
        except Exception as exc:
            logger = get_logger(__name__)
            logger.debug("父块检索失败: %s", exc)
            return []

    @staticmethod
    def _parent_key(item: RetrievalItem) -> str:
        metadata = item.document.metadata or {}

        parent_id = str(metadata.get("parent_chunk_id", "")).strip()
        if parent_id:
            return parent_id

        source = str(metadata.get("source", "unknown"))
        page = str(metadata.get("page", "na"))
        chapter = str(metadata.get("chapter", "")).strip()
        section = str(metadata.get("section", "")).strip()
        header_chain = str(metadata.get("header_chain", "")).strip()
        parent_title = str(metadata.get("parent_chunk_title", "")).strip()
        return " | ".join([source, page, chapter, section, header_chain, parent_title])

    @staticmethod
    def _chunk_order(item: RetrievalItem) -> int:
        metadata = item.document.metadata or {}
        value = metadata.get("chunk_index")
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _item_key(item: RetrievalItem) -> str:
        metadata = item.document.metadata or {}
        key = metadata.get("chunk_id")
        if key:
            return str(key)
        return str(hash(item.document.page_content))

    @staticmethod
    def _unique(items: list[str]) -> list[str]:
        seen: set[str] = set()
        output: list[str] = []
        for item in items:
            normalized = item.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            output.append(normalized)
        return output

