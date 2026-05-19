"""知识库管理器。

提供知识库的 CRUD 操作和 JSON 文件持久化。
线程安全：所有写操作加锁。
"""

from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

from rag.config import RagConfig
from rag.indexing.vector_store import create_chroma_settings
from rag.knowledge_base.models import KBStatus, KnowledgeBase
from rag.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_KB_ID = "default"


class KnowledgeBaseManager:
    """知识库 CRUD 管理器（JSON 持久化）。"""

    def __init__(self, config: RagConfig, metadata_path: str | Path | None = None) -> None:
        self._config = config
        self._path = Path(metadata_path or config.chroma_persist_dir.parent / "knowledge_bases.json")
        self._lock = threading.Lock()
        self._kbs: dict[str, KnowledgeBase] = {}
        self._load()

    # ---- 读操作 ----

    def list(self) -> list[KnowledgeBase]:
        return list(self._kbs.values())

    def get(self, kb_id: str) -> KnowledgeBase | None:
        return self._kbs.get(kb_id)

    def exists(self, kb_id: str) -> bool:
        return kb_id in self._kbs

    # ---- 写操作 ----

    def create(
        self,
        kb_id: str,
        name: str,
        description: str = "",
        source_dir: str = "",
    ) -> KnowledgeBase:
        """创建新知识库。

        Raises:
            ValueError: kb_id 已存在时抛出。
        """
        with self._lock:
            if kb_id in self._kbs:
                raise ValueError(f"知识库 '{kb_id}' 已存在")
            kb = KnowledgeBase(
                id=kb_id,
                name=name,
                description=description,
                source_dir=source_dir,
            )
            self._kbs[kb_id] = kb
            self._save()
            logger.info("创建知识库: %s (%s)", kb_id, name)
            return kb

    def update(self, kb_id: str, **fields: Any) -> KnowledgeBase:
        """更新知识库字段。

        Raises:
            KeyError: kb_id 不存在时抛出。
        """
        with self._lock:
            kb = self._kbs.get(kb_id)
            if kb is None:
                raise KeyError(f"知识库 '{kb_id}' 不存在")
            allowed = {"name", "description", "source_dir", "doc_count",
                       "chunk_count", "status", "updated_at", "extra",
                       "allowed_api_keys", "retrieval_config", "chunking_config",
                       "template_id", "dedup_enabled"}
            for key, value in fields.items():
                if key in allowed:
                    setattr(kb, key, value)
            self._save()
            return kb

    def set_status(self, kb_id: str, status: KBStatus, **extra_fields: Any) -> None:
        """更新知识库状态（索引流程中调用）。"""
        fields: dict[str, Any] = {"status": status}
        if status == "ready":
            fields["updated_at"] = datetime.now(timezone.utc).isoformat()
        fields.update(extra_fields)
        self.update(kb_id, **fields)

    def delete(self, kb_id: str, *, delete_data: bool = True) -> bool:
        """删除知识库及其索引数据。

        Args:
            kb_id: 知识库 ID。
            delete_data: 是否同时删除 ChromaDB 集合和 BM25 文件。

        Returns:
            True 表示删除成功，False 表示不存在。
        """
        with self._lock:
            kb = self._kbs.pop(kb_id, None)
            if kb is None:
                return False
            self._save()

        if delete_data:
            self._delete_index_data(kb)

        logger.info("删除知识库: %s", kb_id)
        return True

    # ---- 辅助方法 ----

    def ensure_default(self) -> KnowledgeBase:
        """确保 default 知识库存在（兼容旧版单知识库）。"""
        if self.exists(DEFAULT_KB_ID):
            return self._kbs[DEFAULT_KB_ID]
        return self.create(
            kb_id=DEFAULT_KB_ID,
            name="默认知识库",
            description="系统默认知识库（兼容旧版单知识库数据）",
            source_dir="/data",
        )

    def resolve_kb_ids(self, kb_ids: list[str] | None) -> list[str]:
        """解析知识库 ID 列表。

        - None / 空列表 → 返回所有 ready 状态的知识库 ID
        - 非空列表 → 原样返回（调用方需验证合法性）
        """
        if kb_ids:
            return kb_ids
        return [kb.id for kb in self._kbs.values() if kb.status == "ready"]

    def get_kb_config(self, kb: KnowledgeBase) -> RagConfig:
        """基于知识库元数据派生一份独立的 RagConfig（覆盖 collection、bm25 路径和 per-KB 参数）。"""
        import copy
        cfg = copy.copy(self._config)
        cfg.collection_name = kb.collection
        cfg.bm25_index_path = (self._config.chroma_persist_dir.parent / "bm25" / f"{kb.id}.pkl").resolve()
        # 应用 per-KB 检索参数覆盖
        for key, val in kb.retrieval_config.items():
            if hasattr(cfg, key) and val is not None:
                setattr(cfg, key, type(getattr(cfg, key))(val))
        # 应用 per-KB 分块参数覆盖
        for key, val in kb.chunking_config.items():
            if hasattr(cfg, key) and val is not None:
                setattr(cfg, key, type(getattr(cfg, key))(val))
        return cfg

    # ---- 权限隔离 ----

    def filter_by_api_key(self, api_key: str | None) -> list[KnowledgeBase]:
        """返回指定 API Key 有权访问的知识库列表。

        如果知识库的 allowed_api_keys 为空列表，则对所有 key 开放。
        """
        results = []
        for kb in self._kbs.values():
            if not kb.allowed_api_keys:
                results.append(kb)
            elif api_key and api_key in kb.allowed_api_keys:
                results.append(kb)
        return results

    def resolve_kb_ids_for_key(self, kb_ids: list[str] | None, api_key: str | None) -> list[str]:
        """结合权限隔离解析知识库 ID 列表。"""
        allowed = {kb.id for kb in self.filter_by_api_key(api_key)}
        if kb_ids:
            return [kid for kid in kb_ids if kid in allowed]
        return [kid for kid in allowed if self._kbs.get(kid, None) and self._kbs[kid].status == "ready"]

    # ---- 智能路由 ----

    def auto_route(
        self,
        query: str,
        api_key: str | None = None,
        top_n: int = 3,
        threshold: float = 0.3,
    ) -> list[str]:
        """根据查询自动选择最相关的知识库（基于描述 embedding 相似度）。

        使用知识库的 name + description 作为描述文本，与 query 计算余弦相似度，
        返回得分最高的知识库 ID 列表。

        Args:
            query: 用户查询。
            api_key: 调用者的 API Key（用于权限过滤）。
            top_n: 最多返回的知识库数量。
            threshold: 最低相似度阈值。

        Returns:
            排序后的知识库 ID 列表。
        """
        candidates = self.filter_by_api_key(api_key)
        ready = [kb for kb in candidates if kb.status == "ready"]
        if not ready:
            return []
        if len(ready) <= top_n:
            return [kb.id for kb in ready]

        # 尝试使用 embedding 计算相似度
        try:
            from rag.indexing.vector_store import create_embeddings
            embedder = create_embeddings(self._config)
            query_vec = embedder.embed_query(query)
            descriptions = [f"{kb.name}: {kb.description}" for kb in ready]
            desc_vecs = embedder.embed_documents(descriptions)

            import math
            def cosine_sim(a, b):
                dot = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a))
                nb = math.sqrt(sum(x * x for x in b))
                return dot / (na * nb) if na and nb else 0.0

            scored = [
                (ready[i].id, cosine_sim(query_vec, desc_vecs[i]))
                for i in range(len(ready))
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            return [kid for kid, score in scored[:top_n] if score >= threshold]
        except Exception as exc:
            logger.warning("智能路由 embedding 失败，回退到全部知识库: %s", exc)
            return [kb.id for kb in ready[:top_n]]

    # ---- 持久化 ----

    def _load(self) -> None:
        if not self._path.exists():
            self._kbs = {}
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._kbs = {
                item["id"]: KnowledgeBase.from_dict(item)
                for item in data
                if isinstance(item, dict) and "id" in item
            }
            logger.info("加载 %d 个知识库配置: %s", len(self._kbs), self._path)
        except Exception as exc:
            logger.warning("加载知识库配置失败: %s", exc)
            self._kbs = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = [kb.to_dict() for kb in self._kbs.values()]
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def _delete_index_data(self, kb: KnowledgeBase) -> None:
        """删除 ChromaDB 集合和 BM25 索引文件。"""
        # 删除 ChromaDB 集合
        try:
            client = chromadb.PersistentClient(
                path=str(self._config.chroma_persist_dir),
                settings=create_chroma_settings(self._config),
            )
            client.delete_collection(kb.collection)
            logger.info("已删除 ChromaDB 集合: %s", kb.collection)
        except Exception as exc:
            logger.warning("删除 ChromaDB 集合 %s 失败: %s", kb.collection, exc)

        # 删除 BM25 索引文件
        bm25_file = Path(kb.bm25_path)
        if not bm25_file.is_absolute():
            bm25_file = (self._config.chroma_persist_dir.parent / "bm25" / f"{kb.id}.pkl").resolve()
        if bm25_file.exists():
            bm25_file.unlink()
            logger.info("已删除 BM25 索引: %s", bm25_file)
