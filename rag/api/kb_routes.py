"""知识库管理 API 路由。

提供知识库的 CRUD 操作和按知识库索引的 API 端点。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request, UploadFile, status
from pydantic import BaseModel, Field

from rag.api.auth import ApiKeyAuthenticator
from rag.api.settings import ApiSettings
from rag.desensitization import DesensitizationRequiredError, validate_desensitized_source_dir
from rag.api.models import (
    IndexJobResult,
    IndexJobSummary,
    KnowledgeBaseDocumentView,
    KnowledgeBaseDocumentsView,
    KnowledgeBaseSourceStat,
    KnowledgeBaseStatsView,
    KnowledgeBaseBookStat,
)
from rag.indexing.vector_store import create_chroma_settings
from rag.knowledge_base import BUILTIN_TEMPLATES, KnowledgeBaseManager
from rag.service import RagService
from rag.utils.logger import get_logger

logger = get_logger(__name__)


# ---- 请求/响应模型 ----

class CreateKBRequest(BaseModel):
    """创建知识库请求。"""
    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$",
                    description="知识库 ID（仅允许字母、数字、下划线、短横线）")
    name: str = Field(..., min_length=1, max_length=200, description="显示名称")
    description: str = Field(default="", max_length=1000, description="描述")
    source_dir: str = Field(default="", description="数据源目录路径")
    template_id: str = Field(default="", description="知识库模板 ID（general/tech_doc/faq/legal/paper）")
    dedup_enabled: bool = Field(default=False, description="是否启用跨库去重")


class UpdateKBRequest(BaseModel):
    """更新知识库请求。"""
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=1000)
    source_dir: Optional[str] = Field(default=None)
    allowed_api_keys: Optional[list[str]] = Field(default=None, description="绑定的 API Key 列表")
    dedup_enabled: Optional[bool] = Field(default=None, description="是否启用跨库去重")


class KBView(BaseModel):
    """知识库视图（API 响应）。"""
    id: str
    name: str
    description: str
    source_dir: str
    collection: str
    doc_count: int
    chunk_count: int
    status: str
    created_at: str
    updated_at: str
    allowed_api_keys: list[str] = []
    retrieval_config: dict = {}
    chunking_config: dict = {}
    template_id: str = ""
    dedup_enabled: bool = False


class KBIndexRequest(BaseModel):
    """知识库索引请求。"""
    source_dir: Optional[str] = Field(default=None, description="覆盖知识库默认的数据源目录")
    mode: Literal["full", "incremental"] = Field(default="full", description="索引模式")
    recreate: bool = Field(default=True, description="全量模式下是否重建集合")
    enable_llm_extraction: Optional[bool] = Field(
        default=None,
        description="是否为本次知识库索引启用 LLM 元数据抽取；None 表示跟随系统配置",
    )


class KBLocalImportRequest(BaseModel):
    """从服务器本机路径导入文件或目录。"""
    path: str = Field(..., min_length=1, description="服务器本机上的文件或目录路径")
    auto_index: bool = Field(default=False, description="导入后是否自动提交索引任务")


# ---- 路由工厂 ----

def create_kb_router(
    rag_service: RagService,
    authenticator: ApiKeyAuthenticator,
    settings: ApiSettings,
) -> APIRouter:
    """创建知识库管理路由。"""

    router = APIRouter(prefix="/v1/knowledge-bases", tags=["knowledge-bases"])
    kb_mgr = rag_service.kb_manager

    def _ensure_desensitized_source_allowed(source_path: Path) -> None:
        if not settings.require_desensitized_source:
            return
        try:
            validate_desensitized_source_dir(source_path)
        except DesensitizationRequiredError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _to_view(kb) -> KBView:
        return KBView(
            id=kb.id,
            name=kb.name,
            description=kb.description,
            source_dir=kb.source_dir,
            collection=kb.collection,
            doc_count=kb.doc_count,
            chunk_count=kb.chunk_count,
            status=kb.status,
            created_at=kb.created_at,
            updated_at=kb.updated_at or "",
            allowed_api_keys=kb.allowed_api_keys,
            retrieval_config=kb.retrieval_config,
            chunking_config=kb.chunking_config,
            template_id=kb.template_id,
            dedup_enabled=kb.dedup_enabled,
        )

    def _book_name_from_metadata(meta: dict[str, Any] | None) -> str:
        """从分块元数据推断书籍名。

        当前生产数据通常以 /data 或 /kb_data 下一级目录表示一本书；如果没有
        relative_path，则从 source 里去掉挂载根前缀后再取一级目录。
        """
        meta = meta or {}
        raw_path = str(meta.get("relative_path") or "").strip()
        if not raw_path:
            raw_path = str(meta.get("source") or "").strip()

        normalized = raw_path.replace("\\", "/").strip()
        for marker in ("/kb_data/", "/data/"):
            if marker in normalized:
                normalized = normalized.split(marker, 1)[1]
                break
        normalized = normalized.strip("/")

        parts = [part for part in normalized.split("/") if part]
        if parts and parts[0] in {"data", "kb_data"}:
            parts = parts[1:]
        if len(parts) >= 2:
            return parts[0]
        if len(parts) == 1:
            return Path(parts[0]).stem or parts[0]
        return "(未知书籍)"

    def _resolve_source_dir(source_dir: str) -> Path:
        """解析知识库索引目录，兼容容器内的相对 `data`/`kb_data` 路径。"""
        raw_path = Path(source_dir).expanduser()
        candidates = [raw_path]

        if not raw_path.is_absolute():
            parts = raw_path.parts
            if parts and parts[0] == "data":
                candidates.append(Path("/data", *parts[1:]))
            if parts and parts[0] == "kb_data":
                candidates.append(rag_service.config.kb_data_root.joinpath(*parts[1:]))

        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.exists() and resolved.is_dir():
                return resolved

        return candidates[-1].resolve()

    def _resolve_local_import_path(raw: str) -> Path:
        """解析服务器本机导入路径。

        Web 界面运行在容器内，宿主机的 /home/doctor/rag_app/data 和
        /home/doctor/rag_app/kb_data 分别对应容器内 /data 和 /kb_data。
        这里兼容用户直接粘贴宿主机路径的常见情况。
        """
        raw_path = Path(raw).expanduser()
        candidates = [raw_path]
        if not raw_path.is_absolute():
            parts = raw_path.parts
            if parts and parts[0] == "data":
                candidates.append(Path("/data", *parts[1:]))
            if parts and parts[0] == "kb_data":
                candidates.append(rag_service.config.kb_data_root.joinpath(*parts[1:]))
        else:
            for host_root, container_root in (
                (Path("/home/doctor/rag_app/data"), Path("/data")),
                (Path("/home/doctor/rag_app/kb_data"), rag_service.config.kb_data_root),
            ):
                try:
                    rel = raw_path.relative_to(host_root)
                    candidates.append(container_root / rel)
                except ValueError:
                    pass
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.exists():
                return resolved
        return candidates[0].resolve()

    def _ensure_kb_source_dir(kb_id: str, kb) -> Path:
        """获取或创建知识库源文件目录。"""
        if kb.source_dir:
            dest_root = _resolve_source_dir(kb.source_dir)
        else:
            dest_root = rag_service.config.kb_data_root / kb_id
            kb_mgr.update(kb_id, source_dir=str(dest_root))
        dest_root.mkdir(parents=True, exist_ok=True)
        return dest_root

    # ---- 固定路径端点（必须在 /{kb_id} 之前注册） ----

    @router.post("/auto-route")
    def auto_route_query(
        payload: dict,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KnowledgeBaseDocumentsView:
        """智能路由：根据查询自动选择最相关的知识库。"""
        authenticator.authorize(x_api_key)
        query = payload.get("query", "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="query 不能为空")
        top_n = payload.get("top_n", 3)
        kb_ids = kb_mgr.auto_route(query, api_key=x_api_key, top_n=top_n)
        return {"query": query, "routed_kb_ids": kb_ids}

    @router.get("/templates", response_model=list[dict])
    def list_templates() -> list[dict]:
        """列出可用的知识库模板。"""
        return [tmpl.to_dict() for tmpl in BUILTIN_TEMPLATES.values()]

    # ---- CRUD ----

    @router.post("", response_model=KBView, status_code=status.HTTP_201_CREATED)
    def create_knowledge_base(
        payload: CreateKBRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KBView:
        """创建知识库。"""
        authenticator.authorize(x_api_key)
        source_dir = payload.source_dir.strip()
        source_path = _resolve_source_dir(source_dir) if source_dir else rag_service.config.kb_data_root / payload.id
        try:
            kb = kb_mgr.create(
                kb_id=payload.id,
                name=payload.name,
                description=payload.description,
                source_dir=str(source_path),
            )
            source_path.mkdir(parents=True, exist_ok=True)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        # 应用模板参数
        updates: dict[str, Any] = {"dedup_enabled": payload.dedup_enabled}
        if payload.template_id and payload.template_id in BUILTIN_TEMPLATES:
            tmpl = BUILTIN_TEMPLATES[payload.template_id]
            updates["template_id"] = payload.template_id
            updates["chunking_config"] = {
                "chunk_size": tmpl.chunk_size,
                "chunk_overlap": tmpl.chunk_overlap,
            }
            updates["retrieval_config"] = {
                "vector_top_k": tmpl.vector_top_k,
                "bm25_top_k": tmpl.bm25_top_k,
                "hybrid_top_k": tmpl.hybrid_top_k,
                "final_top_k": tmpl.final_top_k,
                "rrf_k": tmpl.rrf_k,
                "vector_weight": tmpl.vector_weight,
                "bm25_weight": tmpl.bm25_weight,
            }
        kb = kb_mgr.update(payload.id, **updates)
        return _to_view(kb)

    @router.get("", response_model=list[KBView])
    def list_knowledge_bases(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[KBView]:
        """列出所有知识库。"""
        authenticator.authorize(x_api_key)
        return [_to_view(kb) for kb in kb_mgr.list()]

    @router.get("/{kb_id}", response_model=KBView)
    def get_knowledge_base(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KBView:
        """获取知识库详情。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        return _to_view(kb)

    @router.put("/{kb_id}", response_model=KBView)
    def update_knowledge_base(
        kb_id: str,
        payload: UpdateKBRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KBView:
        """更新知识库信息。"""
        authenticator.authorize(x_api_key)
        fields = {k: v for k, v in payload.dict(exclude_unset=True).items() if v is not None}
        if not fields:
            raise HTTPException(status_code=400, detail="没有需要更新的字段")
        try:
            kb = kb_mgr.update(kb_id, **fields)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return _to_view(kb)

    @router.delete("/{kb_id}")
    def delete_knowledge_base(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """删除知识库及其索引数据。"""
        authenticator.authorize(x_api_key)
        deleted = kb_mgr.delete(kb_id, delete_data=True)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        return {"deleted": True, "kb_id": kb_id}

    # ---- 索引操作 ----

    @router.post("/{kb_id}/index-jobs", status_code=status.HTTP_202_ACCEPTED)
    def create_kb_index_job(
        kb_id: str,
        payload: KBIndexRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> IndexJobResult:
        """对指定知识库创建索引任务。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")

        source_dir = payload.source_dir or kb.source_dir
        if not source_dir:
            raise HTTPException(status_code=400, detail="未指定数据源目录（source_dir）")

        src_path = _resolve_source_dir(source_dir)
        if not src_path.exists() or not src_path.is_dir():
            raise HTTPException(status_code=404, detail=f"数据源目录不存在: {source_dir}")

        _ensure_desensitized_source_allowed(src_path)
        source_dir = str(src_path)

        try:
            if payload.mode == "incremental":
                stats = rag_service.build_kb_index_incremental(
                    kb_id,
                    source_dir=source_dir,
                    enable_llm_extraction=payload.enable_llm_extraction,
                )
                summary = IndexJobSummary(
                    scanned_files=stats.scanned_files,
                    created_files=0,
                    updated_files=getattr(stats, "changed_files", 0),
                    deleted_files=stats.deleted_files,
                    skipped_files=0,
                    parsed_units=0,
                    chunks_added=stats.chunks_added,
                    chunks_removed=0,
                    chunks_total=stats.chunks_total,
                )
                return IndexJobResult(
                    kb_id=kb_id,
                    mode="incremental",
                    status="succeeded",
                    summary=summary,
                )
            stats = rag_service.build_kb_index(
                kb_id,
                source_dir=source_dir,
                recreate=payload.recreate,
                enable_llm_extraction=payload.enable_llm_extraction,
            )
            summary = IndexJobSummary(
                scanned_files=stats.scanned_files,
                created_files=max(0, stats.scanned_files - stats.skipped_files),
                updated_files=0,
                deleted_files=0,
                skipped_files=stats.skipped_files,
                parsed_units=stats.parsed_units,
                chunks_added=stats.chunks,
                chunks_removed=0,
                chunks_total=stats.chunks,
            )
            return IndexJobResult(
                kb_id=kb_id,
                mode="full",
                status="succeeded",
                summary=summary,
            )
        except Exception as exc:
            logger.error("知识库 '%s' 索引失败: %s", kb_id, exc)
            raise HTTPException(status_code=500, detail=str(exc))

    # ---- 知识库文档浏览 ----

    @router.get("/{kb_id}/documents")
    def list_kb_documents(
        kb_id: str,
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        source: Optional[str] = Query(default=None, description="按来源文件过滤"),
        book: Optional[str] = Query(default=None, description="按书籍/一级目录过滤"),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KnowledgeBaseDocumentsView:
        """浏览知识库中的文档分块。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")

        import chromadb
        try:
            client = chromadb.PersistentClient(
                path=str(rag_service.config.chroma_persist_dir),
                settings=create_chroma_settings(rag_service.config),
            )
            col = client.get_collection(kb.collection)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"集合 '{kb.collection}' 不存在: {exc}")

        docs = []
        total = col.count()
        if book and not source:
            matched = 0
            batch_size = 1000
            scan_offset = 0
            while True:
                batch = col.get(
                    limit=batch_size,
                    offset=scan_offset,
                    include=["documents", "metadatas"],
                )
                ids = batch.get("ids", [])
                documents = batch.get("documents", [])
                metadatas = batch.get("metadatas", [])
                if not ids:
                    break
                for doc_id, content, meta in zip(ids, documents, metadatas):
                    if _book_name_from_metadata(meta) != book:
                        continue
                    if matched >= offset and len(docs) < limit:
                        docs.append(KnowledgeBaseDocumentView(
                            id=doc_id,
                            source=(meta or {}).get("source", ""),
                            book=_book_name_from_metadata(meta),
                            snippet=(content or "")[:500],
                            metadata=meta or {},
                        ))
                    matched += 1
                scan_offset += len(ids)
                if len(ids) < batch_size:
                    break
            total = matched
        else:
            where_filter = {"source": {"$eq": source}} if source else None
            result = col.get(
                limit=limit,
                offset=offset,
                where=where_filter,
                include=["documents", "metadatas"],
            )
            for doc_id, content, meta in zip(
                result.get("ids", []),
                result.get("documents", []),
                result.get("metadatas", []),
            ):
                docs.append(KnowledgeBaseDocumentView(
                    id=doc_id,
                    source=(meta or {}).get("source", ""),
                    book=_book_name_from_metadata(meta),
                    snippet=(content or "")[:500],
                    metadata=meta or {},
                ))

        return KnowledgeBaseDocumentsView(
            kb_id=kb_id,
            collection=kb.collection,
            total=total,
            offset=offset,
            limit=limit,
            documents=docs,
        )

    @router.get("/{kb_id}/stats")
    def get_kb_stats(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> KnowledgeBaseStatsView:
        """获取知识库统计信息。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")

        import chromadb
        from collections import Counter
        try:
            client = chromadb.PersistentClient(
                path=str(rag_service.config.chroma_persist_dir),
                settings=create_chroma_settings(rag_service.config),
            )
            col = client.get_collection(kb.collection)
            total = col.count()
        except Exception:
            return KnowledgeBaseStatsView(
                kb_id=kb_id,
                status=kb.status,
                total_chunks=0,
                source_count=0,
                book_count=0,
                books=[],
                sources=[],
            )

        # 统计各来源的文档数量
        source_counter: Counter = Counter()
        book_counter: Counter = Counter()
        book_sources: dict[str, set[str]] = {}
        batch_size = 1000
        _offset = 0
        while True:
            batch = col.get(limit=batch_size, offset=_offset, include=["metadatas"])
            metas = batch.get("metadatas") or []
            if not metas:
                break
            for meta in metas:
                src = (meta or {}).get("source", "(未知)")
                book = _book_name_from_metadata(meta)
                source_counter[src] += 1
                book_counter[book] += 1
                book_sources.setdefault(book, set()).add(src)
            _offset += len(metas)
            if len(metas) < batch_size:
                break

        return KnowledgeBaseStatsView(
            kb_id=kb_id,
            status=kb.status,
            total_chunks=total,
            source_count=len(source_counter),
            book_count=len(book_counter),
            books=[
                KnowledgeBaseBookStat(
                    book_name=book,
                    chunk_count=cnt,
                    source_count=len(book_sources.get(book, set())),
                    sources=sorted(book_sources.get(book, set())),
                )
                for book, cnt in book_counter.most_common()
            ],
            sources=[
                KnowledgeBaseSourceStat(source=src, chunk_count=cnt)
                for src, cnt in source_counter.most_common()
            ],
        )

    # ---- 文件上传 ----

    @router.post("/{kb_id}/upload")
    async def upload_files_to_kb(
        kb_id: str,
        request: Request,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """上传文件到知识库。

        支持单文件、多文件和文件夹上传（通过 relative_paths 保持目录结构）。
        文件保存到知识库的 source_dir 目录中。
        """
        import json as _json

        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")

        # 确定目标目录：优先使用已有的 source_dir，否则创建默认目录
        dest_root = _ensure_kb_source_dir(kb_id, kb)

        try:
            form = await request.form(max_files=10000, max_fields=10000)
        except Exception as exc:
            logger.warning("上传表单解析失败 KB=%s: %s", kb_id, exc, exc_info=True)
            raise HTTPException(
                status_code=400,
                detail=f"上传表单解析失败: {exc}",
            ) from exc

        files = [
            item for item in form.getlist("files")
            if hasattr(item, "filename") and hasattr(item, "read")
        ]
        if not files:
            raise HTTPException(status_code=400, detail="没有收到文件字段 files，请先选择文件再上传")

        relative_paths_value = form.get("relative_paths")
        relative_paths = relative_paths_value if isinstance(relative_paths_value, str) else None
        auto_index_value = form.get("auto_index", "false")
        auto_index = str(auto_index_value).strip().lower() in {"1", "true", "yes", "y", "on"}

        # 解析相对路径（文件夹上传时前端会传递）
        rel_paths: list[str] = []
        if relative_paths:
            try:
                rel_paths = _json.loads(relative_paths)
            except (ValueError, TypeError):
                rel_paths = []

        saved_files: list[str] = []
        skipped_files: list[str] = []
        total_bytes = 0

        for idx, upload_file in enumerate(files):
            # 确定保存路径
            if rel_paths and idx < len(rel_paths) and rel_paths[idx]:
                rel = Path(rel_paths[idx])
                # 安全检查：不允许路径穿越
                try:
                    resolved_root = dest_root.resolve()
                    resolved = (dest_root / rel).resolve()
                    resolved.relative_to(resolved_root)
                except ValueError as exc:
                    # 路径穿越错误
                    logger.warning("路径穿越检测 KB=%s, file=%s, path=%s: %s", kb_id, upload_file.filename, rel, exc)
                    skipped_files.append(f"{upload_file.filename} (路径穿越)")
                    continue
                except (OSError, RuntimeError) as exc:
                    # 文件系统错误
                    logger.warning("路径解析失败 KB=%s, file=%s, path=%s: %s", kb_id, upload_file.filename, rel, exc)
                    skipped_files.append(f"{upload_file.filename} (路径无效: {type(exc).__name__})")
                    continue
                except Exception as exc:
                    # 其他未预期错误
                    logger.error("路径处理异常 KB=%s, file=%s, path=%s: %s", kb_id, upload_file.filename, rel, exc, exc_info=True)
                    skipped_files.append(f"{upload_file.filename} (路径处理失败)")
                    continue
                dest_file = dest_root / rel
            else:
                filename = upload_file.filename or f"file_{idx}"
                dest_file = dest_root / filename

            # 创建父目录
            try:
                dest_file.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.error("创建目录失败 KB=%s, dir=%s: %s", kb_id, dest_file.parent, exc)
                skipped_files.append(f"{upload_file.filename} (无法创建目录)")
                continue

            # 写入文件（分块流式，避免大文件整块读入内存）
            try:
                total_written = 0
                with dest_file.open("wb") as buffer:
                    while True:
                        chunk = await upload_file.read(1024 * 1024)
                        if not chunk:
                            break
                        buffer.write(chunk)
                        total_written += len(chunk)
                saved_files.append(str(dest_file.relative_to(dest_root)))
                total_bytes += total_written
            except OSError as exc:
                # 文件系统错误（磁盘满、权限等）
                logger.error("文件写入失败 KB=%s, file=%s, dest=%s: %s", kb_id, upload_file.filename, dest_file, exc)
                skipped_files.append(f"{upload_file.filename} (写入失败: {type(exc).__name__})")
            except Exception as exc:
                # 其他未预期错误
                logger.error("文件上传异常 KB=%s, file=%s: %s", kb_id, upload_file.filename, exc, exc_info=True)
                skipped_files.append(f"{upload_file.filename} (上传失败)")

        logger.info(
            "知识库 '%s' 上传完成: %d 文件, %d 字节, %d 跳过",
            kb_id, len(saved_files), total_bytes, len(skipped_files),
        )

        result: dict[str, Any] = {
            "kb_id": kb_id,
            "uploaded": len(saved_files),
            "skipped": len(skipped_files),
            "total_bytes": total_bytes,
            "files": saved_files,
            "dest_dir": str(dest_root),
        }
        if skipped_files:
            result["skipped_files"] = skipped_files

        # 可选：上传后自动触发索引
        if auto_index and saved_files:
            try:
                from rag.api.main import jobs as _jobs  # type: ignore
                kb_after_upload = kb_mgr.get(kb_id)
                mode = "incremental"
                if kb_after_upload is None or kb_after_upload.status not in {"ready", "indexing"}:
                    mode = "full"
                _ensure_desensitized_source_allowed(dest_root)
                record = _jobs.enqueue(kb_id=kb_id, mode=mode, source_dir=str(dest_root))
                result["index_job_id"] = record.job_id
                result["index_mode"] = mode
                result["message"] = f"已上传 {len(saved_files)} 个文件，索引任务已提交"
            except Exception as exc:
                result["index_error"] = str(exc)
                result["message"] = f"已上传 {len(saved_files)} 个文件，但自动索引失败: {exc}"
        else:
            result["message"] = f"已上传 {len(saved_files)} 个文件"

        return result

    @router.post("/{kb_id}/import-local")
    def import_local_path_to_kb(
        kb_id: str,
        payload: KBLocalImportRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """从服务器本机路径导入文件或目录到知识库。

        这是服务端本地导入，不读取浏览器所在电脑的本地路径。局域网电脑上的文件
        仍应使用普通“选择文件”上传。
        """
        import shutil

        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")

        source_path = _resolve_local_import_path(payload.path)
        if not source_path.exists():
            raise HTTPException(status_code=404, detail=f"本地路径不存在: {payload.path}")
        if not source_path.is_file() and not source_path.is_dir():
            raise HTTPException(status_code=400, detail=f"本地路径不是文件或目录: {payload.path}")

        dest_root = _ensure_kb_source_dir(kb_id, kb)
        resolved_dest_root = dest_root.resolve()
        resolved_source = source_path.resolve()

        saved_files: list[str] = []
        skipped_files: list[str] = []
        total_bytes = 0

        def record_existing(path: Path) -> None:
            nonlocal total_bytes
            if path.is_file():
                saved_files.append(str(path.resolve().relative_to(resolved_dest_root)))
                total_bytes += path.stat().st_size
                return
            for item in path.rglob("*"):
                if item.is_file():
                    saved_files.append(str(item.resolve().relative_to(resolved_dest_root)))
                    total_bytes += item.stat().st_size

        def copy_one_file(src_file: Path, rel: Path) -> None:
            nonlocal total_bytes
            try:
                target = (dest_root / rel).resolve()
                target.relative_to(resolved_dest_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                if src_file.resolve() == target:
                    saved_files.append(str(target.relative_to(resolved_dest_root)))
                    total_bytes += target.stat().st_size
                    return
                shutil.copy2(src_file, target)
                saved_files.append(str(target.relative_to(resolved_dest_root)))
                total_bytes += target.stat().st_size
            except Exception as exc:
                logger.warning("本地导入文件失败 KB=%s, src=%s, rel=%s: %s", kb_id, src_file, rel, exc)
                skipped_files.append(f"{src_file} ({type(exc).__name__})")

        try:
            if resolved_source == resolved_dest_root or resolved_source.is_relative_to(resolved_dest_root):
                record_existing(resolved_source)
            elif source_path.is_file():
                copy_one_file(source_path, Path(source_path.name))
            else:
                if resolved_dest_root.is_relative_to(resolved_source):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "不能导入知识库目录的父目录，避免递归复制自身。"
                            "请填具体文件或子目录，例如 /data/某个文件.md 或 /data/某个子目录"
                        ),
                    )
                base = Path(source_path.name)
                for item in source_path.rglob("*"):
                    if item.is_file():
                        copy_one_file(item, base / item.relative_to(source_path))
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("本地路径导入失败 KB=%s, path=%s: %s", kb_id, payload.path, exc, exc_info=True)
            raise HTTPException(status_code=500, detail=f"本地路径导入失败: {exc}") from exc

        logger.info(
            "知识库 '%s' 本地导入完成: path=%s, %d 文件, %d 字节, %d 跳过",
            kb_id, source_path, len(saved_files), total_bytes, len(skipped_files),
        )

        result: dict[str, Any] = {
            "kb_id": kb_id,
            "uploaded": len(saved_files),
            "skipped": len(skipped_files),
            "total_bytes": total_bytes,
            "files": saved_files,
            "source_path": str(source_path),
            "dest_dir": str(dest_root),
        }
        if skipped_files:
            result["skipped_files"] = skipped_files

        if payload.auto_index and saved_files:
            try:
                from rag.api.main import jobs as _jobs  # type: ignore
                kb_after_import = kb_mgr.get(kb_id)
                mode = "incremental"
                if kb_after_import is None or kb_after_import.status not in {"ready", "indexing"}:
                    mode = "full"
                _ensure_desensitized_source_allowed(dest_root)
                record = _jobs.enqueue(kb_id=kb_id, mode=mode, source_dir=str(dest_root))
                result["index_job_id"] = record.job_id
                result["index_mode"] = mode
                result["message"] = f"已从本地导入 {len(saved_files)} 个文件，索引任务已提交"
            except Exception as exc:
                result["index_error"] = str(exc)
                result["message"] = f"已从本地导入 {len(saved_files)} 个文件，但自动索引失败: {exc}"
        else:
            result["message"] = f"已从本地导入 {len(saved_files)} 个文件"

        return result

    @router.get("/{kb_id}/files")
    def list_kb_files(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """列出知识库 source_dir 中的文件。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        if not kb.source_dir:
            return {"kb_id": kb_id, "files": [], "total": 0}

        src = _resolve_source_dir(kb.source_dir)
        if not src.exists():
            return {"kb_id": kb_id, "files": [], "total": 0}

        file_list = []
        for f in sorted(src.rglob("*")):
            if f.is_file():
                file_list.append({
                    "path": str(f.relative_to(src)),
                    "size": f.stat().st_size,
                    "modified": f.stat().st_mtime,
                })
        return {"kb_id": kb_id, "files": file_list, "total": len(file_list)}

    @router.delete("/{kb_id}/files/{file_path:path}")
    def delete_kb_file(
        kb_id: str,
        file_path: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """删除知识库中的指定文件。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        if not kb.source_dir:
            raise HTTPException(status_code=400, detail="知识库未设置数据源目录")

        src = _resolve_source_dir(kb.source_dir)
        target = (src / file_path).resolve()
        # 安全检查
        if not str(target).startswith(str(src.resolve())):
            raise HTTPException(status_code=400, detail="非法路径")
        if not target.exists():
            raise HTTPException(status_code=404, detail="文件不存在")

        target.unlink()
        return {"deleted": True, "file": file_path}

    # ---- Per-KB 设置端点 ----

    @router.get("/{kb_id}/settings/retrieval")
    def get_kb_retrieval_settings(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """获取知识库的检索参数。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        # 合并全局默认值与 per-KB 覆盖
        cfg = rag_service.config
        defaults = {
            "vector_top_k": cfg.vector_top_k,
            "bm25_top_k": cfg.bm25_top_k,
            "hybrid_top_k": cfg.hybrid_top_k,
            "final_top_k": cfg.final_top_k,
            "rrf_k": cfg.rrf_k,
            "vector_weight": cfg.vector_weight,
            "bm25_weight": cfg.bm25_weight,
        }
        defaults.update(kb.retrieval_config)
        return defaults

    @router.put("/{kb_id}/settings/retrieval")
    def update_kb_retrieval_settings(
        kb_id: str,
        payload: dict,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """更新知识库的检索参数。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        allowed = {"vector_top_k", "bm25_top_k", "hybrid_top_k", "final_top_k",
                   "rrf_k", "vector_weight", "bm25_weight"}
        new_config = dict(kb.retrieval_config)
        updated = {}
        for k, v in payload.items():
            if k in allowed and v is not None:
                new_config[k] = v
                updated[k] = v
        kb_mgr.update(kb_id, retrieval_config=new_config)
        # 清除该 KB 的检索管道缓存（线程安全）
        with rag_service._kb_cache_lock:
            rag_service._kb_retrieval_cache.pop(kb_id, None)
        return {"updated": updated, "message": "检索参数已保存"}

    @router.get("/{kb_id}/settings/chunking")
    def get_kb_chunking_settings(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """获取知识库的分块参数。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        cfg = rag_service.config
        defaults = {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "enable_parent_child_chunking": cfg.enable_parent_child_chunking,
            "parent_chunk_size": cfg.parent_chunk_size,
            "child_chunk_size": cfg.child_chunk_size,
            "child_chunk_overlap": cfg.child_chunk_overlap,
        }
        defaults.update(kb.chunking_config)
        return defaults

    @router.put("/{kb_id}/settings/chunking")
    def update_kb_chunking_settings(
        kb_id: str,
        payload: dict,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """更新知识库的分块参数。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        allowed = {
            "chunk_size",
            "chunk_overlap",
            "enable_parent_child_chunking",
            "parent_chunk_size",
            "child_chunk_size",
            "child_chunk_overlap",
        }
        new_config = dict(kb.chunking_config)
        updated = {}
        for k, v in payload.items():
            if k in allowed and v is not None:
                new_config[k] = v
                updated[k] = v
        kb_mgr.update(kb_id, chunking_config=new_config)
        return {"updated": updated, "message": "分块参数已保存"}

    # ---- API Key 绑定 ----

    @router.put("/{kb_id}/api-keys")
    def update_kb_api_keys(
        kb_id: str,
        payload: dict,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """更新知识库的 API Key 绑定列表。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        keys = payload.get("allowed_api_keys", [])
        if not isinstance(keys, list):
            raise HTTPException(status_code=400, detail="allowed_api_keys 必须是列表")
        kb_mgr.update(kb_id, allowed_api_keys=keys)
        return {"kb_id": kb_id, "allowed_api_keys": keys}

    @router.get("/{kb_id}/api-keys")
    def get_kb_api_keys(
        kb_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict[str, Any]:
        """获取知识库的 API Key 绑定列表。"""
        authenticator.authorize(x_api_key)
        kb = kb_mgr.get(kb_id)
        if kb is None:
            raise HTTPException(status_code=404, detail=f"知识库 '{kb_id}' 不存在")
        return {"kb_id": kb_id, "allowed_api_keys": kb.allowed_api_keys}

    return router
