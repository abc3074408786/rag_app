"""
FastAPI 应用主入口模块

本模块是 RAG 系统 FastAPI 服务的核心入口，负责：
- 创建和配置 FastAPI 应用实例
- 注册所有 API 路由端点（健康检查、索引任务管理、问答、元数据查询等）
- 集成认证、审计日志、后台任务管理等中间件组件
- 管理应用生命周期（启动/关闭）
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests as _requests
from fastapi import FastAPI, Header, HTTPException, Query, status
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from rag import RagService, load_config
from rag.api.audit import AuditLogger
from rag.api.auth import ApiKeyAuthenticator
from rag.api.jobs import IndexJobManager
from rag.api.models import (
    AdvancedRagSettingsUpdate,
    AskRequest,
    AskResponse,
    ChunkingSettingsUpdate,
    CreateIndexJobRequest,
    IndexJobView,
    ModelSettingsUpdate,
    RetrievedChunk,
    RetrievalSettingsUpdate,
)
from rag.api.kb_routes import create_kb_router
from rag.api.openai_compat import create_openai_router
from rag.api.settings import ApiSettings, load_api_settings
from rag.desensitization import DesensitizationRequiredError, validate_desensitized_source_dir
from rag.utils.logger import get_logger


def _ensure_utf8_charset(content_type: str) -> str:
    """为文本类响应补齐 UTF-8 字符集声明。"""
    if not content_type or "charset=" in content_type.lower():
        return content_type

    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type.startswith("text/") or media_type in {
        "application/javascript",
        "application/json",
        "image/svg+xml",
    }:
        return f"{content_type}; charset=utf-8"
    return content_type


class UTF8StaticFiles(StaticFiles):
    """静态文件封装：为文本资源显式补齐 UTF-8。"""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        content_type = response.headers.get("content-type")
        if content_type:
            response.headers["content-type"] = _ensure_utf8_charset(content_type)
        response.headers["cache-control"] = "no-store, max-age=0"
        return response


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用实例。

    该函数完成以下初始化工作：
    1. 加载基础配置和 API 设置
    2. 初始化认证器、审计日志器、任务管理器和 RAG 服务
    3. 检查是否使用默认开发密钥并发出警告
    4. 注册所有 API 路由端点
    5. 配置应用生命周期管理

    Returns:
        FastAPI: 配置完成的 FastAPI 应用实例
    """
    # 加载基础配置和 API 设置
    base_config = load_config()
    settings = load_api_settings()
    logger = get_logger(__name__)

    # 初始化各组件：认证器、审计日志器、索引任务管理器、RAG 服务
    authenticator = ApiKeyAuthenticator(settings)
    audit_logger = AuditLogger(settings.audit_log_dir)
    jobs = IndexJobManager(base_config, settings)
    rag_service = RagService(base_config)

    # 确保 default 知识库存在（兼容旧版单知识库）
    rag_service.kb_manager.ensure_default()

    # 安全警告：检测是否仍在使用默认开发密钥
    if settings.global_api_keys == ["dev-local-key"]:
        logger.warning('RAG API 默认仍在使用开发密钥 "dev-local-key"，建议尽快改为正式的 RAG_API_KEY。')

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        """应用生命周期管理：启动时开启后台任务线程，关闭时停止。"""
        jobs.start()
        logger.info("RAG API 已启动，监听 %s:%s", settings.host, settings.port)
        try:
            yield
        finally:
            jobs.stop()

    # 创建 FastAPI 应用实例
    app = FastAPI(
        title="Local RAG API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        """健康检查端点。

        Returns:
            包含服务状态和当前 UTC 时间的字典
        """
        return {
            "status": "ok",
            "time": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/health/ready")
    def readiness() -> dict[str, str]:
        if not jobs.healthcheck():
            raise HTTPException(status_code=503, detail="Job backend is unavailable.")
        return {
            "status": "ready",
            "time": datetime.now(timezone.utc).isoformat(),
        }

    @app.post(
        "/v1/index/jobs",
        response_model=IndexJobView,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def create_index_job(
        payload: CreateIndexJobRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> IndexJobView:
        """创建索引构建任务。

        接收用户提交的知识库目录路径和索引模式，
        验证目录存在性后，将索引任务提交到后台队列执行。

        Args:
            payload:   索引任务请求体，包含知识库目录、索引模式等参数
            x_api_key: 请求头中的 API Key，用于身份认证

        Returns:
            IndexJobView: 已创建的索引任务视图，包含任务 ID 和状态信息

        Raises:
            HTTPException: 当知识库目录不存在或认证失败时抛出
        """
        # 验证 API Key
        authenticator.authorize(x_api_key)
        # 解析并验证知识库目录路径
        source_path = _resolve_source_dir(payload.source_dir)
        if not source_path.exists() or not source_path.is_dir():
            raise HTTPException(status_code=404, detail=f"知识库目录不存在: {source_path}")
        
        # 验证目录可读性
        if not os.access(source_path, os.R_OK):
            raise HTTPException(status_code=403, detail=f"知识库目录不可读，请检查权限: {source_path}")
        
        # 验证目录非空（避免提交空目录索引任务）
        try:
            if not any(source_path.iterdir()):
                raise HTTPException(status_code=400, detail=f"知识库目录为空: {source_path}")
        except PermissionError:
            raise HTTPException(status_code=403, detail=f"无权限遍历知识库目录: {source_path}")

        _ensure_desensitized_source_allowed(source_path, settings)

        # 提交索引任务到后台队列
        record = jobs.submit(
            source_dir=str(source_path),
            mode=payload.mode,
            recreate=payload.recreate,
            enable_llm_extraction=payload.enable_llm_extraction,
        )
        # 记录审计日志
        audit_logger.log(
            {
                "event": "create_index_job",
                "job_id": record.job_id,
                "mode": payload.mode,
                "source_dir": str(source_path),
                "enable_llm_extraction": payload.enable_llm_extraction,
                "status": "accepted",
            }
        )
        return IndexJobView(**jobs.to_view(record))

    @app.get("/v1/index/jobs")
    def list_index_jobs(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        job_status: Optional[str] = Query(default=None, alias="status"),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[IndexJobView]:
        """列出索引任务，支持分页和按状态过滤。"""
        authenticator.authorize(x_api_key)
        records = jobs.list_jobs(limit=limit, offset=offset, status=job_status)
        return [IndexJobView(**jobs.to_view(r)) for r in records]

    @app.get("/v1/index/jobs/{job_id}", response_model=IndexJobView)
    def get_index_job(
        job_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> IndexJobView:
        """查询索引任务状态。

        根据任务 ID 查询指定索引任务的当前执行状态和详细信息。

        Args:
            job_id:   索引任务唯一标识符
            x_api_key: 请求头中的 API Key，用于身份认证

        Returns:
            IndexJobView: 索引任务视图，包含任务状态、进度和结果信息

        Raises:
            HTTPException: 当任务不存在或认证失败时抛出
        """
        authenticator.authorize(x_api_key)
        record = jobs.get(job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Job not found.")
        return IndexJobView(**jobs.to_view(record))

    @app.delete("/v1/index/jobs/{job_id}")
    def delete_index_job(
        job_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """删除已结束的索引任务历史记录，不删除索引数据。"""
        authenticator.authorize(x_api_key)
        record = jobs.get(job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Job not found.")
        if record.status in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="不能删除排队或运行中的任务。")
        deleted = jobs.delete(job_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found.")
        audit_logger.log(
            {
                "event": "delete_index_job",
                "job_id": job_id,
                "status": record.status,
                "mode": record.mode,
                "source_dir": record.source_dir,
            }
        )
        return {"deleted": True, "job_id": job_id}

    @app.post("/v1/qa", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> AskResponse:
        """问答接口：基于知识库检索上下文并生成答案。

        接收用户问题，通过 RAG 管道执行检索和生成，
        返回基于知识库上下文的答案及引用来源。

        Args:
            payload:   问答请求体，包含问题文本、检索策略、过滤条件等
            x_api_key: 请求头中的 API Key，用于身份认证

        Returns:
            AskResponse: 问答响应，包含答案、检索策略、引用来源和检索结果

        Raises:
            HTTPException: 当认证失败或生成过程出现异常时抛出
        """
        # 验证 API Key
        authenticator.authorize(x_api_key)
        # 生成请求追踪 ID，用于日志关联
        trace_id = uuid.uuid4().hex
        start = time.perf_counter()

        try:
            # 权限隔离：根据 API Key 过滤可访问的知识库
            raw_kb_ids = getattr(payload, 'knowledge_base_ids', None)
            filtered_kb_ids = rag_service.kb_manager.resolve_kb_ids_for_key(
                raw_kb_ids, x_api_key,
            )
            if raw_kb_ids is not None and not filtered_kb_ids:
                raise HTTPException(
                    status_code=403,
                    detail="没有权限访问请求中的知识库，或指定的知识库不存在/未就绪。",
                )

            # 调用 RAG 服务执行问答
            result = rag_service.ask(
                payload.query,
                strategy=payload.strategy,
                metadata_filters=payload.metadata_filters,
                top_k=payload.top_k,
                knowledge_base_ids=filtered_kb_ids or None,
            )
            # 将检索结果转换为 API 响应格式
            def serialize_retrievals(items):
                return [
                    RetrievedChunk(
                        source=str(item.document.metadata.get("source", "unknown")),
                        page=str(item.document.metadata.get("page", "na")),
                        score=float(item.score),
                        stage=item.stage,
                        chunk_title=str(item.document.metadata.get("chunk_title", "")) or None,
                        parent_chunk_title=str(item.document.metadata.get("parent_chunk_title", "")) or None,
                        parent_chunk_id=str(item.document.metadata.get("parent_chunk_id", "")) or None,
                        snippet=item.document.page_content[: settings.qa_snippet_chars],
                    )
                    for item in items
                ]

            pre_rerank_retrievals = serialize_retrievals(result.pre_rerank_retrievals)
            retrievals = serialize_retrievals(result.retrievals)

            # 可选：答案质量评估
            evaluation_data = None
            if payload.enable_evaluation:
                try:
                    from rag.generation.citation import CitationTracker
                    from rag.generation.evaluator import OutputEvaluator
                    evaluator = OutputEvaluator(base_config)
                    context_text = "\n\n".join(
                        item.document.page_content for item in result.retrievals
                    )
                    citation_report = CitationTracker().verify_citations(
                        result.answer,
                        result.retrievals,
                    )
                    eval_result = evaluator.evaluate(
                        payload.query,
                        result.answer,
                        context_text,
                        citation_report=citation_report,
                    )

                    rounded_scores = None
                    if eval_result.status == "ok":
                        rounded_scores = {
                            "faithfulness": round(eval_result.faithfulness, 3),
                            "relevance": round(eval_result.relevance, 3),
                            "completeness": round(eval_result.completeness, 3),
                            "overall": round(eval_result.overall, 3),
                        }

                    evaluation_data = {
                        "status": eval_result.status,
                        "scores": rounded_scores,
                        # 兼容旧版前端/调用方，保留平铺字段一段时间。
                        "faithfulness": rounded_scores["faithfulness"] if rounded_scores else None,
                        "relevance": rounded_scores["relevance"] if rounded_scores else None,
                        "completeness": rounded_scores["completeness"] if rounded_scores else None,
                        "overall": rounded_scores["overall"] if rounded_scores else None,
                        "citation_quality": (
                            round(eval_result.citation_quality, 3)
                            if eval_result.citation_quality is not None
                            else None
                        ),
                        "details": eval_result.details,
                        "error_code": eval_result.error_code,
                        "error_message": eval_result.error_message,
                        "timings": getattr(eval_result, "timings", {}),
                    }
                except Exception as eval_exc:
                    logger.warning("答案评估失败: %s", eval_exc)
                    evaluation_data = {
                        "status": "unavailable",
                        "scores": None,
                        "citation_quality": None,
                        "details": f"质量评估不可用：{eval_exc}",
                        "error_code": "evaluation_pipeline_failed",
                        "error_message": str(eval_exc),
                    }

            # 计算请求耗时并记录审计日志
            latency_ms = int((time.perf_counter() - start) * 1000)
            timings = getattr(result, "timings", {}) or {}
            eval_timings = (evaluation_data or {}).get("timings", {}) or {}
            logger.info(
                "QA trace_id=%s total_ms=%s retrieval_ms=%s generation_ms=%s citation_ms=%s eval_ms=%s",
                trace_id,
                timings.get("total_ms", latency_ms),
                timings.get("retrieval_ms", "n/a"),
                timings.get("generation_ms", "n/a"),
                timings.get("citation_ms", "n/a"),
                eval_timings.get("llm_eval_ms", "n/a"),
            )
            audit_logger.log(
                {
                    "event": "qa",
                    "trace_id": trace_id,
                    "latency_ms": latency_ms,
                    "status": "succeeded",
                    "query": payload.query,
                    "retrieval_count": len(retrievals),
                    "strategy": result.strategy,
                    "evaluation": evaluation_data,
                    "timings": timings,
                }
            )

            return AskResponse(
                trace_id=trace_id,
                answer=result.answer,
                strategy=result.strategy,
                references=result.references,
                pre_rerank_retrievals=pre_rerank_retrievals,
                retrievals=retrievals,
                evaluation=evaluation_data,
            )
        except Exception as exc:
            # 记录失败审计日志
            latency_ms = int((time.perf_counter() - start) * 1000)
            error_text = str(exc)
            failure_stage = "unknown"
            lower_error = error_text.lower()
            if "evaluation" in lower_error or "评估" in error_text:
                failure_stage = "evaluation_failed"
            elif "citation" in lower_error or "引用" in error_text:
                failure_stage = "citation_failed"
            elif "retriev" in lower_error or "检索" in error_text:
                failure_stage = "retrieval_failed"
            elif "generate" in lower_error or "生成" in error_text or "llm" in lower_error:
                failure_stage = "generation_failed"
            logger.warning(
                "QA failed trace_id=%s stage=%s total_ms=%s error=%s",
                trace_id,
                failure_stage,
                latency_ms,
                exc,
            )
            audit_logger.log(
                {
                    "event": "qa",
                    "trace_id": trace_id,
                    "latency_ms": latency_ms,
                    "status": "failed",
                    "failure_stage": failure_stage,
                    "query": payload.query,
                    "error": error_text,
                    "timings": getattr(result, "timings", {}) if 'result' in locals() else {},
                }
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/v1/index/metadata")
    def get_index_metadata(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """获取索引元数据信息。

        返回当前知识库索引的元数据统计信息，如文档数量、向量维度等。

        Args:
            x_api_key: 请求头中的 API Key，用于身份认证

        Returns:
            索引元数据字典
        """
        authenticator.authorize(x_api_key)
        return rag_service.get_index_metadata()

    @app.get("/v1/index/sources")
    def list_indexed_sources(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[dict]:
        """列出已索引的知识库来源。

        返回当前知识库中所有已索引文档的来源信息列表。

        Args:
            x_api_key: 请求头中的 API Key，用于身份认证

        Returns:
            已索引来源信息列表
        """
        authenticator.authorize(x_api_key)
        return rag_service.list_indexed_sources()

    @app.delete("/v1/index/sources")
    def delete_indexed_source(
        source: str = Query(..., min_length=1),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """删除指定文档源对应的索引数据。"""
        authenticator.authorize(x_api_key)
        result = rag_service.delete_indexed_source(source)
        if not result.get("deleted"):
            raise HTTPException(status_code=404, detail=f"未找到已索引文档源: {source}")
        audit_logger.log(
            {
                "event": "delete_indexed_source",
                "source": source,
                "vector_chunks_deleted": result["vector_chunks_deleted"],
                "bm25_chunks_deleted": result["bm25_chunks_deleted"],
            }
        )
        return result

    # ---------- 系统配置 / 监控 / 设置端点 ----------

    @app.get("/v1/system/config")
    def get_system_config(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """返回当前系统配置概览。"""
        authenticator.authorize(x_api_key)
        return {
            "model_provider": base_config.model_provider,
            "llm_model": base_config.llm_model,
            "embedding_model": base_config.embedding_model,
            "reranker_model": base_config.reranker_model,
            "llm_base_url": base_config.llm_base_url,
            "embedding_base_url": base_config.embedding_base_url,
            "reranker_base_url": base_config.reranker_base_url,
            "collection_name": base_config.collection_name,
            "chunk_size": base_config.chunk_size,
            "chunk_overlap": base_config.chunk_overlap,
            "vector_top_k": base_config.vector_top_k,
            "bm25_top_k": base_config.bm25_top_k,
            "hybrid_top_k": base_config.hybrid_top_k,
            "final_top_k": base_config.final_top_k,
        }

    @app.get("/v1/system/status")
    def get_system_status() -> dict:
        """返回前端仪表盘使用的系统状态摘要。"""
        job_health = jobs.health_status()
        db_status = "connected" if job_health["store_healthy"] else "offline"
        queue_status = "connected" if job_health["queue_healthy"] else "offline"
        worker_status = "running" if job_health["runtime_healthy"] else "offline"

        return {
            "status": "ok",
            "api_status": "online",
            "version": app.version,
            "worker_status": worker_status,
            "worker_detail": "索引任务队列正常" if worker_status == "running" else "索引任务队列不可用",
            "active_workers": None,
            "db_status": db_status,
            "db_detail": "任务数据库已连接" if db_status == "connected" else "任务数据库连接失败",
            "queue_status": queue_status,
            "job_backend": settings.job_backend,
            "job_queue_backend": settings.job_queue_backend,
            "embedded_worker_enabled": job_health["embedded_worker_enabled"],
        }

    @app.get("/v1/qa/history")
    def get_qa_history(
        limit: int = Query(default=10, ge=1, le=200),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[dict]:
        """从审计日志中读取最近的问答记录。"""
        authenticator.authorize(x_api_key)
        return _read_qa_history(settings.audit_log_dir, limit=limit)

    @app.get("/v1/monitoring/dependencies")
    def get_dependencies(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[dict]:
        """检查依赖服务（LLM / Embedding / Reranker）的健康状态。"""
        authenticator.authorize(x_api_key)
        deps = []
        for name, url in [
            ("LLM", base_config.llm_base_url),
            ("Embedding", base_config.embedding_base_url),
            ("Reranker", base_config.reranker_base_url),
        ]:
            dep_status = _check_service_health(url, name)
            deps.append(dep_status)
        return deps

    @app.get("/v1/monitoring/audit-logs")
    def get_audit_logs(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> list[dict]:
        """读取审计日志。"""
        authenticator.authorize(x_api_key)
        return _read_audit_logs(settings.audit_log_dir, limit=limit, offset=offset)

    @app.get("/v1/settings/models")
    def get_model_settings(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """返回模型配置。"""
        authenticator.authorize(x_api_key)
        return {
            "model_provider": base_config.model_provider,
            "llm_model": base_config.llm_model,
            "llm_base_url": base_config.llm_base_url,
            "embedding_model": base_config.embedding_model,
            "embedding_base_url": base_config.embedding_base_url,
            "reranker_model": base_config.reranker_model,
            "reranker_base_url": base_config.reranker_base_url,
            "model_request_timeout": base_config.model_request_timeout,
        }

    @app.get("/v1/settings/retrieval")
    def get_retrieval_settings(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """返回检索参数配置。"""
        authenticator.authorize(x_api_key)
        return {
            "vector_top_k": base_config.vector_top_k,
            "bm25_top_k": base_config.bm25_top_k,
            "hybrid_top_k": base_config.hybrid_top_k,
            "final_top_k": base_config.final_top_k,
            "rrf_k": base_config.rrf_k,
            "vector_weight": base_config.vector_weight,
            "bm25_weight": base_config.bm25_weight,
        }

    @app.get("/v1/settings/chunking")
    def get_chunking_settings(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """返回分块参数配置。"""
        authenticator.authorize(x_api_key)
        return {
            "chunk_size": base_config.chunk_size,
            "chunk_overlap": base_config.chunk_overlap,
            "collection_name": base_config.collection_name,
        }

    # ---------- 设置修改端点 ----------

    @app.put("/v1/settings/models")
    def update_model_settings(
        payload: ModelSettingsUpdate,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """更新模型配置（运行时生效）。"""
        authenticator.authorize(x_api_key)
        updated = _apply_config_updates(base_config, payload.model_dump(exclude_none=True), {
            "model_provider", "llm_model", "llm_base_url",
            "embedding_model", "embedding_base_url",
            "reranker_model", "reranker_base_url",
            "model_request_timeout",
        })
        logger.info("模型配置已更新: %s", list(updated.keys()))
        audit_logger.log({"event": "update_settings", "section": "models", "fields": list(updated.keys())})
        return {"updated": updated, "message": "模型配置已更新"}

    @app.put("/v1/settings/retrieval")
    def update_retrieval_settings(
        payload: RetrievalSettingsUpdate,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """更新检索参数配置（运行时生效）。"""
        authenticator.authorize(x_api_key)
        updated = _apply_config_updates(base_config, payload.model_dump(exclude_none=True), {
            "vector_top_k", "bm25_top_k", "hybrid_top_k", "final_top_k",
            "rrf_k", "vector_weight", "bm25_weight",
        })
        logger.info("检索参数已更新: %s", list(updated.keys()))
        audit_logger.log({"event": "update_settings", "section": "retrieval", "fields": list(updated.keys())})
        return {"updated": updated, "message": "检索参数已更新"}

    @app.put("/v1/settings/chunking")
    def update_chunking_settings(
        payload: ChunkingSettingsUpdate,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """更新分块参数配置（运行时生效）。"""
        authenticator.authorize(x_api_key)
        updated = _apply_config_updates(base_config, payload.model_dump(exclude_none=True), {
            "chunk_size", "chunk_overlap", "collection_name",
        })
        logger.info("分块参数已更新: %s", list(updated.keys()))
        audit_logger.log({"event": "update_settings", "section": "chunking", "fields": list(updated.keys())})
        return {"updated": updated, "message": "分块参数已更新"}

    @app.get("/v1/settings/advanced-rag")
    def get_advanced_rag_settings(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """获取高级 RAG 功能开关状态。"""
        authenticator.authorize(x_api_key)
        return {
            "enable_llm_query_rewrite": base_config.enable_llm_query_rewrite,
            "llm_query_rewrite_model": base_config.llm_query_rewrite_model,
            "multi_angle_query_count": base_config.multi_angle_query_count,
            "enable_parent_child_chunking": base_config.enable_parent_child_chunking,
            "parent_chunk_size": base_config.parent_chunk_size,
            "child_chunk_size": base_config.child_chunk_size,
            "child_chunk_overlap": base_config.child_chunk_overlap,
            "enable_adaptive_rag": base_config.enable_adaptive_rag,
            "adaptive_rag_model": base_config.adaptive_rag_model,
            "enable_crag": base_config.enable_crag,
            "crag_relevance_threshold": base_config.crag_relevance_threshold,
            "crag_max_retries": base_config.crag_max_retries,
            "enable_quality_filter": base_config.enable_quality_filter,
            "quality_filter_threshold": base_config.quality_filter_threshold,
            "chunking_method": base_config.chunking_method,
            "semantic_similarity_threshold": base_config.semantic_similarity_threshold,
            "llm_answer_max_tokens": base_config.llm_answer_max_tokens,
            "enable_context_compression": base_config.enable_context_compression,
            "context_compression_max_tokens": base_config.context_compression_max_tokens,
            "enable_hyde": base_config.enable_hyde,
            "enable_chunk_denoise": base_config.enable_chunk_denoise,
            "enable_chunk_dedup": base_config.enable_chunk_dedup,
            "chunk_dedup_threshold": base_config.chunk_dedup_threshold,
        }

    @app.put("/v1/settings/advanced-rag")
    def update_advanced_rag_settings(
        payload: AdvancedRagSettingsUpdate,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """更新高级 RAG 功能配置（运行时生效）。"""
        authenticator.authorize(x_api_key)
        updated = _apply_config_updates(base_config, payload.model_dump(exclude_none=True), {
            "enable_llm_query_rewrite", "llm_query_rewrite_model", "multi_angle_query_count",
            "enable_parent_child_chunking", "parent_chunk_size", "child_chunk_size", "child_chunk_overlap",
            "enable_adaptive_rag", "adaptive_rag_model",
            "enable_crag", "crag_relevance_threshold", "crag_max_retries",
            "enable_quality_filter", "quality_filter_threshold",
            "chunking_method", "semantic_similarity_threshold",
            "llm_answer_max_tokens",
            "enable_context_compression", "context_compression_max_tokens",
            "enable_hyde",
            "enable_chunk_denoise",
            "enable_chunk_dedup", "chunk_dedup_threshold",
        })
        logger.info("高级 RAG 配置已更新: %s", list(updated.keys()))
        audit_logger.log({"event": "update_settings", "section": "advanced_rag", "fields": list(updated.keys())})
        return {"updated": updated, "message": "高级 RAG 配置已更新"}

    @app.post("/v1/settings/persist")
    def persist_settings(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> dict:
        """将当前运行时配置持久化到配置文件，重启后仍然生效。"""
        authenticator.authorize(x_api_key)
        config_file = Path(__file__).resolve().parent.parent.parent / "rag_settings.json"
        snapshot = _config_to_dict(base_config)
        config_file.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        logger.info("配置已持久化到: %s", config_file)
        audit_logger.log({"event": "persist_settings", "file": str(config_file)})
        return {"message": "配置已保存到文件", "file": str(config_file)}

    # 注册知识库管理路由（/v1/knowledge-bases）
    kb_router = create_kb_router(rag_service, authenticator, settings)
    app.include_router(kb_router)

    # 注册 OpenAI 兼容路由（/v1/chat/completions + /v1/models）
    openai_router = create_openai_router(rag_service, authenticator, settings)
    app.include_router(openai_router)

    # 挂载前端静态文件
    frontend_dir = Path(__file__).resolve().parent.parent.parent / "frontend"
    logger.info("Frontend directory: %s, exists: %s", frontend_dir, frontend_dir.exists())

    if frontend_dir.exists():
        # 先注册根路径路由
        @app.get("/")
        def serve_frontend() -> FileResponse:
            """返回前端管理界面主页。"""
            logger.info("Serving frontend from: %s", frontend_dir / 'index.html')
            response = FileResponse(str(frontend_dir / "index.html"), media_type="text/html")
            response.headers["content-type"] = _ensure_utf8_charset(
                response.headers.get("content-type", "text/html")
            )
            response.headers["cache-control"] = "no-store, max-age=0"
            return response

        # 然后挂载静态文件目录
        app.mount("/static", UTF8StaticFiles(directory=str(frontend_dir)), name="frontend-static")
        logger.info("Frontend routes registered successfully")
    else:
        logger.warning("Frontend directory not found: %s", frontend_dir)

    return app


# ---------- 辅助函数 ----------


def _config_to_dict(config) -> dict:
    """将 RagConfig 对象序列化为可 JSON 持久化的字典。"""
    _PERSIST_FIELDS = {
        "model_provider", "llm_model", "llm_base_url",
        "embedding_model", "embedding_base_url",
        "reranker_model", "reranker_base_url",
        "model_request_timeout",
        "vector_top_k", "bm25_top_k", "hybrid_top_k", "final_top_k",
        "rrf_k", "vector_weight", "bm25_weight",
        "chunk_size", "chunk_overlap", "collection_name",
        "enable_ocr", "ocr_lang",
        "enable_vl", "vl_embed_base_url", "vl_embed_model",
        "vl_rerank_base_url", "vl_rerank_model", "vl_collection_name", "vl_image_dpi",
        "enable_llm_extraction", "llm_extraction_max_chars",
        "llm_extraction_concurrency", "llm_extraction_max_output_tokens",
        # 高级 RAG 功能
        "enable_llm_query_rewrite", "llm_query_rewrite_model", "multi_angle_query_count",
        "enable_parent_child_chunking", "parent_chunk_size", "child_chunk_size", "child_chunk_overlap",
        "enable_adaptive_rag", "adaptive_rag_model",
        "enable_crag", "crag_relevance_threshold", "crag_max_retries",
        "enable_quality_filter", "quality_filter_threshold",
        "chunking_method", "semantic_similarity_threshold",
        "enable_context_compression", "context_compression_max_tokens",
        "enable_hyde",
        "enable_chunk_denoise",
        "enable_chunk_dedup", "chunk_dedup_threshold",
    }
    result = {}
    for field in _PERSIST_FIELDS:
        value = getattr(config, field, None)
        if value is not None:
            result[field] = value
    return result


def _resolve_source_dir(source_dir: str) -> Path:
    """Resolve user-entered source paths across local and Docker deployments."""
    raw_path = Path(source_dir).expanduser()
    candidates = [raw_path]
    kb_data_root = Path(os.getenv("KB_DATA_ROOT", "/kb_data"))

    if not raw_path.is_absolute():
        parts = raw_path.parts
        if parts and parts[0] == "data":
            candidates.append(Path("/data", *parts[1:]))
        if parts and parts[0] == "kb_data":
            candidates.append(kb_data_root.joinpath(*parts[1:]))

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists() and resolved.is_dir():
            return resolved

    return candidates[-1].resolve()


def _ensure_desensitized_source_allowed(source_path: Path, settings: ApiSettings) -> None:
    if not settings.require_desensitized_source:
        return
    try:
        validate_desensitized_source_dir(source_path)
    except DesensitizationRequiredError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _apply_config_updates(config, payload: dict, allowed_fields: set[str]) -> dict:
    """将 payload 中的允许字段应用到 config 对象上，返回实际更新的字段。"""
    updated: dict = {}
    for key, value in payload.items():
        if key not in allowed_fields:
            continue
        old_value = getattr(config, key, None)
        # 自动类型转换：匹配 config 中的原始类型
        if old_value is not None and value is not None:
            try:
                if isinstance(old_value, bool) and not isinstance(value, bool):
                    value = str(value).lower() in {"1", "true", "yes", "on"}
                elif isinstance(old_value, int) and not isinstance(value, int):
                    value = int(value)
                elif isinstance(old_value, float) and not isinstance(value, float):
                    value = float(value)
            except (ValueError, TypeError):
                continue
        setattr(config, key, value)
        updated[key] = value
    return updated


def _read_audit_logs(log_dir: Path, *, limit: int = 50, offset: int = 0) -> list[dict]:
    """从 JSONL 审计日志文件中读取最近的事件。"""
    log_dir = Path(log_dir)
    if not log_dir.exists():
        return []

    all_events: list[dict] = []
    log_files = sorted(log_dir.glob("*.jsonl"), reverse=True)
    
    for log_file in log_files:
        try:
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    all_events.append(event)
                except json.JSONDecodeError as exc:
                    logger.warning("审计日志行解析失败 %s: %s", log_file.name, exc)
                    continue
                if len(all_events) >= offset + limit:
                    break
        except OSError as exc:
            logger.warning("读取审计日志文件失败 %s: %s", log_file.name, exc)
            continue
        except Exception as exc:
            logger.error("审计日志读取异常 %s: %s", log_file.name, exc, exc_info=True)
            continue
        
        if len(all_events) >= offset + limit:
            break

    return all_events[offset : offset + limit]


def _read_qa_history(log_dir: Path, *, limit: int = 10) -> list[dict]:
    """从审计日志中提取 QA 事件作为问答历史，并按时间稳定排序。"""
    events = _read_audit_logs(log_dir, limit=max(limit * 10, 50))
    qa_events = [e for e in events if e.get("event") == "qa"]

    def _sort_key(item: dict) -> tuple[str, str]:
        return (str(item.get("time", "")), str(item.get("trace_id", "")))

    qa_events.sort(key=_sort_key, reverse=True)
    return [
        {
            "question": e.get("query", ""),
            "status": e.get("status", ""),
            "latency_ms": e.get("latency_ms"),
            "retrieval_count": e.get("retrieval_count"),
            "time": e.get("time", ""),
            "trace_id": e.get("trace_id", ""),
        }
        for e in qa_events[:limit]
    ]


def _check_service_health(base_url: str, name: str, timeout: float = 5.0) -> dict:
    """探测一个依赖服务是否可达。"""
    if not base_url:
        return {"name": name, "url": "", "status": "disabled", "latency_ms": None}
    
    health_url = base_url.rstrip("/") + "/health"
    try:
        start = time.perf_counter()
        resp = _requests.get(health_url, timeout=timeout)
        latency_ms = int((time.perf_counter() - start) * 1000)
        
        # 根据状态码判断服务状态
        if resp.status_code < 400:
            status = "online"
        elif resp.status_code < 500:
            status = "degraded"
        else:
            status = "error"
        
        return {
            "name": name,
            "url": base_url,
            "status": status,
            "latency_ms": latency_ms,
            "status_code": resp.status_code,
        }
    except _requests.Timeout:
        return {"name": name, "url": base_url, "status": "timeout", "latency_ms": None}
    except _requests.ConnectionError:
        return {"name": name, "url": base_url, "status": "offline", "latency_ms": None}
    except Exception as exc:
        logger.warning("健康检查异常 %s (%s): %s", name, base_url, exc)
        return {"name": name, "url": base_url, "status": "error", "latency_ms": None, "error": str(exc)}


# 模块级别创建 FastAPI 应用实例，供 uvicorn 等服务器直接加载
app = create_app()
