"""
API 请求与响应数据模型定义模块

本模块定义了 RAG API 所有端点的请求体和响应体 Pydantic 模型，
包括问答请求/响应、索引任务请求/视图、检索结果块等数据结构。
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """问答请求模型。

    用户提交的问答请求体，包含问题文本、检索策略、
    返回数量上限和元数据过滤条件等参数。

    Attributes:
        query:           用户问题文本，长度限制 1~6000 字符
        strategy:        检索策略，支持 hybrid/vector/bm25/exact 四种模式
        top_k:           返回的上下文块数量上限，None 表示使用默认值
        metadata_filters: 元数据过滤条件字典，用于缩小检索范围
    """
    query: str = Field(..., min_length=1, max_length=6000, description="用户问题文本")
    strategy: Literal["hybrid", "vector", "bm25", "exact"] = Field(
        default="hybrid",
        description="检索策略",
    )
    top_k: Optional[int] = Field(default=None, description="返回的上下文块数量上限")
    metadata_filters: Optional[dict[str, Any]] = Field(default=None, description="元数据过滤条件")
    knowledge_base_ids: Optional[list[str]] = Field(default=None, description="指定检索的知识库 ID 列表，为空时搜索默认知识库")
    enable_evaluation: bool = Field(default=False, description="是否启用答案质量评估")


class RetrievedChunk(BaseModel):
    """检索结果块模型。

    表示从知识库中检索到的一个文档片段，包含来源信息、
    相关性分数和命中阶段等元数据。

    Attributes:
        source:  来源文件路径
        page:    页码信息
        score:   相关性分数（越高表示越相关）
        stage:   命中阶段，如 vector/bm25/hybrid
        chunk_title: 分块标题
        parent_chunk_title: 父块标题
        parent_chunk_id: 父块标识
        snippet: 文档片段内容（截取前 N 个字符）
    """
    source: str = Field(..., description="来源文件路径")
    page: str = Field(..., description="页码")
    score: float = Field(..., description="相关性分数")
    stage: str = Field(..., description="命中阶段，如 vector / bm25 / hybrid")
    chunk_title: Optional[str] = Field(default=None, description="分块标题")
    parent_chunk_title: Optional[str] = Field(default=None, description="父块标题")
    parent_chunk_id: Optional[str] = Field(default=None, description="父块标识")
    snippet: str = Field(..., description="片段内容")


class AskResponse(BaseModel):
    """问答响应模型。

    RAG 系统生成的问答结果，包含答案文本、使用的检索策略、
    参考来源列表和详细的检索结果块。

    Attributes:
        trace_id:   请求追踪 ID，用于关联日志和调试
        answer:     LLM 生成的最终答案文本
        strategy:   实际使用的检索策略
        references: 参考来源列表文本
        retrievals: 检索到的上下文块列表
    """
    trace_id: str = Field(..., description="请求追踪 ID")
    answer: str = Field(..., description="最终答案")
    strategy: str = Field(..., description="检索策略")
    references: str = Field(default="", description="参考来源列表")
    retrievals: list[RetrievedChunk] = Field(default_factory=list, description="检索上下文块")
    pre_rerank_retrievals: list[RetrievedChunk] = Field(default_factory=list, description="pre-rerank retrievals")
    evaluation: Optional[dict] = Field(
        default=None,
        description="答案质量评估结果（包含 status、scores、citation_quality、details 等字段）",
    )


class CreateIndexJobRequest(BaseModel):
    """创建索引任务请求模型。

    用户提交的索引构建请求体，指定知识库目录路径、
    索引模式和是否重建索引等参数。

    Attributes:
        source_dir: 知识库目录路径，必须为有效目录
        mode:       索引模式，"full"（全量）或 "incremental"（增量）
        recreate:   是否重建索引集合
        enable_llm_extraction: 是否为本次任务启用 LLM 元数据抽取。None 表示跟随系统配置。
    """
    source_dir: str = Field(..., min_length=1, description="知识库目录路径")
    mode: Literal["full", "incremental"] = Field("incremental", description="索引模式")
    recreate: bool = Field(True, description="是否重建索引集合")
    enable_llm_extraction: Optional[bool] = Field(
        None,
        description="是否为本次任务启用 LLM 元数据抽取；为空时跟随系统配置",
    )


class IndexJobSummary(BaseModel):
    scanned_files: int = 0
    created_files: int = 0
    updated_files: int = 0
    deleted_files: int = 0
    skipped_files: int = 0
    parsed_units: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0
    chunks_total: int = 0


class KnowledgeBaseBookStat(BaseModel):
    book_name: str
    chunk_count: int = 0
    source_count: int = 0
    sources: list[str] = Field(default_factory=list)


class KnowledgeBaseSourceStat(BaseModel):
    source: str
    chunk_count: int = 0


class KnowledgeBaseStatsView(BaseModel):
    kb_id: str
    status: str
    total_chunks: int = 0
    source_count: int = 0
    book_count: int = 0
    books: list[KnowledgeBaseBookStat] = Field(default_factory=list)
    sources: list[KnowledgeBaseSourceStat] = Field(default_factory=list)


class KnowledgeBaseDocumentView(BaseModel):
    id: str
    source: str
    book: Optional[str] = None
    snippet: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseDocumentsView(BaseModel):
    kb_id: str
    collection: str
    total: int = 0
    offset: int = 0
    limit: int = 20
    documents: list[KnowledgeBaseDocumentView] = Field(default_factory=list)


class IndexJobResult(BaseModel):
    kb_id: str
    mode: Literal["full", "incremental"]
    status: Literal["queued", "running", "succeeded", "failed"]
    summary: IndexJobSummary
    error: Optional[str] = None


class ModelSettingsUpdate(BaseModel):
    model_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_base_url: Optional[str] = None
    reranker_model: Optional[str] = None
    reranker_base_url: Optional[str] = None
    model_request_timeout: Optional[float] = Field(default=None, ge=0)


class RetrievalSettingsUpdate(BaseModel):
    vector_top_k: Optional[int] = Field(default=None, ge=1)
    bm25_top_k: Optional[int] = Field(default=None, ge=1)
    hybrid_top_k: Optional[int] = Field(default=None, ge=1)
    final_top_k: Optional[int] = Field(default=None, ge=1)
    rrf_k: Optional[int] = Field(default=None, ge=1)
    vector_weight: Optional[float] = Field(default=None, ge=0)
    bm25_weight: Optional[float] = Field(default=None, ge=0)


class ChunkingSettingsUpdate(BaseModel):
    chunk_size: Optional[int] = Field(default=None, ge=1)
    chunk_overlap: Optional[int] = Field(default=None, ge=0)
    collection_name: Optional[str] = None


class AdvancedRagSettingsUpdate(BaseModel):
    enable_llm_query_rewrite: Optional[bool] = None
    llm_query_rewrite_model: Optional[str] = None
    multi_angle_query_count: Optional[int] = Field(default=None, ge=1)
    enable_parent_child_chunking: Optional[bool] = None
    parent_chunk_size: Optional[int] = Field(default=None, ge=1)
    child_chunk_size: Optional[int] = Field(default=None, ge=1)
    child_chunk_overlap: Optional[int] = Field(default=None, ge=0)
    enable_adaptive_rag: Optional[bool] = None
    adaptive_rag_model: Optional[str] = None
    enable_crag: Optional[bool] = None
    crag_relevance_threshold: Optional[float] = Field(default=None, ge=0)
    crag_max_retries: Optional[int] = Field(default=None, ge=0)
    enable_quality_filter: Optional[bool] = None
    quality_filter_threshold: Optional[float] = Field(default=None, ge=0)
    chunking_method: Optional[str] = None
    semantic_similarity_threshold: Optional[float] = Field(default=None, ge=0)
    llm_answer_max_tokens: Optional[int] = Field(default=None, ge=32)
    enable_context_compression: Optional[bool] = None
    context_compression_max_tokens: Optional[int] = Field(default=None, ge=1)
    enable_hyde: Optional[bool] = None
    enable_chunk_denoise: Optional[bool] = None
    enable_chunk_dedup: Optional[bool] = None
    chunk_dedup_threshold: Optional[float] = Field(default=None, ge=0)


class IndexJobView(BaseModel):
    """索引任务视图模型。

    索引任务的外部展示视图，包含任务标识、输入参数、
    当前状态和执行结果等信息，用于 API 响应。

    Attributes:
        job_id:      任务唯一标识符
        source_dir:  知识库目录路径
        mode:        索引模式
        recreate:    是否重建索引
        enable_llm_extraction: 本次任务是否覆盖 LLM 元数据抽取配置
        status:      任务状态（queued/running/succeeded/failed）
        submitted_at: 任务提交时间
        started_at:  任务开始时间
        finished_at: 任务结束时间
        result:      任务执行结果（成功时包含索引统计信息）
        error:       错误信息（失败时包含异常描述）
    """
    job_id: str = Field(..., description="任务 ID")
    source_dir: str = Field(..., description="知识库目录")
    mode: str = Field(..., description="索引模式")
    recreate: bool = Field(..., description="是否重建索引")
    enable_llm_extraction: Optional[bool] = Field(None, description="LLM 元数据抽取开关")
    status: Literal["queued", "running", "succeeded", "failed"] = Field(..., description="任务状态")
    submitted_at: str = Field(..., description="提交时间")
    started_at: Optional[str] = Field(None, description="开始时间")
    finished_at: Optional[str] = Field(None, description="结束时间")
    result: Optional[dict[str, Any]] = Field(None, description="任务结果")
    error: Optional[str] = Field(None, description="错误信息")
