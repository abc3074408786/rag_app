"""RAG 系统配置模块。

定义 RAG 系统的所有配置参数，包括模型服务提供商、向量数据库路径、
检索参数、OCR 设置等。支持通过环境变量加载配置，并提供配置验证功能。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    def load_dotenv(*args, **kwargs) -> bool:
        """在未安装 python-dotenv 时退化为空操作。"""
        return False

from rag.utils.logger import get_logger


logger = get_logger(__name__)


def _first_non_empty(*values: str | None, default: str) -> str:
    """返回第一个非空的字符串值。

    遍历所有传入的值，返回第一个非空且非纯空白字符的字符串。
    如果所有值都为空，则返回默认值。

    Args:
        *values: 可变数量的字符串或 None 值。
        default: 当所有值都为空时返回的默认值。

    Returns:
        第一个非空字符串，或默认值。
    """
    for value in values:
        if value and value.strip():
            return value.strip()
    return default


def _env_bool(name: str, default: bool) -> bool:
    """从环境变量读取布尔值。

    Args:
        name: 环境变量名称。
        default: 当环境变量未设置时的默认值。

    Returns:
        解析后的布尔值。支持 "1"、"true"、"yes"、"y"、"on" 为真值。
    """
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    """从环境变量读取整数值。

    Args:
        name: 环境变量名称。
        default: 当环境变量未设置或解析失败时的默认值。

    Returns:
        解析后的整数值。
    """
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        logger.warning(
            "环境变量 %s='%s' 解析为整数失败，使用默认值 %d: %s",
            name, value, default, exc
        )
        return default


def _env_float(name: str, default: float) -> float:
    """从环境变量读取浮点数值。

    Args:
        name: 环境变量名称。
        default: 当环境变量未设置或解析失败时的默认值。

    Returns:
        解析后的浮点数值。
    """
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        logger.warning(
            "环境变量 %s='%s' 解析为浮点数失败，使用默认值 %f: %s",
            name, value, default, exc
        )
        return default


def _first_existing_ancestor(path: Path) -> Path:
    """返回给定路径的第一个已存在祖先路径。"""
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _is_writable_storage_target(path: Path, *, is_file: bool) -> bool:
    """判断存储目标是否可写。

    对目录路径检查其自身；对文件路径检查其父目录。若目标不存在，则向上查找
    第一个已存在祖先目录，并检查当前用户是否具备写入和进入权限。
    """
    target = path.parent if is_file else path
    existing = _first_existing_ancestor(target)
    return os.access(existing, os.W_OK | os.X_OK)


def _default_runtime_storage_root() -> Path:
    """返回项目内默认的运行时索引存储根目录。"""
    return Path(__file__).resolve().parent.parent / ".rag_storage"


def _resolve_storage_paths(
    chroma_persist_dir: Path,
    bm25_index_path: Path,
) -> tuple[Path, Path]:
    """在配置路径不可写时回退到项目内可写目录。"""
    chroma_writable = _is_writable_storage_target(chroma_persist_dir, is_file=False)
    bm25_writable = _is_writable_storage_target(bm25_index_path, is_file=True)
    if chroma_writable and bm25_writable:
        return chroma_persist_dir, bm25_index_path

    storage_root = _default_runtime_storage_root().resolve()
    fallback_chroma_dir = storage_root / "chroma"
    fallback_bm25_path = storage_root / "bm25" / "index.pkl"

    if not chroma_writable:
        logger.error(
            "⚠️  Chroma 存储目录不可写: %s\n"
            "    已自动回退到: %s\n"
            "    建议: 检查目录权限或设置 CHROMA_PERSIST_DIR 环境变量",
            chroma_persist_dir,
            fallback_chroma_dir,
        )
        chroma_persist_dir = fallback_chroma_dir
    if not bm25_writable:
        logger.error(
            "⚠️  BM25 索引路径不可写: %s\n"
            "    已自动回退到: %s\n"
            "    建议: 检查目录权限或设置 BM25_INDEX_PATH 环境变量",
            bm25_index_path,
            fallback_bm25_path,
        )
        bm25_index_path = fallback_bm25_path
    return chroma_persist_dir, bm25_index_path


@dataclass
class RagConfig:
    """RAG 系统配置数据类。

    包含模型服务提供商信息、基础 URL、模型名称、向量数据库路径、
    检索参数、OCR 设置等所有 RAG 系统运行所需的配置项。
    """

    model_provider: str  # 模型服务提供商（vllm / ollama / none）
    llm_provider: str  # LLM 服务提供商
    embedding_provider: str  # 向量嵌入模型服务提供商
    reranker_provider: str  # 重排序模型服务提供商
    vllm_api_key: str  # vLLM API 密钥
    llm_base_url: str  # LLM 服务基础 URL
    embedding_base_url: str  # 嵌入模型服务基础 URL
    reranker_base_url: str  # 重排序模型服务基础 URL
    llm_model: str  # LLM 模型名称
    embedding_model: str  # 嵌入模型名称
    reranker_model: str  # 重排序模型名称
    model_request_timeout: float  # 模型请求超时时间（秒）
    llm_answer_max_tokens: int  # 最终回答生成输出 token 上限

    chroma_persist_dir: Path  # ChromaDB 持久化存储目录
    bm25_index_path: Path  # BM25 索引文件路径
    kb_data_root: Path  # 新知识库默认源文件根目录
    collection_name: str  # ChromaDB 集合名称
    anonymized_telemetry: bool  # 是否启用匿名遥测

    chunk_size: int  # 文档分块大小（字符数）
    chunk_overlap: int  # 分块重叠大小（字符数）

    vector_top_k: int  # 向量检索返回的文档数量
    bm25_top_k: int  # BM25 检索返回的文档数量
    hybrid_top_k: int  # 混合检索（RRF 融合后）返回的文档数量
    final_top_k: int  # 最终返回给用户的文档数量

    rrf_k: int  # RRF（倒数排名融合）参数 k
    vector_weight: float  # 向量检索权重
    bm25_weight: float  # BM25 检索权重

    enable_ocr: bool  # 是否启用 OCR 文字识别
    ocr_lang: str  # OCR 识别语言
    tesseract_cmd: str | None  # Tesseract 可执行文件路径
    tessdata_prefix: str | None  # Tesseract 数据文件目录

    # ---------- VL（视觉语言）模型配置 ----------
    enable_vl: bool  # 是否启用 VL 模型（图片/表格向量化与重排序）
    vl_embed_base_url: str  # VL Embedding 服务基础 URL
    vl_embed_model: str  # VL Embedding 模型名称
    vl_rerank_base_url: str  # VL Reranker 服务基础 URL
    vl_rerank_model: str  # VL Reranker 模型名称
    vl_collection_name: str  # ChromaDB 中 VL 向量的集合名称
    vl_image_dpi: int  # PDF 页面渲染为图片的 DPI

    # ---------- LLM 结构化抽取配置 ----------
    enable_llm_extraction: bool  # 是否在索引时使用 LLM 抽取文档级结构化元数据
    llm_extraction_max_chars: int  # 送入 LLM 抽取的最大文本长度（字符）
    llm_extraction_concurrency: int = 1  # LLM 抽取并发数
    llm_extraction_max_output_tokens: int = 512  # LLM 抽取输出 token 上限

    # ---------- 高级 RAG 功能 ----------
    # LLM 查询改写
    enable_llm_query_rewrite: bool = False  # 是否使用 LLM 做语义查询改写
    llm_query_rewrite_model: str = ""  # 改写使用的模型（空则使用 llm_model）
    multi_angle_query_count: int = 3  # 多角度查询生成数量

    # 父子分块
    enable_parent_child_chunking: bool = False  # 索引时是否生成父子分块
    parent_chunk_size: int = 2000  # 父块大小
    child_chunk_size: int = 400  # 子块大小
    child_chunk_overlap: int = 50  # 子块重叠

    # 自适应 RAG
    enable_adaptive_rag: bool = False  # 是否启用自适应 RAG 策略选择
    adaptive_rag_model: str = ""  # 路由判断使用的模型（空则使用 llm_model）

    # CRAG (Corrective RAG)
    enable_crag: bool = False  # 是否启用检索结果相关性验证
    crag_relevance_threshold: float = 0.5  # 相关性判定阈值
    crag_max_retries: int = 1  # 最大重试次数

    # 文档质量过滤
    enable_quality_filter: bool = False  # 索引时是否启用文档质量过滤
    quality_filter_threshold: float = 0.3  # 质量过滤阈值

    # 语义分块
    chunking_method: str = "adaptive"  # 分块方法: "adaptive" | "semantic"
    semantic_similarity_threshold: float = 0.5  # 语义分块相似度阈值

    # 长上下文压缩
    enable_context_compression: bool = False  # 生成前是否对上下文做摘要压缩
    context_compression_max_tokens: int = 2000  # 压缩后最大 token 数

    # HyDE (Hypothetical Document Embeddings)
    enable_hyde: bool = False  # 是否启用 HyDE

    # Chunk 去噪
    enable_chunk_denoise: bool = True  # 索引时过滤目录页/版权页/页眉页脚/乱码等噪声 chunk

    # 同库内容级去重
    enable_chunk_dedup: bool = False  # 索引时是否启用 SimHash 近似 chunk 去重
    chunk_dedup_threshold: float = 0.9  # SimHash 相似度阈值

    def validate(self) -> None:
        """验证配置参数的合法性。

        检查分块大小、检索参数、模型提供商一致性、URL 格式等，
        并在配置无效时抛出 ValueError 异常。
        """
        if self.chunk_size < 100:
            raise ValueError("chunk_size must be >= 100")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.vector_top_k < 1:
            raise ValueError("vector_top_k must be >= 1")
        if self.llm_provider != self.model_provider:
            raise ValueError("LLM_PROVIDER must match MODEL_PROVIDER")
        if self.embedding_provider != self.model_provider:
            raise ValueError("EMBEDDING_PROVIDER must match MODEL_PROVIDER")
        if self.reranker_provider != self.model_provider:
            raise ValueError("RERANKER_PROVIDER must match MODEL_PROVIDER")
        if self.chunking_method not in {"adaptive", "semantic"}:
            raise ValueError("chunking_method must be one of: adaptive, semantic")
        # 验证每个组件的模型名称和 URL
        for component, provider, model, base_url in (
            ("llm", self.llm_provider, self.llm_model, self.llm_base_url),
            ("embedding", self.embedding_provider, self.embedding_model, self.embedding_base_url),
            ("reranker", self.reranker_provider, self.reranker_model, self.reranker_base_url),
        ):
            if provider == "none":
                continue
            if not model.strip():
                raise ValueError(f"{component}_model must not be empty when {component}_provider is enabled")
            _validate_url(base_url, f"{component.upper()}_BASE_URL")
        # 确保 ChromaDB 持久化目录存在
        if not self.chroma_persist_dir.exists():
            self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        if not self.bm25_index_path.parent.exists():
            self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.kb_data_root.exists():
            self.kb_data_root.mkdir(parents=True, exist_ok=True)


def _validate_url(url: str, name: str) -> str:
    """验证 URL 格式，确保以 HTTP 或 HTTPS 开头。

    Args:
        url: 待验证的 URL 字符串。
        name: URL 的参数名称，用于错误提示。

    Returns:
        验证通过的 URL 字符串。

    Raises:
        ValueError: 当 URL 不以 http:// 或 https:// 开头时。
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"{name} must start with http:// or https://")
    return url


def _normalize_provider(value: str | None, *, default: str) -> str:
    """规范化模型服务提供商名称。

    将各种别名统一转换为标准提供商名称（vllm / ollama / none）。

    Args:
        value: 原始提供商名称，可以为 None。
        default: 当 value 为 None 时的默认值。

    Returns:
        规范化后的提供商名称。

    Raises:
        ValueError: 当提供商名称不被支持时。
    """
    normalized = (value or default).strip().lower().replace("_", "-")
    aliases = {
        "openai": "vllm",
        "openai-compatible": "vllm",
        "local-vllm": "vllm",
        "vlmm": "vllm",
        "disabled": "none",
        "off": "none",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"vllm", "ollama", "none"}:
        raise ValueError(f"Unsupported provider: {normalized}")
    return normalized


def _resolve_component_base_url(
    *,
    component_name: str,
    provider: str,
    generic_env: str,
    vllm_env: str,
    ollama_env: str,
    shared_vllm_base_url: str,
    shared_ollama_base_url: str,
) -> str:
    """根据提供商类型解析组件的基础 URL。

    按优先级从环境变量中读取 URL，若未设置则使用共享默认值。

    Args:
        component_name: 组件名称（用于错误提示）。
        provider: 模型服务提供商（vllm / ollama / none）。
        generic_env: 通用环境变量名称。
        vllm_env: vLLM 专用环境变量名称。
        ollama_env: Ollama 专用环境变量名称。
        shared_vllm_base_url: vLLM 共享基础 URL 默认值。
        shared_ollama_base_url: Ollama 共享基础 URL 默认值。

    Returns:
        解析后的基础 URL 字符串。若提供商为 none 则返回空字符串。
    """
    if provider == "none":
        return ""

    default = shared_ollama_base_url if provider == "ollama" else shared_vllm_base_url
    if provider == "ollama":
        candidates = [os.getenv(ollama_env), os.getenv(generic_env)]
    else:
        candidates = [os.getenv(vllm_env), os.getenv(generic_env)]
    return _validate_url(_first_non_empty(*candidates, default=default), component_name)


def _resolve_component_model(
    *,
    provider: str,
    generic_env: str,
    vllm_env: str,
    ollama_env: str,
    default: str,
) -> str:
    """根据提供商类型解析组件的模型名称。

    按优先级从环境变量中读取模型名称，若未设置则使用默认值。

    Args:
        provider: 模型服务提供商（vllm / ollama / none）。
        generic_env: 通用环境变量名称。
        vllm_env: vLLM 专用环境变量名称。
        ollama_env: Ollama 专用环境变量名称。
        default: 默认模型名称。

    Returns:
        解析后的模型名称。若提供商为 none 则返回空字符串。
    """
    if provider == "none":
        return ""

    if provider == "ollama":
        candidates = [os.getenv(ollama_env), os.getenv(generic_env)]
    else:
        candidates = [os.getenv(vllm_env), os.getenv(generic_env)]
    return _first_non_empty(*candidates, default=default)


def _resolve_model_provider() -> str:
    """解析模型服务提供商。

    优先使用 MODEL_PROVIDER 环境变量，若未设置则检查旧版
    LLM_PROVIDER / EMBEDDING_PROVIDER / RERANKER_PROVIDER 环境变量。

    Returns:
        规范化后的模型服务提供商名称。

    Raises:
        ValueError: 当旧版环境变量指向不同的提供商时。
    """
    explicit_provider = os.getenv("MODEL_PROVIDER")
    if explicit_provider:
        return _normalize_provider(explicit_provider, default="vllm")

    # 检查旧版环境变量，确保三者一致
    legacy_providers = [
        _normalize_provider(os.getenv("LLM_PROVIDER"), default="vllm"),
        _normalize_provider(os.getenv("EMBEDDING_PROVIDER"), default="vllm"),
        _normalize_provider(os.getenv("RERANKER_PROVIDER"), default="vllm"),
    ]
    if len(set(legacy_providers)) != 1:
        raise ValueError(
            "MODEL_PROVIDER is not set and legacy provider variables are mixed. "
            "Please set MODEL_PROVIDER to 'ollama' or 'vllm'."
        )
    return legacy_providers[0]


def _normalize_service_root(url: str) -> str:
    """规范化服务根 URL，去除常见的 API 路径后缀。

    Args:
        url: 原始服务 URL。

    Returns:
        去除 API 路径后缀后的根 URL。
    """
    normalized = url.strip().rstrip("/")
    for suffix in (
        "/api/chat",
        "/api/generate",
        "/api/embed",
        "/api/embeddings",
        "/v1/rerank",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1",
    ):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def _ensure_provider_routes_distinct(ollama_routes: dict[str, str], vllm_routes: dict[str, str]) -> None:
    """确保 Ollama 和 vLLM 的路由不指向相同的服务根地址。

    Args:
        ollama_routes: Ollama 组件路由字典（组件名 -> URL）。
        vllm_routes: vLLM 组件路由字典（组件名 -> URL）。

    Raises:
        ValueError: 当 Ollama 和 vLLM 路由存在重叠的服务根地址时。
    """
    ollama_roots = {_normalize_service_root(url) for url in ollama_routes.values() if url}
    vllm_roots = {_normalize_service_root(url) for url in vllm_routes.values() if url}
    overlap = sorted(ollama_roots & vllm_roots)
    if overlap:
        joined = ", ".join(overlap)
        raise ValueError(
            "Ollama routes and vLLM routes must not point to the same service root. "
            f"Overlapping roots: {joined}"
        )


_SETTINGS_TO_ENV_MAP: dict[str, str] = {
    "model_provider": "MODEL_PROVIDER",
    "llm_model": "LLM_MODEL",
    "llm_base_url": "VLLM_LLM_BASE_URL",
    "llm_answer_max_tokens": "LLM_ANSWER_MAX_TOKENS",
    "embedding_model": "EMBEDDING_MODEL",
    "embedding_base_url": "VLLM_EMBED_BASE_URL",
    "reranker_model": "RERANKER_MODEL",
    "reranker_base_url": "VLLM_RERANK_BASE_URL",
    "model_request_timeout": "MODEL_REQUEST_TIMEOUT",
    "vector_top_k": "VECTOR_TOP_K",
    "bm25_top_k": "BM25_TOP_K",
    "hybrid_top_k": "HYBRID_TOP_K",
    "final_top_k": "FINAL_TOP_K",
    "rrf_k": "RRF_K",
    "vector_weight": "VECTOR_WEIGHT",
    "bm25_weight": "BM25_WEIGHT",
    "chunk_size": "CHUNK_SIZE",
    "chunk_overlap": "CHUNK_OVERLAP",
    "collection_name": "COLLECTION_NAME",
    "enable_ocr": "ENABLE_OCR",
    "ocr_lang": "OCR_LANG",
    "enable_vl": "ENABLE_VL",
    "vl_embed_base_url": "VLLM_VL_EMBED_BASE_URL",
    "vl_embed_model": "VL_EMBED_MODEL",
    "vl_rerank_base_url": "VLLM_VL_RERANK_BASE_URL",
    "vl_rerank_model": "VL_RERANK_MODEL",
    "vl_collection_name": "VL_COLLECTION_NAME",
    "vl_image_dpi": "VL_IMAGE_DPI",
    "enable_llm_extraction": "ENABLE_LLM_EXTRACTION",
    "llm_extraction_max_chars": "LLM_EXTRACTION_MAX_CHARS",
    "llm_extraction_concurrency": "LLM_EXTRACTION_CONCURRENCY",
    "llm_extraction_max_output_tokens": "LLM_EXTRACTION_MAX_OUTPUT_TOKENS",
    # 高级 RAG 功能
    "enable_llm_query_rewrite": "ENABLE_LLM_QUERY_REWRITE",
    "llm_query_rewrite_model": "LLM_QUERY_REWRITE_MODEL",
    "multi_angle_query_count": "MULTI_ANGLE_QUERY_COUNT",
    "enable_parent_child_chunking": "ENABLE_PARENT_CHILD_CHUNKING",
    "parent_chunk_size": "PARENT_CHUNK_SIZE",
    "child_chunk_size": "CHILD_CHUNK_SIZE",
    "child_chunk_overlap": "CHILD_CHUNK_OVERLAP",
    "enable_adaptive_rag": "ENABLE_ADAPTIVE_RAG",
    "adaptive_rag_model": "ADAPTIVE_RAG_MODEL",
    "enable_crag": "ENABLE_CRAG",
    "crag_relevance_threshold": "CRAG_RELEVANCE_THRESHOLD",
    "crag_max_retries": "CRAG_MAX_RETRIES",
    "enable_quality_filter": "ENABLE_QUALITY_FILTER",
    "quality_filter_threshold": "QUALITY_FILTER_THRESHOLD",
    "chunking_method": "CHUNKING_METHOD",
    "semantic_similarity_threshold": "SEMANTIC_SIMILARITY_THRESHOLD",
    "enable_context_compression": "ENABLE_CONTEXT_COMPRESSION",
    "context_compression_max_tokens": "CONTEXT_COMPRESSION_MAX_TOKENS",
    "enable_hyde": "ENABLE_HYDE",
    "enable_chunk_denoise": "ENABLE_CHUNK_DENOISE",
    "enable_chunk_dedup": "ENABLE_CHUNK_DEDUP",
    "chunk_dedup_threshold": "CHUNK_DEDUP_THRESHOLD",
}


def _load_persisted_settings() -> None:
    """从 rag_settings.json 加载持久化配置，注入为环境变量。

    仅在环境变量尚未设置时注入，避免覆盖显式设定的环境变量。
    """
    settings_file = Path(__file__).resolve().parent.parent / "rag_settings.json"
    if not settings_file.is_file():
        return
    try:
        data = json.loads(settings_file.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("读取持久化配置文件失败: %s", settings_file)
        return

    injected = 0
    for field, value in data.items():
        env_key = _SETTINGS_TO_ENV_MAP.get(field)
        if not env_key:
            continue
        # 仅在环境变量未显式设置时注入
        if os.getenv(env_key) is None:
            os.environ[env_key] = str(value)
            injected += 1
    if injected:
        logger.info("从 %s 加载了 %d 项持久化配置", settings_file, injected)


def load_config() -> RagConfig:
    """从环境变量加载并构建 RAG 配置对象。

    读取所有相关的环境变量，解析并验证后返回完整的 RagConfig 实例。

    Returns:
        经过验证的 RagConfig 配置对象。

    Raises:
        ValueError: 当配置参数不合法时。
    """
    load_dotenv()  # 从 .env 文件加载环境变量

    # 从持久化配置文件加载：仅补充未在环境中显式设置的项
    _load_persisted_settings()

    tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip() or None
    tessdata_prefix = os.getenv("TESSDATA_PREFIX", "").strip() or None

    # 解析 vLLM 共享基础 URL
    shared_vllm_base_url = _validate_url(
        _first_non_empty(
            os.getenv("VLLM_BASE_URL"),
            os.getenv("MODEL_BASE_URL"),
            default="http://127.0.0.1:18000",
        ),
        "VLLM_BASE_URL",
    )

    # 解析 Ollama 基础 URL
    ollama_base_url = _validate_url(
        _first_non_empty(
            os.getenv("OLLAMA_BASE_URL"),
            default="http://127.0.0.1:11434",
        ),
        "OLLAMA_BASE_URL",
    )

    # 构建 vLLM 各组件路由
    vllm_routes = {
        "llm": _validate_url(
            _first_non_empty(
                os.getenv("VLLM_LLM_BASE_URL"),
                default=shared_vllm_base_url,
            ),
            "VLLM_LLM_BASE_URL",
        ),
        "embedding": _validate_url(
            _first_non_empty(
                os.getenv("VLLM_EMBED_BASE_URL"),
                default="http://127.0.0.1:18001",
            ),
            "VLLM_EMBED_BASE_URL",
        ),
        "reranker": _validate_url(
            _first_non_empty(
                os.getenv("VLLM_RERANK_BASE_URL"),
                default="http://127.0.0.1:18002",
            ),
            "VLLM_RERANK_BASE_URL",
        ),
    }
    # 构建 Ollama 各组件路由
    ollama_routes = {
        "llm": _validate_url(
            _first_non_empty(
                os.getenv("OLLAMA_LLM_BASE_URL"),
                default=ollama_base_url,
            ),
            "OLLAMA_LLM_BASE_URL",
        ),
        "embedding": _validate_url(
            _first_non_empty(
                os.getenv("OLLAMA_EMBED_BASE_URL"),
                default=ollama_base_url,
            ),
            "OLLAMA_EMBED_BASE_URL",
        ),
        "reranker": _validate_url(
            _first_non_empty(
                os.getenv("OLLAMA_RERANK_BASE_URL"),
                default=ollama_base_url,
            ),
            "OLLAMA_RERANK_BASE_URL",
        ),
    }
    # 确保 Ollama 和 vLLM 路由不重叠
    _ensure_provider_routes_distinct(ollama_routes, vllm_routes)

    # 解析模型服务提供商
    model_provider = _resolve_model_provider()
    llm_provider = model_provider
    embedding_provider = model_provider
    reranker_provider = model_provider

    # 解析各组件的基础 URL
    llm_base_url = _resolve_component_base_url(
        component_name="LLM_BASE_URL",
        provider=llm_provider,
        generic_env="LLM_BASE_URL",
        vllm_env="VLLM_LLM_BASE_URL",
        ollama_env="OLLAMA_LLM_BASE_URL",
        shared_vllm_base_url=vllm_routes["llm"],
        shared_ollama_base_url=ollama_base_url,
    )

    embedding_base_url = _resolve_component_base_url(
        component_name="EMBEDDING_BASE_URL",
        provider=embedding_provider,
        generic_env="EMBEDDING_BASE_URL",
        vllm_env="VLLM_EMBED_BASE_URL",
        ollama_env="OLLAMA_EMBED_BASE_URL",
        shared_vllm_base_url=vllm_routes["embedding"],
        shared_ollama_base_url=ollama_base_url,
    )

    reranker_base_url = _resolve_component_base_url(
        component_name="RERANKER_BASE_URL",
        provider=reranker_provider,
        generic_env="RERANKER_BASE_URL",
        vllm_env="VLLM_RERANK_BASE_URL",
        ollama_env="OLLAMA_RERANK_BASE_URL",
        shared_vllm_base_url=vllm_routes["reranker"],
        shared_ollama_base_url=ollama_base_url,
    )

    # 构建完整的配置对象
    chroma_persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./storage/chroma")).resolve()
    bm25_index_path = Path(os.getenv("BM25_INDEX_PATH", "./storage/bm25/index.pkl")).resolve()
    kb_data_root = Path(os.getenv("KB_DATA_ROOT", "/kb_data")).resolve()
    chroma_persist_dir, bm25_index_path = _resolve_storage_paths(
        chroma_persist_dir,
        bm25_index_path,
    )

    config = RagConfig(
        model_provider=model_provider,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        reranker_provider=reranker_provider,
        vllm_api_key=_first_non_empty(
            os.getenv("VLLM_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
            default="EMPTY",
        ),
        llm_base_url=llm_base_url,
        embedding_base_url=embedding_base_url,
        reranker_base_url=reranker_base_url,
        llm_model=_resolve_component_model(
            provider=llm_provider,
            generic_env="LLM_MODEL",
            vllm_env="VLLM_LLM_MODEL",
            ollama_env="OLLAMA_LLM_MODEL",
            default="Qwen3-122B-A10B",
        ),
        embedding_model=_resolve_component_model(
            provider=embedding_provider,
            generic_env="EMBEDDING_MODEL",
            vllm_env="VLLM_EMBED_MODEL",
            ollama_env="OLLAMA_EMBED_MODEL",
            default="Qwen3-Embedding-4B",
        ),
        reranker_model=_resolve_component_model(
            provider=reranker_provider,
            generic_env="RERANKER_MODEL",
            vllm_env="VLLM_RERANKER_MODEL",
            ollama_env="OLLAMA_RERANKER_MODEL",
            default="Qwen3-Reranker-4B",
        ),
        model_request_timeout=_env_float("MODEL_REQUEST_TIMEOUT", 60.0),
        llm_answer_max_tokens=max(32, _env_int("LLM_ANSWER_MAX_TOKENS", 768)),
        chroma_persist_dir=chroma_persist_dir,
        bm25_index_path=bm25_index_path,
        kb_data_root=kb_data_root,
        collection_name=os.getenv("COLLECTION_NAME", "breeding_knowledge"),
        anonymized_telemetry=_env_bool("ANONYMIZED_TELEMETRY", False),
        chunk_size=_env_int("CHUNK_SIZE", 1200),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 200),
        vector_top_k=_env_int("VECTOR_TOP_K", 20),
        bm25_top_k=_env_int("BM25_TOP_K", 20),
        hybrid_top_k=_env_int("HYBRID_TOP_K", 30),
        final_top_k=_env_int("FINAL_TOP_K", 8),
        rrf_k=_env_int("RRF_K", 60),
        vector_weight=_env_float("VECTOR_WEIGHT", 1.0),
        bm25_weight=_env_float("BM25_WEIGHT", 1.0),
        enable_ocr=_env_bool("ENABLE_OCR", False),
        ocr_lang=os.getenv("OCR_LANG", "chi_sim+eng"),
        tesseract_cmd=tesseract_cmd,
        tessdata_prefix=tessdata_prefix,
        # VL（视觉语言）模型配置
        enable_vl=_env_bool("ENABLE_VL", False),
        vl_embed_base_url=_validate_url(
            _first_non_empty(
                os.getenv("VLLM_VL_EMBED_BASE_URL"),
                default="http://127.0.0.1:18003",
            ),
            "VLLM_VL_EMBED_BASE_URL",
        ),
        vl_embed_model=_first_non_empty(
            os.getenv("VL_EMBED_MODEL"),
            default="Qwen/Qwen3-VL-Embedding-2B",
        ),
        vl_rerank_base_url=_validate_url(
            _first_non_empty(
                os.getenv("VLLM_VL_RERANK_BASE_URL"),
                default="http://127.0.0.1:18004",
            ),
            "VLLM_VL_RERANK_BASE_URL",
        ),
        vl_rerank_model=_first_non_empty(
            os.getenv("VL_RERANK_MODEL"),
            default="Qwen/Qwen3-VL-Reranker-2B",
        ),
        vl_collection_name=_first_non_empty(
            os.getenv("VL_COLLECTION_NAME"),
            default="rag_knowledge_vl",
        ),
        vl_image_dpi=_env_int("VL_IMAGE_DPI", 200),
        # LLM 结构化抽取
        enable_llm_extraction=_env_bool("ENABLE_LLM_EXTRACTION", False),
        llm_extraction_max_chars=_env_int("LLM_EXTRACTION_MAX_CHARS", 4000),
        llm_extraction_concurrency=max(1, _env_int("LLM_EXTRACTION_CONCURRENCY", 4)),
        llm_extraction_max_output_tokens=max(32, _env_int("LLM_EXTRACTION_MAX_OUTPUT_TOKENS", 512)),
        # 高级 RAG 功能
        enable_llm_query_rewrite=_env_bool("ENABLE_LLM_QUERY_REWRITE", False),
        llm_query_rewrite_model=os.getenv("LLM_QUERY_REWRITE_MODEL", ""),
        multi_angle_query_count=_env_int("MULTI_ANGLE_QUERY_COUNT", 3),
        enable_parent_child_chunking=_env_bool("ENABLE_PARENT_CHILD_CHUNKING", False),
        parent_chunk_size=_env_int("PARENT_CHUNK_SIZE", 2000),
        child_chunk_size=_env_int("CHILD_CHUNK_SIZE", 400),
        child_chunk_overlap=_env_int("CHILD_CHUNK_OVERLAP", 50),
        enable_adaptive_rag=_env_bool("ENABLE_ADAPTIVE_RAG", False),
        adaptive_rag_model=os.getenv("ADAPTIVE_RAG_MODEL", ""),
        enable_crag=_env_bool("ENABLE_CRAG", False),
        crag_relevance_threshold=_env_float("CRAG_RELEVANCE_THRESHOLD", 0.5),
        crag_max_retries=_env_int("CRAG_MAX_RETRIES", 1),
        enable_quality_filter=_env_bool("ENABLE_QUALITY_FILTER", False),
        quality_filter_threshold=_env_float("QUALITY_FILTER_THRESHOLD", 0.3),
        chunking_method=os.getenv("CHUNKING_METHOD", "adaptive"),
        semantic_similarity_threshold=_env_float("SEMANTIC_SIMILARITY_THRESHOLD", 0.5),
        enable_context_compression=_env_bool("ENABLE_CONTEXT_COMPRESSION", False),
        context_compression_max_tokens=_env_int("CONTEXT_COMPRESSION_MAX_TOKENS", 2000),
        enable_hyde=_env_bool("ENABLE_HYDE", False),
        enable_chunk_denoise=_env_bool("ENABLE_CHUNK_DENOISE", True),
        enable_chunk_dedup=_env_bool("ENABLE_CHUNK_DEDUP", False),
        chunk_dedup_threshold=_env_float("CHUNK_DEDUP_THRESHOLD", 0.9),
    )
    config.validate()  # 验证配置参数合法性
    return config
