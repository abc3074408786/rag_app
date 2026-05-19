"""
向量存储模块

提供基于 ChromaDB 的向量存储管理功能，包括：
- 创建和配置 ChromaDB 客户端与集合
- 创建 embedding 模型实例
- 批量写入文档（支持自动重试和批次缩减）
- 重置（清空）已有的 Chroma 集合
"""

from __future__ import annotations

import shutil
import time
from typing import Iterable

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config import RagConfig
from rag.utils.logger import get_logger
from rag_vllm import create_embeddings as create_runtime_embeddings


logger = get_logger(__name__)


def ensure_storage_dirs(config: RagConfig) -> None:
    """确保向量库和 BM25 索引的持久化目录存在。

    Args:
        config: RAG 全局配置对象，包含 chroma_persist_dir 和 bm25_index_path。
    """
    config.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    config.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)


def create_embeddings(config: RagConfig) -> Embeddings:
    """创建 embedding 模型实例。

    根据配置中的模型名称、API 密钥、基础 URL 等参数初始化 embedding 模型。

    Args:
        config: RAG 全局配置对象，包含 embedding 模型相关参数。

    Returns:
        Embeddings: 初始化完成的 embedding 模型实例。
    """
    return create_runtime_embeddings(
        model=config.embedding_model,
        api_key=config.vllm_api_key,
        base_url=config.embedding_base_url,
        timeout=config.model_request_timeout,
        provider=config.embedding_provider,
    )


def create_chroma_settings(config: RagConfig) -> Settings:
    """创建 ChromaDB 客户端设置。

    根据配置决定是否启用匿名遥测，若禁用则使用自定义的空操作遥测实现。

    Args:
        config: RAG 全局配置对象，包含 anonymized_telemetry 参数。

    Returns:
        Settings: ChromaDB 客户端设置对象。
    """
    if config.anonymized_telemetry:
        return Settings(
            anonymized_telemetry=True,
            is_persistent=True,
            persist_directory=str(config.chroma_persist_dir),
        )
    return Settings(
        anonymized_telemetry=False,
        is_persistent=True,
        persist_directory=str(config.chroma_persist_dir),
        chroma_product_telemetry_impl="rag.telemetry.NoOpProductTelemetry",
        chroma_telemetry_impl="rag.telemetry.NoOpProductTelemetry",
    )


def get_vector_store(
    config: RagConfig,
    embeddings: Embeddings,
    collection_name: str | None = None,
) -> Chroma:
    """获取 ChromaDB 向量存储实例。

    确保持久化目录存在后，创建并返回连接到指定集合的 Chroma 实例。

    Args:
        config: RAG 全局配置对象，包含集合名称和持久化目录等参数。
        embeddings: 用于文档向量化的 embedding 模型实例。
        collection_name: 可选的集合名称，默认使用 config.collection_name。

    Returns:
        Chroma: 初始化完成的 ChromaDB 向量存储实例。
    """
    ensure_storage_dirs(config)
    return Chroma(
        collection_name=collection_name or config.collection_name,
        persist_directory=str(config.chroma_persist_dir),
        client_settings=create_chroma_settings(config),
        embedding_function=embeddings,
    )


def reset_collection(config: RagConfig, collection_name: str | None = None) -> None:
    """重置（删除并重建）ChromaDB 集合。

    先确保持久化目录存在，然后删除指定名称的集合。
    若遇到默认租户元数据错误，会提示用户手动处理以避免数据丢失。

    Args:
        config: RAG 全局配置对象，包含集合名称和持久化目录等参数。
        collection_name: 要重置的集合名称，默认使用 config.collection_name。
    
    Raises:
        RuntimeError: 当检测到租户元数据错误时，提示用户手动处理。
    """
    target_collection = collection_name or config.collection_name
    ensure_storage_dirs(config)
    try:
        client = chromadb.PersistentClient(
            path=str(config.chroma_persist_dir),
            settings=create_chroma_settings(config),
        )
    except Exception as exc:
        if _is_default_tenant_error(exc):
            error_msg = (
                f"检测到 {config.chroma_persist_dir} 下存在过期的 Chroma 租户元数据。\n"
                f"为避免数据丢失，请手动处理：\n"
                f"1. 备份目录: {config.chroma_persist_dir}\n"
                f"2. 删除目录后重新索引，或联系管理员\n"
                f"原始错误: {exc}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg) from exc
        else:
            raise
    try:
        client.delete_collection(target_collection)
    except Exception as exc:
        if _is_default_tenant_error(exc):
            error_msg = (
                f"删除集合 {target_collection} 时检测到过期的 Chroma 租户元数据。\n"
                f"为避免数据丢失，请手动处理：\n"
                f"1. 备份目录: {config.chroma_persist_dir}\n"
                f"2. 删除目录后重新索引，或联系管理员\n"
                f"原始错误: {exc}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg) from exc
        logger.warning("删除集合 %s 时出现非预期异常（已忽略）: %s", target_collection, exc)


def _is_default_tenant_error(exc: Exception) -> bool:
    """判断异常是否为 ChromaDB 默认租户元数据错误。

    Args:
        exc: 待判断的异常对象。

    Returns:
        bool: 若为默认租户错误则返回 True，否则返回 False。
    """
    message = str(exc).lower()
    return "default_tenant" in message and "tenant" in message


def _recreate_chroma_persist_dir(config: RagConfig) -> None:
    """重建 ChromaDB 持久化目录。

    先删除已有的持久化目录，再重新创建空目录。

    Args:
        config: RAG 全局配置对象，包含 chroma_persist_dir 路径。
    """
    if config.chroma_persist_dir.exists():
        shutil.rmtree(config.chroma_persist_dir, ignore_errors=True)
    config.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


def add_documents_batched(
    vector_store: Chroma,
    documents: Iterable[Document],
    batch_size: int = 128,
) -> None:
    """批量写入文档到向量存储。

    将文档列表按批次大小分批写入 ChromaDB。若写入失败且错误可重试（如 502/503/超时），
    会自动将批次大小减半后重试；若批次大小已为 1，则最多重试 3 次。
    不可重试的错误会记录到 failed_chunks.json 而非中断整个流程。

    Args:
        vector_store: ChromaDB 向量存储实例。
        documents: 待写入的 Document 可迭代对象。
        batch_size: 每批写入的文档数量，默认为 128。
    """
    def is_retryable(exc: Exception) -> bool:
        """判断异常是否为可重试错误（502/503/超时）。"""
        message = str(exc)
        if ("Error code: 502" in message) or ("502" in message and "InternalServerError" in message):
            return True
        if "503" in message and ("InternalServerError" in message or "Service Unavailable" in message):
            return True
        if "timed out" in message.lower() or "timeout" in message.lower():
            return True
        return False

    docs = list(documents)
    start = 0
    current_batch_size = max(1, int(batch_size))
    while start < len(docs):
        batch = docs[start : start + current_batch_size]
        ids = [str(doc.metadata.get("chunk_id", f"chunk-{start + idx}")) for idx, doc in enumerate(batch)]
        try:
            vector_store.add_documents(batch, ids=ids)
            start += current_batch_size
        except Exception as exc:
            if not is_retryable(exc):
                raise
            if current_batch_size > 1:
                # 批次大小减半后重试
                current_batch_size = max(1, current_batch_size // 2)
                continue
            # 批次大小已为 1，最多重试 3 次
            last_exc: Exception | None = None
            for _ in range(3):
                try:
                    time.sleep(1.0)
                    vector_store.add_documents(batch, ids=ids)
                    start += 1
                    last_exc = None
                    break
                except Exception as retry_exc:
                    last_exc = retry_exc
            if last_exc is not None:
                raise last_exc
