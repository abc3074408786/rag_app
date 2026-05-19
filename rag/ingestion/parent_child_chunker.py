# -*- coding: utf-8 -*-
"""
父子分块模块

功能：将文档先按大块（父块）切分，再将每个父块细分为小块（子块）。
索引时存储子块，但为每个子块记录父块 ID。
检索时命中子块后，可通过父块 ID 扩展获取完整的父块上下文。

优势：
- 子块粒度小，检索精度高
- 父块提供完整上下文，减少信息丢失
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document

from rag.config import RagConfig
from rag.utils.logger import get_logger
from rag.utils.text import build_chunk_id


class ParentChildChunker:
    """父子分块器：生成父块和子块的层次分块结构。"""

    def __init__(self, config: RagConfig) -> None:
        """初始化父子分块器。

        Args:
            config: RAG 配置，使用 parent_chunk_size / child_chunk_size / child_chunk_overlap。
        """
        self.parent_size = config.parent_chunk_size
        self.child_size = config.child_chunk_size
        self.child_overlap = config.child_chunk_overlap
        self.logger = get_logger(__name__)

    def split_documents(self, documents: list[Document]) -> tuple[list[Document], list[Document]]:
        """对文档列表执行父子分块。

        Args:
            documents: 解析后的 Document 列表。

        Returns:
            (parent_chunks, child_chunks) 元组。
            child_chunks 的 metadata 中包含 parent_chunk_id 用于关联。
        """
        all_parents: list[Document] = []
        all_children: list[Document] = []

        for doc in documents:
            parents, children = self._split_single(doc)
            all_parents.extend(parents)
            all_children.extend(children)

        self.logger.info(
            "父子分块完成：输入文档数=%d，父块=%d，子块=%d",
            len(documents), len(all_parents), len(all_children),
        )
        return all_parents, all_children

    def _split_single(self, document: Document) -> tuple[list[Document], list[Document]]:
        """对单个文档进行父子分块。"""
        text = document.page_content
        metadata = document.metadata
        source = metadata.get("source", "unknown")

        parents: list[Document] = []
        children: list[Document] = []

        # 按 parent_size 切分父块
        parent_texts = self._split_text(text, self.parent_size, overlap=0)

        for p_idx, parent_text in enumerate(parent_texts):
            # 生成父块 ID
            parent_id = hashlib.md5(
                f"{source}:parent:{p_idx}:{parent_text[:100]}".encode()
            ).hexdigest()

            parent_meta = dict(metadata)
            parent_meta["chunk_type"] = "parent"
            parent_meta["parent_chunk_id"] = parent_id
            parent_meta["chunk_index"] = p_idx
            parent_meta["chunk_id"] = build_chunk_id(source, metadata.get("page", "na"), p_idx, parent_text)

            parents.append(Document(page_content=parent_text, metadata=parent_meta))

            # 将父块细分为子块
            child_texts = self._split_text(parent_text, self.child_size, self.child_overlap)
            for c_idx, child_text in enumerate(child_texts):
                child_meta = dict(metadata)
                child_meta["chunk_type"] = "child"
                child_meta["parent_chunk_id"] = parent_id
                child_meta["chunk_index"] = p_idx * 1000 + c_idx  # 全局排序
                child_meta["child_index"] = c_idx
                child_meta["chunk_id"] = build_chunk_id(
                    source, metadata.get("page", "na"),
                    p_idx * 1000 + c_idx, child_text,
                )
                children.append(Document(page_content=child_text, metadata=child_meta))

        return parents, children

    @staticmethod
    def _split_text(text: str, size: int, overlap: int = 0) -> list[str]:
        """将文本按固定大小切分。"""
        if len(text) <= size:
            return [text] if text.strip() else []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(text):
                break
            start = end - overlap
        return chunks
