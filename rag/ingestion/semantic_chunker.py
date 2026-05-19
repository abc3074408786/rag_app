# -*- coding: utf-8 -*-
"""
语义分块器模块

功能：基于 embedding 相似度进行语义感知的文本分块。
与传统的固定长度分块不同，语义分块器通过计算相邻句子的语义相似度，
在语义发生显著变化的位置（语义断点）进行切分，
从而保证每个文本块内部的语义连贯性。

工作流程：
1. 将文档按句子分割
2. 计算相邻句子之间的 embedding 相似度
3. 根据相似度阈值找到语义断点
4. 在断点处将句子合并为语义连贯的文本块
"""

from __future__ import annotations

import re

import numpy as np
from langchain_core.documents import Document

from rag.config import RagConfig
from rag.utils.logger import get_logger
from rag.utils.text import build_chunk_id
from rag_vllm import create_embeddings


class SemanticChunker:
    """基于 embedding 相似度的语义分块器。

    通过分析相邻句子之间的语义相似度变化，
    在语义转折处自动切分文本，生成语义连贯的文档块。
    """

    def __init__(
        self,
        config: RagConfig,
        similarity_threshold: float = 0.5,
    ) -> None:
        """初始化语义分块器。

        Args:
            config: RAG 全局配置对象，包含 embedding 模型名称、API 地址等参数。
            similarity_threshold: 语义断点判定阈值，相邻句子相似度低于此值时视为断点。
                默认 0.5，值越大切分越细，值越小切分越粗。
        """
        self.config = config
        self.similarity_threshold = similarity_threshold
        self.logger = get_logger(__name__)

        # 初始化 embedding 模型（用于计算句子语义相似度）
        self.embeddings = create_embeddings(
            model=config.embedding_model,
            api_key=config.vllm_api_key,
            base_url=config.embedding_base_url,
            timeout=config.model_request_timeout,
            provider=config.embedding_provider,
        )

        self.logger.info(
            "语义分块器初始化完成，相似度阈值=%.2f",
            similarity_threshold,
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """对文档列表执行语义分块。

        Args:
            documents: 待分块的 Document 对象列表。

        Returns:
            语义分块后的 Document 列表。
        """
        all_chunks: list[Document] = []

        for doc in documents:
            chunks = self._split_single(doc)
            all_chunks.extend(chunks)

        self.logger.info(
            "语义分块完成：输入文档数=%d，输出块数=%d",
            len(documents),
            len(all_chunks),
        )
        return all_chunks

    def _split_single(self, document: Document) -> list[Document]:
        """对单个文档执行语义分块。

        流程：句子分割 → 计算相似度 → 找断点 → 合并为块。

        Args:
            document: 待分块的单个 Document 对象。

        Returns:
            分块后的 Document 列表。
        """
        text = document.page_content
        metadata = document.metadata

        # 如果文本过短，直接作为单个块返回
        if len(text) < 100:
            return [document]

        # 步骤1：将文本分割为句子列表
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [document]

        # 步骤2：计算相邻句子之间的语义相似度
        similarities = self._compute_similarities(sentences)

        # 步骤3：根据阈值找到语义断点
        split_points = self._find_split_points(similarities, self.similarity_threshold)

        # 步骤4：按断点将句子合并为文本块
        chunks = self._merge_groups(sentences, split_points, metadata)

        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """将文本按句子分割。

        支持中文和英文的句子边界检测：
        - 中文：以句号、问号、感叹号、分号作为句子结束标记
        - 英文：以句号、问号、感叹号作为句子结束标记
        - 同时保留段落分隔（换行符）

        Args:
            text: 待分割的文本字符串。

        Returns:
            句子字符串列表。
        """
        # 按句子结束符分割，保留分隔符
        # 匹配中文和英文的句子结束符
        sentence_pattern = r"[^。！？；!?\n]+[。！？；!?\n]?"
        raw_sentences = re.findall(sentence_pattern, text)

        # 过滤空句子并去除首尾空白
        sentences = [s.strip() for s in raw_sentences if s.strip()]

        return sentences

    def _compute_similarities(self, sentences: list[str]) -> list[float]:
        """计算相邻句子之间的语义相似度。

        使用 embedding 模型将每个句子编码为向量，
        然后计算相邻句子向量之间的余弦相似度。

        Args:
            sentences: 句子字符串列表。

        Returns:
            相似度列表，长度为 len(sentences) - 1，
            第 i 个值表示第 i 句和第 i+1 句之间的相似度。
        """
        if len(sentences) <= 1:
            return []

        try:
            # 批量编码所有句子为向量
            vectors = self.embeddings.embed_documents(sentences)
            # 转换为 numpy 数组便于计算
            vectors_np = np.array(vectors, dtype=np.float32)

            # 计算相邻句子的余弦相似度
            similarities: list[float] = []
            for i in range(len(vectors_np) - 1):
                sim = self._cosine_similarity(vectors_np[i], vectors_np[i + 1])
                similarities.append(float(sim))

            return similarities

        except Exception as exc:
            # embedding 计算失败时记录警告，返回均匀分布的默认相似度
            self.logger.warning("计算句子相似度失败，使用默认值: %s", exc)
            return [0.8] * (len(sentences) - 1)

    def _find_split_points(
        self,
        similarities: list[float],
        threshold: float,
    ) -> list[int]:
        """根据相似度阈值找到语义断点位置。

        当相邻句子的相似度低于阈值时，在该位置标记为语义断点。
        同时应用最小块长度约束，避免生成过短的文本块。

        Args:
            similarities: 相邻句子相似度列表。
            threshold: 相似度阈值，低于此值视为断点。

        Returns:
            断点索引列表，每个索引表示在该位置之后切分。
        """
        split_points: list[int] = []
        # 最小块长度（句子数），避免生成过短的块
        min_chunk_sentences = 2

        # 距离上一个断点的最小间隔
        last_split = -min_chunk_sentences # 初始化为负值，确保第一个句子被考虑

        for i, sim in enumerate(similarities): # 遍历相似度列表
            # 相似度低于阈值且距离上一个断点足够远
            if sim < threshold and (i - last_split) >= min_chunk_sentences:
                split_points.append(i)
                last_split = i

        return split_points

    def _merge_groups(
        self,
        sentences: list[str],
        split_points: list[int],
        metadata: dict,
    ) -> list[Document]:
        """按语义断点将句子合并为文本块。

        在每个断点位置切分句子列表，将连续的句子合并为一个文本块，
        并为每个块生成元数据信息。

        Args:
            sentences: 句子字符串列表。
            split_points: 断点索引列表。
            metadata: 原始文档的元数据字典。

        Returns:
            合并后的 Document 列表。
        """
        if not split_points:
            # 无断点，整个文档作为一个块
            merged_text = "".join(sentences)
            return [Document(page_content=merged_text, metadata=metadata)] # 返回单个文档块

        

        chunks: list[Document] = []
        # 在断点列表末尾添加最后一个句子的索引，确保最后一段也被包含
        boundaries = split_points + [len(sentences) - 1] # 添加最后一个句子的索引

        start = 0 # 初始化起始索引
        for chunk_index, end in enumerate(boundaries):
            # 提取该块包含的句子（end 索引的句子也包含在内）
            group = sentences[start:end + 1] 
            merged_text = "".join(group)

            if not merged_text.strip(): # 跳过空文本块
                start = end + 1
                continue

            # 构建块元数据（继承原始元数据并添加块索引信息）
            chunk_metadata = dict(metadata)
            chunk_metadata["chunk_index"] = chunk_index
            source = metadata.get("source", "unknown")
            page = metadata.get("page", "na")
            chunk_metadata["chunk_id"] = build_chunk_id(source, page, chunk_index, merged_text)
            chunk_metadata["chunking_method"] = "semantic"  # 标记语义分块方法

            chunks.append(Document(page_content=merged_text, metadata=chunk_metadata)) # 添加合并后的文本块
            # 更新起始索引，准备处理下一个块
            start = end + 1

        return chunks # 返回合并后的文本块列表

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """计算两个向量之间的余弦相似度。

        Args:
            vec_a: 第一个向量（numpy 数组）。
            vec_b: 第二个向量（numpy 数组）。

        Returns:
            余弦相似度值，范围 -1.0 ~ 1.0。
        """
        # 计算向量点积
        dot_product = np.dot(vec_a, vec_b)
        # 计算向量范数
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)

        # 避免除以零
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))
