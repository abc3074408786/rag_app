"""
BM25 索引存储与检索模块

提供基于 BM25Okapi 算法的词法检索功能，包括：
- 构建和持久化 BM25 索引
- 从磁盘加载已保存的索引
- 基于关键词的文档检索
"""

# BM25 词法检索引擎封装
# 功能：构建索引、持久化存储、加载索引、关键词检索

from __future__ import annotations
import pickle
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from rag.utils.text import tokenize_for_bm25


@dataclass
class BM25Hit:
    """BM25 检索结果结构。

    Attributes:
        document: 检索到的文档对象。
        score: BM25 相关性得分。
    """
    document: Document  # 检索到的文档
    score: float        # 相关性得分


class BM25Store:
    """BM25 索引存储与检索管理器。

    负责构建 BM25 索引、持久化保存到磁盘、从磁盘加载索引，
    以及基于关键词的文档检索。
    """

    def __init__(self, index_path: Path) -> None:
        """初始化 BM25 索引存储管理器。

        Args:
            index_path: BM25 索引文件的保存路径。
        """
        self.index_path = index_path      # 索引保存路径
        self.documents: list[Document] = []  # 原始文档列表
        self.tokenized_corpus: list[list[str]] = []  # 分词后的语料库
        self.bm25: BM25Okapi | None = None  # BM25 模型实例

    def build(self, documents: list[Document]) -> None:
        """构建 BM25 索引（对所有文档分词）。

        Args:
            documents: 待索引的文档列表。
        """
        self.documents = documents
        self.tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int) -> list[BM25Hit]:
        """检索相似文档。

        Args:
            query: 用户查询文本。
            top_k: 返回结果的最大数量。

        Returns:
            带得分的文档列表，按相关性得分降序排列。
        """
        if self.bm25 is None:
            self.load()

        if self.bm25 is None:
            return []

        # 对查询进行分词
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []

        # 计算得分并排序
        scores = self.bm25.get_scores(tokens)
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda item: float(item[1]), reverse=True)

        # 组装结果（只保留正分）
        hits: list[BM25Hit] = []
        for index, score in indexed_scores[:top_k]:
            if score <= 0:
                continue
            hits.append(BM25Hit(document=self.documents[index], score=float(score)))
        return hits

    def save(self) -> None:
        """将索引持久化保存到文件（pickle 格式）。

        保存内容包括原始文档列表和分词后的语料库。
        BM25 模型会在加载时根据语料库自动重建。
        """
        payload = {
            "documents": [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                }
                for doc in self.documents
            ],
            "tokenized_corpus": self.tokenized_corpus,
        }

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("wb") as fp:
            pickle.dump(payload, fp)

    def load(self) -> None:
        """从文件加载索引并重建 BM25 模型。

        Raises:
            FileNotFoundError: 当索引文件不存在时抛出。
        """
        if not self.index_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {self.index_path}")

        with self.index_path.open("rb") as fp:
            payload = pickle.load(fp)

        self.documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in payload["documents"]
        ]
        self.tokenized_corpus = payload["tokenized_corpus"]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
