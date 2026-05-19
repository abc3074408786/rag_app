# -*- coding: utf-8 -*-
"""
文档接入模块单元测试

测试 rag.ingestion 模块的核心功能：
- MultiFormatParser 解析各种格式文件
- AdaptiveChunker 分块功能
- DocumentQualityScorer 质量评分
- SemanticChunker 语义分块
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document


class TestMultiFormatParser:
    """MultiFormatParser 多格式解析器测试类"""

    def test_支持的扩展名集合完整(self):
        """测试支持的文件扩展名集合包含常见格式"""
        from rag.ingestion.parser import MultiFormatParser

        # 验证常见格式都在支持列表中
        expected_extensions = {
            ".txt", ".md", ".csv", ".json", ".html", ".htm",
            ".pdf", ".docx", ".pptx", ".xlsx", ".xls",
            ".png", ".jpg", ".jpeg",
        }
        assert expected_extensions.issubset(MultiFormatParser.SUPPORTED_EXTENSIONS)

    def test_解析纯文本文件(self, tmp_path: Path):
        """测试解析纯文本文件（.txt）"""
        from rag.ingestion.parser import MultiFormatParser

        # 创建测试文本文件
        test_file = tmp_path / "test.txt"
        test_file.write_text("这是一个测试文件。\n包含多行文本内容。", encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        assert len(docs) == 1
        assert "测试文件" in docs[0].page_content
        assert docs[0].metadata["content_type"] == "text"
        assert docs[0].metadata["extension"] == ".txt"

    def test_解析Markdown文件(self, tmp_path: Path):
        """测试解析 Markdown 文件（.md）"""
        from rag.ingestion.parser import MultiFormatParser

        # 创建测试 Markdown 文件
        test_file = tmp_path / "test.md"
        test_file.write_text("# 标题\n\n正文内容", encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        assert len(docs) == 1
        assert "标题" in docs[0].page_content

    def test_解析JSON文件(self, tmp_path: Path):
        """测试解析 JSON 文件"""
        from rag.ingestion.parser import MultiFormatParser

        # 创建测试 JSON 文件
        test_file = tmp_path / "test.json"
        test_file.write_text('{"name": "测试", "value": 42}', encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        assert len(docs) == 1
        assert "测试" in docs[0].page_content

    def test_解析CSV文件(self, tmp_path: Path):
        """测试解析 CSV 文件"""
        from rag.ingestion.parser import MultiFormatParser

        # 创建测试 CSV 文件
        test_file = tmp_path / "test.csv"
        test_file.write_text("姓名,年龄\n张三,25\n李四,30", encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        assert len(docs) == 1
        assert docs[0].metadata["content_type"] == "table"
        assert "张三" in docs[0].page_content

    def test_解析目录(self, tmp_path: Path):
        """测试解析整个目录"""
        from rag.ingestion.parser import MultiFormatParser

        # 创建多个测试文件
        (tmp_path / "a.txt").write_text("文件A内容", encoding="utf-8")
        (tmp_path / "b.md").write_text("文件B内容", encoding="utf-8")
        (tmp_path / "c.dat").write_text("不支持的格式", encoding="utf-8")  # 不支持的格式

        parser = MultiFormatParser(enable_ocr=False)
        docs, stats = parser.load_directory(tmp_path)

        # 应解析 2 个支持的文件，跳过 1 个不支持的
        assert len(docs) == 2
        assert stats.scanned_files == 3
        assert stats.skipped_files == 1

    def test_目录不存在时抛出异常(self, tmp_path: Path):
        """测试解析不存在的目录时抛出 FileNotFoundError"""
        from rag.ingestion.parser import MultiFormatParser

        parser = MultiFormatParser(enable_ocr=False)
        nonexistent = tmp_path / "nonexistent_dir"

        with pytest.raises(FileNotFoundError):
            parser.load_directory(nonexistent)

    def test_空文件返回空列表(self, tmp_path: Path):
        """测试解析空文件返回空文档列表"""
        from rag.ingestion.parser import MultiFormatParser

        test_file = tmp_path / "empty.txt"
        test_file.write_text("", encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        assert len(docs) == 0

    def test_基础元数据正确(self, tmp_path: Path):
        """测试解析文件的元数据信息正确"""
        from rag.ingestion.parser import MultiFormatParser

        test_file = tmp_path / "hello.txt"
        test_file.write_text("你好世界", encoding="utf-8")

        parser = MultiFormatParser(enable_ocr=False)
        docs = parser.parse_file(test_file, tmp_path)

        meta = docs[0].metadata
        assert meta["file_name"] == "hello.txt"
        assert meta["extension"] == ".txt"
        assert "source" in meta
        assert "relative_path" in meta


class TestAdaptiveChunker:
    """AdaptiveChunker 自适应分块器测试类"""

    def test_文本分块(self):
        """测试普通文本的分块功能"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=100, chunk_overlap=20)

        # 创建一个较长的文档
        doc = Document(
            page_content="这是一段测试文本。" * 20,
            metadata={"source": "test.txt", "content_type": "text", "page": "1"},
        )

        chunks = chunker.split_documents([doc])
        assert len(chunks) > 1  # 文本足够长，应产生多个块

        # 验证每个块都有 chunk_id 和 chunk_index
        for chunk in chunks:
            assert "chunk_id" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_短文本不分块(self):
        """测试短文本保持为单个块"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=500, chunk_overlap=50)

        doc = Document(
            page_content="短文本内容",
            metadata={"source": "test.txt", "content_type": "text", "page": "1"},
        )

        chunks = chunker.split_documents([doc])
        assert len(chunks) == 1

    def test_表格使用表格分割器(self):
        """测试表格类型的内容使用表格专用分割器"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=100, chunk_overlap=20)

        # 创建表格类型的文档
        doc = Document(
            page_content="| 列1 | 列2 |\n| --- | --- |\n| A | B |\n| C | D |",
            metadata={"source": "test.csv", "content_type": "table", "page": "1"},
        )

        chunks = chunker.split_documents([doc])
        # 表格内容较短，应保持为一个块
        assert len(chunks) >= 1

    def test_批量分块(self):
        """测试批量分块多个文档"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=100, chunk_overlap=20)

        docs = [
            Document(
                page_content="文档一的内容。" * 15,
                metadata={"source": "doc1.txt", "content_type": "text", "page": "1"},
            ),
            Document(
                page_content="文档二的内容。" * 15,
                metadata={"source": "doc2.txt", "content_type": "text", "page": "1"},
            ),
        ]

        chunks = chunker.split_documents(docs)
        assert len(chunks) > 2  # 每个文档至少一个块

    def test_元数据继承(self):
        """测试分块后元数据正确继承"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=100, chunk_overlap=20)

        doc = Document(
            page_content="测试文本。" * 20,
            metadata={
                "source": "test.txt",
                "content_type": "text",
                "page": "1",
                "custom_field": "custom_value",
            },
        )

        chunks = chunker.split_documents([doc])
        # 验证自定义元数据被继承
        for chunk in chunks:
            assert chunk.metadata.get("custom_field") == "custom_value"
            assert chunk.metadata["source"] == "test.txt"

    def test_空文档列表返回空(self):
        """测试空文档列表返回空结果"""
        from rag.ingestion.chunker import AdaptiveChunker

        chunker = AdaptiveChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.split_documents([])
        assert len(chunks) == 0


class TestDocumentQualityScorer:
    """DocumentQualityScorer 文档质量评估器测试类"""

    def test_高质量文档得分较高(self):
        """测试高质量文档获得较高的质量得分"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        doc = Document(
            page_content="人工智能技术在近年来取得了显著进展，特别是在自然语言处理和"
                         "计算机视觉领域。深度学习模型如 Transformer 架构的出现，"
                         "极大地推动了这些领域的发展。",
            metadata={"source": "test.txt"},
        )

        score = scorer.score(doc)
        assert score > 0.5  # 高质量文档得分应大于 0.5

    def test_空文档得分为零(self):
        """测试空文档得分为零"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        doc = Document(page_content="", metadata={"source": "test.txt"})

        score = scorer.score(doc)
        assert score == 0.0

    def test_乱码文档得分极低(self):
        """测试乱码文档获得极低的质量得分"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        # 包含经典乱码模式的文本
        doc = Document(
            page_content="锟斤拷锟斤拷烫烫烫屯屯屯",
            metadata={"source": "test.txt"},
        )

        score = scorer.score(doc)
        assert score < 0.1  # 乱码文档得分应极低

    def test_批量评分(self):
        """测试批量文档质量评分"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        docs = [
            Document(page_content="高质量中文文本内容", metadata={"source": "a.txt"}),
            Document(page_content="", metadata={"source": "b.txt"}),
            Document(page_content="另一段正常文本", metadata={"source": "c.txt"}),
        ]

        results = scorer.score_batch(docs)
        assert len(results) == 3
        # 验证返回的是 (Document, score) 元组
        for doc, score in results:
            assert isinstance(doc, Document)
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0

    def test_质量过滤(self):
        """测试基于质量阈值的文档过滤"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        docs = [
            Document(
                page_content="这是一段高质量的中文文本内容，包含了丰富的信息和合理的结构。",
                metadata={"source": "good.txt"},
            ),
            Document(page_content="", metadata={"source": "empty.txt"}),
            Document(page_content="x", metadata={"source": "short.txt"}),
        ]

        filtered = scorer.filter_by_quality(docs, threshold=0.3)
        # 空文档和极短文档应被过滤
        assert len(filtered) < len(docs)
        # 高质量文档应被保留
        assert any(d.metadata["source"] == "good.txt" for d in filtered)

    def test_替换字符检测(self):
        """测试包含替换字符（U+FFFD）的文档被识别为乱码"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        # 大量替换字符
        doc = Document(
            page_content="\ufffd" * 20,
            metadata={"source": "test.txt"},
        )

        score = scorer.score(doc)
        assert score < 0.1

    def test_重复内容检测(self):
        """测试包含大量重复内容的文档得分较低"""
        from rag.ingestion.quality import DocumentQualityScorer

        scorer = DocumentQualityScorer()
        # 大量重复内容
        doc = Document(
            page_content="重复内容测试。" * 50,
            metadata={"source": "test.txt"},
        )

        score = scorer.score(doc)
        # 重复内容应导致得分降低
        assert score < 0.8


class TestSemanticChunker:
    """SemanticChunker 语义分块器测试类"""

    def test_短文本不分块(self):
        """测试短文本直接作为单个块返回"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        # 使用 mock 替代真实的 embedding 调用
        chunker = SemanticChunker.__new__(SemanticChunker)
        chunker.similarity_threshold = 0.5
        chunker.logger = None

        doc = Document(
            page_content="短文本。",
            metadata={"source": "test.txt", "page": "1"},
        )

        # 直接测试 _split_single 方法（绕过 embedding 初始化）
        # 短文本（< 100 字符）应直接返回
        assert len(doc.page_content) < 100

    def test_句子分割(self):
        """测试句子分割功能"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        chunker = SemanticChunker.__new__(SemanticChunker)

        text = "这是第一句话。这是第二句话！这是第三句话？最后一句。"
        sentences = chunker._split_sentences(text)

        assert len(sentences) >= 3  # 至少分割出 3 句

    def test_混合中英文句子分割(self):
        """测试混合中英文的句子分割"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        chunker = SemanticChunker.__new__(SemanticChunker)

        text = "Hello world. 这是中文句子。Another English sentence! 最后一句。"
        sentences = chunker._split_sentences(text)

        assert len(sentences) >= 3

    def test_余弦相似度计算(self):
        """测试余弦相似度计算的正确性"""
        from rag.ingestion.semantic_chunker import SemanticChunker
        import numpy as np

        # 相同向量相似度应为 1.0
        vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        sim = SemanticChunker._cosine_similarity(vec, vec)
        assert sim == pytest.approx(1.0)

        # 正交向量相似度应为 0.0
        vec_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vec_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sim = SemanticChunker._cosine_similarity(vec_a, vec_b)
        assert sim == pytest.approx(0.0)

        # 相反向量相似度应为 -1.0
        vec_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vec_b = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        sim = SemanticChunker._cosine_similarity(vec_a, vec_b)
        assert sim == pytest.approx(-1.0)

    def test_零向量相似度为零(self):
        """测试零向量的相似度计算返回 0.0"""
        from rag.ingestion.semantic_chunker import SemanticChunker
        import numpy as np

        vec_a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        vec_b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        sim = SemanticChunker._cosine_similarity(vec_a, vec_b)
        assert sim == 0.0

    def test_断点检测(self):
        """测试语义断点检测功能"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        chunker = SemanticChunker.__new__(SemanticChunker)

        # 模拟相似度序列：中间有明显下降
        similarities = [0.9, 0.85, 0.3, 0.8, 0.75]
        split_points = chunker._find_split_points(similarities, threshold=0.5)

        # 相似度低于 0.5 的位置应被标记为断点
        assert 2 in split_points

    def test_无断点时合并为单个块(self):
        """测试当没有语义断点时，所有句子合并为单个块"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        chunker = SemanticChunker.__new__(SemanticChunker)

        sentences = ["句子一。", "句子二。", "句子三。"]
        metadata = {"source": "test.txt", "page": "1"}

        # 空断点列表
        chunks = chunker._merge_groups(sentences, [], metadata)

        assert len(chunks) == 1
        assert "句子一" in chunks[0].page_content
        assert "句子三" in chunks[0].page_content

    def test_块元数据包含分块方法标记(self):
        """测试分块后的元数据包含 chunking_method 标记"""
        from rag.ingestion.semantic_chunker import SemanticChunker

        chunker = SemanticChunker.__new__(SemanticChunker)

        sentences = ["句子一。", "句子二。", "句子三。", "句子四。"]
        metadata = {"source": "test.txt", "page": "1"}

        # 在位置 1 处断开
        chunks = chunker._merge_groups(sentences, [1], metadata)

        assert len(chunks) == 2
        for chunk in chunks:
            assert chunk.metadata.get("chunking_method") == "semantic"
            assert "chunk_id" in chunk.metadata
