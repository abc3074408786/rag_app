"""
全量索引流水线模块

提供从源文件到可检索索引的完整流水线：
  解析（多格式文件解析） -> 分块（自适应文本分块） -> 向量写入（ChromaDB） -> BM25 构建
适用于首次建索引或需要完全重建索引的场景。

当启用 VL 模型时（enable_vl=True），会对包含图片的 chunk 额外使用 VL Embedding
写入独立的 ChromaDB collection，实现多模态检索。
"""

from __future__ import annotations

from pathlib import Path

from rag.config import RagConfig
from rag.ingestion import AdaptiveChunker, MultiFormatParser
from rag.indexing.bm25_store import BM25Store
from rag.indexing.vector_store import (
    add_documents_batched,
    create_embeddings,
    get_vector_store,
    reset_collection,
)
from rag.schemas import IndexStats
from rag.utils.logger import get_logger
from rag.utils.text import prepend_filename_to_chunks


class IndexingPipeline:
    """全量索引流水线：解析源目录中的文件，分块后写入向量库并构建 BM25 索引。"""

    def __init__(self, config: RagConfig) -> None:
        """初始化全量索引流水线。

        Args:
            config: RAG 全局配置对象，包含分块参数、存储路径等。
        """
        self.config = config
        self.logger = get_logger(__name__)

        # 构建 VL 图片保存目录（仅在启用 VL 时）
        vl_image_dir = None
        if config.enable_vl:
            vl_image_dir = Path(config.chroma_persist_dir) / "vl_images"

        self.parser = MultiFormatParser(
            enable_ocr=config.enable_ocr,
            ocr_lang=config.ocr_lang,
            tesseract_cmd=config.tesseract_cmd,
            tessdata_prefix=config.tessdata_prefix,
            vl_image_dir=vl_image_dir,
            vl_image_dpi=config.vl_image_dpi,
        )
        self.chunker = AdaptiveChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

    def run(self, source_dir: str, recreate: bool = True) -> IndexStats:
        """执行全量索引流水线。

        Args:
            source_dir: 待索引的源文件目录路径。
            recreate: 是否在索引前重置（清空）已有的 Chroma 集合，默认为 True。

        Returns:
            IndexStats: 本次索引的统计信息（扫描文件数、跳过文件数、解析单元数、分块数）。

        Raises:
            ValueError: 当未解析到任何内容或未生成任何分块时抛出。
        """
        # 第一步：解析源目录中的所有文件
        self.logger.info("开始解析源目录: %s", source_dir)
        parsed_docs, parse_stats = self.parser.load_directory(source_dir)
        if not parsed_docs:
            raise ValueError("未找到可解析的内容。请检查源文件和解析器依赖项.")

        # 第 1.5 步（可选）：LLM 结构化抽取
        if self.config.enable_llm_extraction:
            from rag.ingestion.metadata_extractor import LLMMetadataExtractor
            extractor = LLMMetadataExtractor(
                self.config,
                max_extract_chars=self.config.llm_extraction_max_chars,
                max_output_tokens=self.config.llm_extraction_max_output_tokens,
                concurrency=self.config.llm_extraction_concurrency,
            )
            parsed_docs = extractor.enrich_documents(parsed_docs)

        # 第 1.7 步（可选）：文档质量过滤
        if self.config.enable_quality_filter:
            from rag.ingestion.quality import DocumentQualityScorer
            scorer = DocumentQualityScorer()
            before_count = len(parsed_docs)
            parsed_docs = scorer.filter_by_quality(
                parsed_docs, threshold=self.config.quality_filter_threshold,
            )
            self.logger.info("质量过滤: %d -> %d 个文档", before_count, len(parsed_docs))
            if not parsed_docs:
                raise ValueError("所有文档在质量过滤后均被移除。请降低 quality_filter_threshold。")

        # 第二步：将解析结果进行文本分块
        self.logger.info("已解析 %s 个单元，开始分块...", len(parsed_docs))

        parent_chunks = None  # 父子分块模式下保存父块

        if self.config.enable_parent_child_chunking:
            from rag.ingestion.parent_child_chunker import ParentChildChunker
            pc_chunker = ParentChildChunker(self.config)
            parent_chunks, chunks = pc_chunker.split_documents(parsed_docs)
            self.logger.info("父子分块: 父块=%d, 子块=%d", len(parent_chunks), len(chunks))
        elif self.config.chunking_method == "semantic":
            from rag.ingestion.semantic_chunker import SemanticChunker
            sem_chunker = SemanticChunker(
                self.config,
                similarity_threshold=self.config.semantic_similarity_threshold,
            )
            chunks = sem_chunker.split_documents(parsed_docs)
        else:
            chunks = self.chunker.split_documents(parsed_docs)

        if not chunks:
            raise ValueError("未生成任何分块。请检查分块策略和解析内容是否分块。")

        # 第 2.1 步：为每个 chunk 注入文件名前缀（解决"文件名 vs 内容"检索盲点）
        injected = prepend_filename_to_chunks(chunks)
        if parent_chunks:
            prepend_filename_to_chunks(parent_chunks)
        self.logger.info("注入文件名前缀: %d / %d 个 chunk", injected, len(chunks))

        # 第 2.3 步（可选）：chunk 去噪（目录页/版权页/页眉页脚/乱码等）
        if self.config.enable_chunk_denoise:
            from rag.ingestion.chunk_denoiser import ChunkDenoiser
            denoiser = ChunkDenoiser()
            before_denoise = len(chunks)
            chunks = denoiser.denoise(chunks)
            self.logger.info("chunk 去噪: %d -> %d", before_denoise, len(chunks))
            if parent_chunks:
                before_parent = len(parent_chunks)
                parent_chunks = denoiser.denoise(parent_chunks)
                self.logger.info("父块去噪: %d -> %d", before_parent, len(parent_chunks))

        # 第 2.5 步（可选）：同库内容级去重（SimHash）
        if self.config.enable_chunk_dedup:
            before_dedup = len(chunks)
            chunks = self._dedup_chunks(chunks)
            self.logger.info("chunk 去重: %d -> %d", before_dedup, len(chunks))

        # 第三步：如需重建，先重置 Chroma 集合
        if recreate:
            self.logger.info("正在重置ChromaDB索引集合: %s", self.config.collection_name)
            reset_collection(self.config)
            if self.config.enable_vl:
                self.logger.info("正在重置 VL ChromaDB 集合: %s", self.config.vl_collection_name)
                reset_collection(self.config, collection_name=self.config.vl_collection_name)
            if self.config.enable_parent_child_chunking:
                parent_col = self.config.collection_name + "_parents"
                self.logger.info("正在重置父块集合: %s", parent_col)
                reset_collection(self.config, collection_name=parent_col)

        # 第四步：将分块批量写入 Chroma 向量库
        self.logger.info("正在写入 %s 个分块到ChromaDB...", len(chunks))
        embeddings = create_embeddings(self.config)
        vector_store = get_vector_store(self.config, embeddings)
        add_documents_batched(vector_store, chunks, batch_size=64)

        # 第 4.5 步（可选）：父子分块模式下，父块写入独立 collection
        if parent_chunks:
            parent_collection = self.config.collection_name + "_parents"
            self.logger.info("正在写入 %d 个父块到 %s...", len(parent_chunks), parent_collection)
            parent_store = get_vector_store(self.config, embeddings, collection_name=parent_collection)
            add_documents_batched(parent_store, parent_chunks, batch_size=64)

        # 第五步：VL Embedding（可选）
        if self.config.enable_vl:
            self._index_vl_chunks(chunks)

        # 第六步：构建并保存 BM25 索引
        self.logger.info("正在构建BM25索引...")
        bm25_store = BM25Store(self.config.bm25_index_path)
        bm25_store.build(chunks)
        bm25_store.save()

        self.logger.info("索引构建完成。")
        return IndexStats(
            scanned_files=parse_stats.scanned_files,
            skipped_files=parse_stats.skipped_files,
            parsed_units=len(parsed_docs),
            chunks=len(chunks),
        )

    def _index_vl_chunks(self, chunks: list) -> None:
        """对包含图片的 chunk 使用 VL Embedding 写入独立的 ChromaDB collection。

        Args:
            chunks: 全部分块列表。
        """
        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        from rag_vllm import create_vl_embeddings

        # 筛选出包含 vl_image_path 的 chunk
        vl_chunks = [
            chunk for chunk in chunks
            if chunk.metadata.get("vl_image_path")
        ]

        if not vl_chunks:
            self.logger.info("没有包含图片的 chunk，跳过 VL 索引。")
            return

        self.logger.info("正在使用 VL Embedding 索引 %s 个图片 chunk...", len(vl_chunks))

        try:
            vl_embeddings = create_vl_embeddings(
                model=self.config.vl_embed_model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.vl_embed_base_url,
                timeout=self.config.model_request_timeout,
            )

            # 为 VL Embedding 构建输入：文本+图片路径
            vl_inputs = []
            for chunk in vl_chunks:
                vl_inputs.append({
                    "text": chunk.page_content,
                    "image_path": chunk.metadata["vl_image_path"],
                })

            # 生成 VL 向量
            vl_vectors = vl_embeddings.embed_documents(vl_inputs)

            # 写入独立的 VL collection
            vl_store = Chroma(
                collection_name=self.config.vl_collection_name,
                persist_directory=str(self.config.chroma_persist_dir),
                embedding_function=None,  # 使用预计算的向量
            )

            # 逐条写入（带预计算向量）
            ids = [
                str(chunk.metadata.get("chunk_id", f"vl-chunk-{idx}"))
                for idx, chunk in enumerate(vl_chunks)
            ]
            metadatas = [chunk.metadata for chunk in vl_chunks]
            documents = [chunk.page_content for chunk in vl_chunks]

            vl_store.add_texts(
                texts=documents,
                metadatas=metadatas,
                ids=ids,
                embeddings=vl_vectors,
            )

            self.logger.info("VL 索引完成，共写入 %s 个图片向量。", len(vl_chunks))

        except Exception as exc:
            self.logger.warning("VL 索引失败（不影响文本索引）: %s", exc)

    def _dedup_chunks(self, chunks: list[Document]) -> list[Document]:
        """基于 n-gram Jaccard 的同库内容级近似 chunk 去重。

        将文本按 n-gram 打散后取集合，
        通过 Jaccard 相似度判断两个 chunk 是否近似重复。
        """
        threshold = self.config.chunk_dedup_threshold

        def _shingle_set(text: str, n: int = 3) -> set[str]:
            text = text.strip().lower()
            return {text[i:i + n] for i in range(max(1, len(text) - n + 1))}

        def _jaccard(a: set, b: set) -> float:
            if not a or not b:
                return 0.0
            return len(a & b) / len(a | b)

        shingle_cache: list[set[str]] = []
        deduped: list[Document] = []

        for chunk in chunks:
            shingles = _shingle_set(chunk.page_content)
            is_dup = False
            for existing in shingle_cache:
                if _jaccard(shingles, existing) >= threshold:
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(chunk)
                shingle_cache.append(shingles)

        return deduped
