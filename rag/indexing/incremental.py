"""
增量索引模块

基于文件哈希（SHA-256）检测变更，仅对新增或修改的文件执行解析与索引，
已删除的文件会从向量库和 BM25 索引中移除，从而避免全量重建的开销。

当启用 VL 模型时（enable_vl=True），变更文件中包含图片的 chunk 会额外
使用 VL Embedding 写入独立的 ChromaDB collection。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from rag.config import RagConfig
from rag.ingestion import AdaptiveChunker, MultiFormatParser
from rag.indexing.bm25_store import BM25Store
from rag.indexing.vector_store import add_documents_batched, create_embeddings, get_vector_store
from rag.utils.logger import get_logger
from rag.utils.text import prepend_filename_to_chunks


@dataclass
class IncrementalIndexStats:
    """增量索引统计信息。"""
    scanned_files: int       # 扫描的总文件数
    changed_files: int       # 新增或修改的文件数
    deleted_files: int       # 已删除的文件数
    parsed_units: int        # 成功解析的文档单元数
    chunks_added: int        # 本次新增的文本块数
    chunks_total: int        # BM25 索引中的文本块总数


class IncrementalManifestStore:
    """清单存储：记录每个源文件的 SHA-256 哈希值，用于变更检测。

    清单以 JSON 格式持久化到磁盘，键为文件绝对路径，值为对应的哈希摘要。
    """

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path

    def load(self) -> dict[str, str]:
        """从磁盘加载清单文件，返回 {文件路径: 哈希} 字典。

        若文件不存在或格式异常，返回空字典。
        """
        if not self.manifest_path.exists():
            return {}

        try:
            raw = self.manifest_path.read_text(encoding="utf-8") 
            data = json.loads(raw)
        except Exception:
            return {}

        if not isinstance(data, dict):
            return {}

        manifest: dict[str, str] = {}
        for source, digest in data.items():
            if isinstance(source, str) and isinstance(digest, str):
                manifest[source] = digest
        return manifest

    def save(self, manifest: dict[str, str]) -> None:
        """将清单字典序列化为 JSON 并写入磁盘。"""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
        self.manifest_path.write_text(payload, encoding="utf-8")


class IncrementalIndexer:
    """增量索引器：基于文件哈希清单，仅对变更文件执行解析、分块与索引更新。"""

    def __init__(self, config: RagConfig) -> None:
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

    def run(self, source_dir: str) -> IncrementalIndexStats:
        """执行一次增量索引。

        流程：
        1. 扫描源目录，筛选受支持的文件；
        2. 计算每个文件的 SHA-256 哈希，与上次清单对比，找出新增/修改/删除的文件；
        3. 仅对变更文件进行解析和分块；
        4. 从向量库中删除受影响文件的旧数据，写入新分块；
        5. 更新 BM25 索引；
        6. 保存最新清单。

        Returns:
            IncrementalIndexStats: 本次增量索引的统计信息。
        """
        root = Path(source_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"目录不存在: {root}")

        input_files = self.parser.discover_input_files(root)

        # 加载上次清单，计算当前所有支持文件的哈希
        manifest_store = IncrementalManifestStore(self._manifest_path())
        previous_manifest = manifest_store.load()
        current_manifest = {
            str(path.resolve()): self._sha256(path)
            for path in input_files
        }

        # 对比新旧清单，找出新增/修改的文件
        changed_files = [
            path
            for path in input_files
            if previous_manifest.get(str(path.resolve())) != current_manifest[str(path.resolve())]
        ]
        # 找出已删除的文件（在上次清单中但不在当前清单中）
        deleted_sources = [
            source
            for source in previous_manifest
            if source not in current_manifest
        ]

        # 仅解析变更的文件
        parsed_docs = []
        for file_path in changed_files:
            try:
                parsed_docs.extend(self.parser.parse_file(file_path, root))
            except Exception as exc:
                self.logger.warning("解析变更文件失败 %s: %s", file_path, exc)

        # LLM 结构化抽取（可选）
        if self.config.enable_llm_extraction and parsed_docs:
            from rag.ingestion.metadata_extractor import LLMMetadataExtractor
            extractor = LLMMetadataExtractor(
                self.config,
                max_extract_chars=self.config.llm_extraction_max_chars,
                max_output_tokens=self.config.llm_extraction_max_output_tokens,
                concurrency=self.config.llm_extraction_concurrency,
            )
            parsed_docs = extractor.enrich_documents(parsed_docs)

        # 对解析结果进行分块
        chunks = self.chunker.split_documents(parsed_docs)

        # 注入文件名前缀（解决"文件名 vs 内容"检索盲点）
        injected = prepend_filename_to_chunks(chunks)
        self.logger.info("注入文件名前缀: %d / %d 个 chunk", injected, len(chunks))

        affected_sources: set[str] = set()
        affected_dataset_files: set[str] = set()
        for deleted_source in deleted_sources:
            if Path(deleted_source).suffix.lower() in {".json", ".jsonl"}:
                affected_dataset_files.add(deleted_source)
            else:
                affected_sources.add(deleted_source)
        for file_path in changed_files:
            resolved_path = str(file_path.resolve())
            if file_path.suffix.lower() in {".json", ".jsonl"}:
                affected_dataset_files.add(resolved_path)
            else:
                affected_sources.add(resolved_path)

        # 更新向量库：删除受影响文件的旧向量，写入新分块
        if affected_sources or affected_dataset_files:
            self._upsert_vector_store(affected_sources, affected_dataset_files, chunks)
        # 更新 BM25 索引：移除受影响文件的旧文档，合并新分块后重建
        chunks_total = self._upsert_bm25_store(affected_sources, affected_dataset_files, chunks)

        # 保存最新清单，供下次增量索引使用
        manifest_store.save(current_manifest)

        self.logger.info(
            "增量索引完成。变更=%s 删除=%s 新增分块=%s 总计=%s",
            len(changed_files),
            len(deleted_sources),
            len(chunks),
            chunks_total,
        )

        return IncrementalIndexStats(
            scanned_files=len(input_files),
            changed_files=len(changed_files),
            deleted_files=len(deleted_sources),
            parsed_units=len(parsed_docs),
            chunks_added=len(chunks),
            chunks_total=chunks_total,
        )

    def _manifest_path(self) -> Path:
        """返回清单文件的存储路径（与 BM25 索引同目录下的 manifest.json）。"""
        return self.config.bm25_index_path.parent / "manifest.json"

    def _upsert_vector_store(
        self,
        affected_sources: set[str],
        affected_dataset_files: set[str],
        chunks,
    ) -> None:
        """更新向量库：先删除受影响源文件的旧向量，再批量写入新分块。

        Args:
            affected_sources: 需要删除旧数据的源文件路径集合。
            affected_dataset_files: 需要删除旧数据的数据集文件路径集合。
            chunks: 待写入的新文本块列表。
        """
        embeddings = create_embeddings(self.config)
        vector_store = get_vector_store(self.config, embeddings)

        # 按源文件路径逐个删除旧向量
        for source in affected_sources:
            try:
                vector_store.delete(where={"source": source})
            except Exception as exc:
                self.logger.warning("按源文件删除向量失败: %s (%s)", source, exc)
        for dataset_file in affected_dataset_files:
            try:
                vector_store.delete(where={"dataset_file": dataset_file})
            except Exception as exc:
                self.logger.warning("按数据集文件删除向量失败: %s (%s)", dataset_file, exc)

        # 将新分块批量写入向量库
        if chunks:
            add_documents_batched(vector_store, chunks, batch_size=64)

        # VL Embedding（可选）：对包含图片的新 chunk 额外索引
        if self.config.enable_vl and chunks:
            self._index_vl_chunks_incremental(affected_sources, affected_dataset_files, chunks)

    def _upsert_bm25_store(
        self,
        affected_sources: set[str],
        affected_dataset_files: set[str],
        chunks,
    ) -> int:
        """更新 BM25 索引：移除受影响源文件的旧文档，合并新分块后重建索引。

        Args:
            affected_sources: 需要移除旧数据的源文件路径集合。
            affected_dataset_files: 需要移除旧数据的数据集文件路径集合。
            chunks: 待合并的新文本块列表。

        Returns:
            合并后的文档总数。
        """
        bm25_store = BM25Store(self.config.bm25_index_path)
        existing_docs = []

        # 尝试加载已有的 BM25 索引文档
        try:
            bm25_store.load()
            existing_docs = bm25_store.documents
        except FileNotFoundError:
            existing_docs = []

        # 过滤掉受影响源文件的旧文档
        if affected_sources or affected_dataset_files:
            filtered_docs = [
                doc
                for doc in existing_docs
                if str(doc.metadata.get("source", "")) not in affected_sources
                and str(doc.metadata.get("dataset_file", "")) not in affected_dataset_files
            ]
        else:
            filtered_docs = existing_docs

        # 将保留的旧文档与新分块合并
        merged_docs = filtered_docs + list(chunks)

        if merged_docs:
            bm25_store.build(merged_docs)
            bm25_store.save()
        else:
            # 若无文档则删除 BM25 索引文件
            if self.config.bm25_index_path.exists():
                self.config.bm25_index_path.unlink()

        return len(merged_docs)

    def _index_vl_chunks_incremental(
        self,
        affected_sources: set[str],
        affected_dataset_files: set[str],
        chunks: list,
    ) -> None:
        """增量更新 VL 向量索引：删除受影响文件的旧 VL 向量，写入新 chunk。

        Args:
            affected_sources: 需要删除旧数据的源文件路径集合。
            affected_dataset_files: 需要删除旧数据的数据集文件路径集合。
            chunks: 待写入的新文本块列表。
        """
        import chromadb
        from langchain_chroma import Chroma
        from rag_vllm import create_vl_embeddings

        try:
            # 删除受影响文件的旧 VL 向量
            client = chromadb.PersistentClient(
                path=str(self.config.chroma_persist_dir),
            )
            try:
                vl_collection = client.get_collection(self.config.vl_collection_name)
                for source in affected_sources:
                    try:
                        vl_collection.delete(where={"source": source})
                    except Exception:
                        pass
                for dataset_file in affected_dataset_files:
                    try:
                        vl_collection.delete(where={"dataset_file": dataset_file})
                    except Exception:
                        pass
            except Exception:
                pass  # collection 不存在时忽略

            # 筛选出包含图片的 chunk
            vl_chunks = [
                chunk for chunk in chunks
                if chunk.metadata.get("vl_image_path")
            ]
            if not vl_chunks:
                return

            self.logger.info("增量 VL 索引：处理 %s 个图片 chunk...", len(vl_chunks))

            vl_embeddings = create_vl_embeddings(
                model=self.config.vl_embed_model,
                api_key=self.config.vllm_api_key,
                base_url=self.config.vl_embed_base_url,
                timeout=self.config.model_request_timeout,
            )

            vl_inputs = [
                {"text": chunk.page_content, "image_path": chunk.metadata["vl_image_path"]}
                for chunk in vl_chunks
            ]
            vl_vectors = vl_embeddings.embed_documents(vl_inputs)

            vl_store = Chroma(
                collection_name=self.config.vl_collection_name,
                persist_directory=str(self.config.chroma_persist_dir),
                embedding_function=None,
            )

            ids = [
                str(chunk.metadata.get("chunk_id", f"vl-chunk-{idx}"))
                for idx, chunk in enumerate(vl_chunks)
            ]
            vl_store.add_texts(
                texts=[chunk.page_content for chunk in vl_chunks],
                metadatas=[chunk.metadata for chunk in vl_chunks],
                ids=ids,
                embeddings=vl_vectors,
            )

            self.logger.info("增量 VL 索引完成，写入 %s 个图片向量。", len(vl_chunks))

        except Exception as exc:
            self.logger.warning("增量 VL 索引失败（不影响文本索引）: %s", exc)

    @staticmethod
    def _sha256(path: Path) -> str:
        """计算文件的 SHA-256 哈希值（按 1MB 分块读取，适用于大文件）。"""
        digest = hashlib.sha256()
        with path.open("rb") as fp:
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
