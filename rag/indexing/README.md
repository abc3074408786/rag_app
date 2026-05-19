# indexing/ — 索引构建

将解析后的文档 chunk 写入向量存储和关键词索引，支持全量和增量两种模式。

## 文件说明

| 文件 | 职责 |
|------|------|
| `pipeline.py` | 全量索引流程：清空旧索引 → 全部重建 |
| `incremental.py` | 增量索引流程：基于文件哈希变更检测，只处理新增/修改的文档 |
| `vector_store.py` | ChromaDB 向量存储操作（增删查、集合管理） |
| `bm25_store.py` | BM25 关键词索引构建与持久化（pickle 序列化） |
| `metadata_manager.py` | 索引元数据管理（文档数、chunk 数、来源列表等） |

## 存储后端

- **向量索引**：ChromaDB（`.rag_storage/chroma/`）
- **BM25 索引**：rank-bm25 序列化为 pickle（`.rag_storage/bm25/index.pkl`）

## 索引模式

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| `full` | 清空后完全重建 | 首次建索引、数据源大改 |
| `incremental` | 只处理变更文件 | 日常新增/更新文档 |
