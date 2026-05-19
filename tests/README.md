# tests/ — 单元测试

使用 pytest 框架，覆盖 RAG 核心模块。

## 测试文件

| 文件 | 覆盖模块 |
|------|----------|
| `test_config.py` | 配置加载与参数校验 |
| `test_ingestion.py` | 文档解析、分块、质量评分 |
| `test_retrieval.py` | 混合检索、过滤、结果优化 |
| `test_vector_store.py` | 向量存储操作 |
| `test_service.py` | `RagService.ask()` 端到端问答编排 |
| `test_job_store.py` | 任务存储（InMemory / SQLite）及 API 配置校验 |
| `test_length_safe_embeddings.py` | Embedding 长文本安全处理 |
| `test_metadata_extractor.py` | 文档元数据提取 |
| `test_reranker_client.py` | Reranker 客户端 |
| `test_query_rewriter.py` | 查询改写逻辑 |
| `test_openai_compat.py` | OpenAI 兼容接口辅助函数 |

## 运行方式

### Windows

```bash
pip install -r requirements-dev.txt
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -v
```

### Linux / macOS

```bash
pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -v
```

### 运行单个测试

```bash
python -m pytest tests/test_job_store.py -v
python -m pytest tests/test_query_rewriter.py::TestQueryRewriter::test_simple_query_without_history -v
```
