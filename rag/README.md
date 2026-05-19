# rag/ — 核心 RAG 包

项目的核心 Python 包，实现了完整的 RAG（检索增强生成）管线。

## 模块划分

| 子目录 | 职责 | 关键文件 |
|--------|------|----------|
| `ingestion/` | 多格式文档解析、OCR、分块 | `parser.py`, `chunker.py` |
| `indexing/` | 向量索引与 BM25 索引构建 | `pipeline.py`, `vector_store.py`, `bm25_store.py` |
| `retrieval/` | 混合检索、RRF 融合、Reranker 精排 | `hybrid.py`, `reranker.py`, `pipeline.py` |
| `generation/` | LLM 答案生成、Prompt 管理、引用追踪、质量评估 | `pipeline.py`, `prompts.py`, `citation.py`, `evaluator.py` |
| `api/` | FastAPI 接口、认证、审计、OpenAI 兼容 | `main.py`, `models.py`, `auth.py`, `openai_compat.py` |
| `jobs/` | 分布式任务调度（存储/队列/执行器） | `store.py`, `queue.py`, `runtime.py`, `executor.py` |
| `utils/` | 日志、文本处理工具 | `logger.py`, `text.py` |

## 核心入口

| 文件 | 说明 |
|------|------|
| `service.py` | **RagService** — 统一编排器，提供 `build_index()`, `search()`, `ask()` |
| `config.py` | **RagConfig** — 全局配置，从环境变量加载所有参数 |
| `schemas.py` | 共享数据结构：`QAResult`, `SearchResult`, `RetrievalItem` 等 |
| `cli.py` | 命令行接口：`index`, `index-incremental`, `ask`, `search` |

## 数据流

```
文档目录
  → ingestion（解析 + 分块）
  → indexing（向量化 + 入库）
  → retrieval（混合检索 + 精排）
  → generation（LLM 生成 + 引用）
  → QAResult
```

## 命令行

```bash
python -m rag.cli index --source ./data              # 全量索引
python -m rag.cli index-incremental --source ./data   # 增量索引
python -m rag.cli ask --query "你的问题"               # 问答
python -m rag.cli search --query "关键词"              # 检索
```

## API 服务

```bash
python api_server.py    # 启动 FastAPI，默认 0.0.0.0:8000
```

完整 API 列表见 [api/README.md](api/README.md)。

## 目录结构

```
rag/
├── __init__.py        # 惰性加载入口
├── config.py          # 全局配置 RagConfig
├── schemas.py         # 共享数据结构
├── service.py         # 核心编排器 RagService
├── cli.py             # 命令行接口
├── ingestion/         # 文档解析与分块
├── indexing/          # 索引构建
├── retrieval/         # 混合检索与重排序
├── generation/        # 答案生成与引用
├── api/               # FastAPI 接口层
├── jobs/              # 任务调度系统
└── utils/             # 通用工具
```
