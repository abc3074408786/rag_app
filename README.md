# RAG 知识问答平台

基于检索增强生成（RAG）的企业级知识问答系统，部署于 DGX Spark（NVIDIA GB10 GPU）。

## 核心功能

- **多格式文档索引**：PDF、Word、PPT、Excel、图片（OCR）、Markdown、JSON/JSONL
- **智能问答**：混合检索（向量 + BM25）→ Reranker 精排 → LLM 生成回答 + 引用溯源
- **OpenAI 兼容接口**：支持 SSE 流式输出，可对接 Open WebUI 等第三方工具
- **前端管理界面**：仪表盘、索引管理、问答测试、监控、配置查看
- **分布式任务调度**：API 与 Worker 分离，Redis 队列 + PostgreSQL 持久化

## 技术栈

| 组件 | 技术 |
|------|------|
| 后端框架 | FastAPI + Uvicorn |
| LLM 推理 | vLLM（Qwen3.6 NVFP4） |
| Embedding | vLLM（Qwen3-Embedding-4B） |
| Reranker | vLLM（Qwen3-Reranker-4B） |
| 向量存储 | ChromaDB |
| 关键词索引 | BM25（rank-bm25） |
| 任务队列 | Redis |
| 任务存储 | PostgreSQL / SQLite / Memory |
| 前端 | 原生 HTML/CSS/JS |
| 容器化 | Docker Compose（8 容器） |

## 快速开始

### 本地开发

```bash
# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 安装依赖
pip install -r requirements-dev.txt

# 配置环境变量
copy .env.example .env
# 编辑 .env 填入模型服务地址等配置

# 启动 API 服务
python api_server.py
```

### Docker 部署（DGX Spark）

```bash
# 配置环境变量
cp .env.example .env.dgx-spark

# 启动全部服务（8 容器）
docker compose -f docker-compose.dgx-spark.yml up -d
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/v1/index/jobs` | 创建索引任务 |
| GET | `/v1/index/jobs` | 索引任务列表 |
| GET | `/v1/index/jobs/{job_id}` | 任务详情 |
| GET | `/v1/index/metadata` | 索引元数据 |
| GET | `/v1/index/sources` | 已索引文档列表 |
| POST | `/v1/qa` | 知识问答 |
| GET | `/v1/qa/history` | 问答历史 |
| GET | `/v1/system/config` | 系统配置 |
| GET | `/v1/monitoring/dependencies` | 依赖服务状态 |
| GET | `/v1/monitoring/audit-logs` | 审计日志 |
| GET | `/v1/settings/models` | 模型配置 |
| GET | `/v1/settings/retrieval` | 检索配置 |
| GET | `/v1/settings/chunking` | 分块配置 |
| POST | `/v1/openai/v1/chat/completions` | OpenAI 兼容聊天 |

## 目录结构

```
rag_app/
├── api_server.py           # API 服务入口
├── index_worker.py         # 独立索引 Worker 入口
├── clawx_proxy.py          # LLM 代理网关
├── rag/                    # 核心 RAG 包
│   ├── api/                #   FastAPI 接口层
│   ├── ingestion/          #   文档解析与分块
│   ├── indexing/            #   索引构建（ChromaDB + BM25）
│   ├── retrieval/          #   混合检索与重排序
│   ├── generation/         #   答案生成与引用追踪
│   ├── jobs/               #   任务调度（存储/队列/执行器）
│   ├── utils/              #   通用工具
│   ├── service.py          #   核心编排器 RagService
│   ├── config.py           #   全局配置
│   └── cli.py              #   命令行接口
├── rag_vllm/               # vLLM 客户端封装
├── frontend/               # 前端管理界面
├── tests/                  # 单元测试
├── scripts/                # 工具脚本
├── docker/                 # Docker 辅助脚本
├── docs/                   # 项目文档
└── docker-compose.dgx-spark.yml
```

详细架构图见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 常用操作

服务启动后，通过 API 执行所有操作（默认端口 `8010`，API Key 见 `.env` 中的 `RAG_API_KEY`）：

```bash
# 全量索引
curl -X POST http://localhost:8010/v1/index/jobs \
  -H "X-API-Key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"source_dir": "/data", "mode": "full", "recreate": true}'

# 增量索引
curl -X POST http://localhost:8010/v1/index/jobs \
  -H "X-API-Key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"source_dir": "/data", "mode": "incremental", "recreate": false}'

# 查看索引任务状态
curl http://localhost:8010/v1/index/jobs \
  -H "X-API-Key: dev-local-key"

# 问答
curl -X POST http://localhost:8010/v1/qa \
  -H "X-API-Key: dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"query": "你的问题"}'

# OpenAI 兼容接口（默认 LLM 直通模式）
curl -X POST http://localhost:8010/v1/chat/completions \
  -H "Authorization: Bearer dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "你的问题"}]}'

# OpenAI 兼容接口（RAG 检索增强模式，model 设为 "rag"）
curl -X POST http://localhost:8010/v1/chat/completions \
  -H "Authorization: Bearer dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "rag", "messages": [{"role": "user", "content": "你的问题"}]}'
```

## 许可证

内部项目，仅限授权使用。
