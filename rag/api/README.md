# api/ — FastAPI 接口层

提供 RAG 平台的全部 HTTP API，包括索引管理、问答、监控、配置查询及 OpenAI 兼容接口。

## 文件说明

| 文件 | 职责 |
|------|------|
| `main.py` | FastAPI 应用创建、路由注册、前端静态文件挂载 |
| `models.py` | Pydantic 请求/响应模型（`AskRequest`, `IndexJobView` 等） |
| `auth.py` | API Key 认证（`X-API-Key` 请求头） |
| `audit.py` | 审计日志记录（JSONL 格式，按日期分文件） |
| `jobs.py` | 索引任务管理器，委托给 `jobs/runtime.py` |
| `settings.py` | API 层配置加载（端口、API Key、任务后端等） |
| `openai_compat.py` | OpenAI 兼容接口（`/v1/openai/v1/chat/completions`，SSE 流式） |

## API 接口列表

### 健康检查
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 服务健康状态 |

### 索引管理
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/v1/index/jobs` | 创建索引任务（异步，返回 202） |
| GET | `/v1/index/jobs` | 索引任务列表（支持分页、状态过滤） |
| GET | `/v1/index/jobs/{job_id}` | 任务详情 |
| GET | `/v1/index/metadata` | 索引元数据（文档数、chunk 数等） |
| GET | `/v1/index/sources` | 已索引文档源列表 |

### 知识问答
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/v1/qa` | 提交问题，返回答案 + 引用 + 检索上下文 |
| GET | `/v1/qa/history` | 问答历史（从审计日志提取） |

### 系统与监控
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/v1/system/config` | 系统配置概览 |
| GET | `/v1/monitoring/dependencies` | LLM/Embedding/Reranker 健康探测 |
| GET | `/v1/monitoring/audit-logs` | 审计日志查询 |

### 配置查询
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/v1/settings/models` | 模型配置 |
| GET | `/v1/settings/retrieval` | 检索参数配置 |
| GET | `/v1/settings/chunking` | 分块参数配置 |

### OpenAI 兼容
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/v1/openai/v1/models` | 模型列表 |
| POST | `/v1/openai/v1/chat/completions` | 聊天补全（支持 SSE 流式） |

## 认证

所有 `/v1/*` 接口需要在请求头中携带 `X-API-Key`，OpenAI 兼容接口支持 `Authorization: Bearer <key>`。

默认开发 Key 通过环境变量 `RAG_API_KEYS` 配置。
