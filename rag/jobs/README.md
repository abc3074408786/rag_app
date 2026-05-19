# jobs/ — 任务调度系统

管理索引任务的提交、排队、执行和状态跟踪，支持分布式部署。

## 文件说明

| 文件 | 职责 |
|------|------|
| `models.py` | `IndexJobRecord` 数据模型（任务 ID、状态、时间戳、结果等） |
| `store.py` | 任务持久化存储，抽象基类 + 三种实现 |
| `queue.py` | 任务排队机制（polling 轮询 / Redis 队列） |
| `runtime.py` | `JobRuntime` — 任务运行时，整合 store + queue + worker |
| `executor.py` | `IndexWorker` — 任务执行器，从队列取任务并调用 RagService 建索引 |

## 存储后端

| 后端 | 配置值 | 适用场景 |
|------|--------|----------|
| `InMemoryJobStore` | `memory` | 本地开发、单进程（重启后丢失） |
| `SqliteJobStore` | `sqlite` | 单机部署（持久化到本地文件） |
| `PostgresJobStore` | `postgres` | 生产部署（多 Worker 共享） |

通过环境变量 `RAG_JOB_BACKEND` 选择。

## 队列后端

| 后端 | 配置值 | 说明 |
|------|--------|------|
| Polling | `polling` | Worker 定时轮询 store 获取任务 |
| Redis | `redis` | 实时推送，需配置 `RAG_JOB_QUEUE_REDIS_URL` |

## 任务状态流转

```
queued → running → succeeded
                 → failed
```

## 部署模式

- **嵌入式 Worker**：rag-api 进程内启动 worker 线程（`RAG_JOB_EMBEDDED_WORKER=true`）
- **独立 Worker**：通过 `index_worker.py` 独立运行，适合生产环境
