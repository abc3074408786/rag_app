# 多知识库方案设计

> 参考 Dify 多知识库架构，结合本项目现有单知识库实现，设计多知识库支持方案。

## 1. 现状分析

### 当前架构（单知识库）

```
RagConfig.collection_name  →  唯一 ChromaDB 集合 (如 "local_rag")
RagConfig.bm25_index_path  →  唯一 BM25 索引文件 (如 storage/bm25/index.pkl)
RagConfig.chroma_persist_dir → 全局共用的 ChromaDB 持久化目录
```

- `RagService` 全局只有一个实例，绑定一个 `collection_name`
- 所有文档索引到同一个 Chroma 集合和 BM25 文件
- 检索时搜索全部文档，无法按业务域隔离

### 痛点

| 问题 | 说明 |
|------|------|
| 数据混杂 | 不同领域的文档（如技术文档、产品手册、内部通信）混在一个集合，互相干扰检索质量 |
| 无法选择性检索 | 用户/智能体无法指定"只搜某个知识库" |
| 权限无法隔离 | 所有用户看到所有文档 |
| 索引耦合 | 重建某个领域的索引需要重建全部 |

---

## 2. 目标设计（类 Dify 模式）

### 2.1 核心概念

```
知识库 (KnowledgeBase)
├── id:          唯一标识 (如 "kb_tech_docs")
├── name:        显示名称 (如 "技术文档库")
├── description:  描述
├── source_dir:   数据源目录
├── collection:   ChromaDB 集合名 (自动生成: "kb_{id}")
├── bm25_path:    BM25 索引路径 (自动生成: storage/bm25/{id}.pkl)
├── created_at:   创建时间
├── updated_at:   最近索引时间
├── doc_count:    文档数量
└── chunk_count:  分块数量
```

### 2.2 Dify 对照

| Dify 功能 | 本方案对应 |
|-----------|-----------|
| 创建知识库 | `POST /v1/knowledge-bases` |
| 上传文档到知识库 | `POST /v1/knowledge-bases/{kb_id}/index-jobs` |
| 删除知识库 | `DELETE /v1/knowledge-bases/{kb_id}` |
| 知识库列表 | `GET /v1/knowledge-bases` |
| 问答时选择知识库 | `POST /v1/qa` body 增加 `knowledge_base_ids` |
| 多知识库联合检索 | 检索时并行搜索多个集合，合并 + rerank |
| OpenAI 接口指定知识库 | `model="rag"` 时通过 `extra_body.knowledge_base_ids` 指定 |

---

## 3. 数据模型

### 3.1 知识库元数据存储

新建 SQLite 表（复用现有 job DB 路径），或单独文件 `storage/knowledge_bases.json`：

```sql
-- 方案 A：SQLite（推荐，与 job 存储一致）
CREATE TABLE knowledge_bases (
    id            TEXT PRIMARY KEY,           -- 知识库 ID
    name          TEXT NOT NULL,              -- 显示名称
    description   TEXT DEFAULT '',            -- 描述
    source_dir    TEXT NOT NULL,              -- 数据源目录
    collection    TEXT NOT NULL UNIQUE,       -- ChromaDB 集合名
    bm25_path     TEXT NOT NULL,              -- BM25 索引文件路径
    chunk_count   INTEGER DEFAULT 0,          -- 分块总数
    doc_count     INTEGER DEFAULT 0,          -- 文档数
    status        TEXT DEFAULT 'empty',       -- empty / indexing / ready / error
    created_at    TEXT NOT NULL,
    updated_at    TEXT
);
```

```python
# 方案 B：JSON 文件（轻量，无需额外依赖）
# storage/knowledge_bases.json
[
    {
        "id": "kb_tech",
        "name": "技术文档库",
        "description": "内部技术资料",
        "source_dir": "/data/tech",
        "collection": "kb_tech",
        "bm25_path": "storage/bm25/kb_tech.pkl",
        "chunk_count": 541,
        "doc_count": 23,
        "status": "ready",
        "created_at": "2025-05-01T10:00:00Z",
        "updated_at": "2025-05-04T15:30:00Z"
    }
]
```

### 3.2 存储隔离

```
storage/
├── chroma/                  # ChromaDB 持久化目录（共用）
│   ├── kb_tech/             #   集合: kb_tech（ChromaDB 内部自动管理）
│   ├── kb_product/          #   集合: kb_product
│   └── kb_internal/         #   集合: kb_internal
├── bm25/
│   ├── kb_tech.pkl          # 各知识库独立的 BM25 索引
│   ├── kb_product.pkl
│   └── kb_internal.pkl
└── knowledge_bases.json     # 知识库元数据（方案 B）
```

ChromaDB 本身支持同一 `persist_directory` 下的多个 collection，无需多个目录。

---

## 4. API 设计

### 4.1 知识库管理

```
POST   /v1/knowledge-bases                    创建知识库
GET    /v1/knowledge-bases                    列出所有知识库
GET    /v1/knowledge-bases/{kb_id}            获取知识库详情
PUT    /v1/knowledge-bases/{kb_id}            更新知识库信息
DELETE /v1/knowledge-bases/{kb_id}            删除知识库（含索引数据）
```

#### 创建知识库

```json
// POST /v1/knowledge-bases
{
    "id": "kb_tech",
    "name": "技术文档库",
    "description": "内部技术资料和产品文档",
    "source_dir": "/data/tech"
}
// Response 201
{
    "id": "kb_tech",
    "name": "技术文档库",
    "collection": "kb_tech",
    "status": "empty",
    "created_at": "2025-05-05T01:14:00Z"
}
```

### 4.2 知识库索引

```
POST   /v1/knowledge-bases/{kb_id}/index-jobs         创建索引任务
GET    /v1/knowledge-bases/{kb_id}/index-jobs          查看该知识库的索引任务
GET    /v1/knowledge-bases/{kb_id}/documents           浏览知识库文档
GET    /v1/knowledge-bases/{kb_id}/stats               知识库统计
```

#### 创建索引任务

```json
// POST /v1/knowledge-bases/kb_tech/index-jobs
{
    "mode": "full",
    "recreate": true
}
// Response 202
{
    "job_id": "job_abc123",
    "knowledge_base_id": "kb_tech",
    "status": "queued"
}
```

### 4.3 问答与检索（多知识库）

```json
// POST /v1/qa
{
    "query": "vLLM 如何配置 FP4 量化？",
    "knowledge_base_ids": ["kb_tech", "kb_product"],  // 指定搜索的知识库
    "strategy": "hybrid"
}
```

```json
// POST /v1/qa （不指定 knowledge_base_ids → 搜索所有知识库）
{
    "query": "公司最新通知"
}
```

### 4.4 OpenAI 兼容接口

```json
// POST /v1/chat/completions
{
    "model": "rag",
    "messages": [{"role": "user", "content": "vLLM 如何配置？"}],
    "extra_body": {
        "knowledge_base_ids": ["kb_tech"]
    }
}
```

CLAWX 智能体通过 tool calling 决定何时调用 RAG、搜哪些知识库：

```json
// CLAWX tool 定义示例
{
    "name": "search_knowledge_base",
    "description": "搜索指定知识库获取相关信息",
    "parameters": {
        "query": "要搜索的问题",
        "knowledge_base_ids": ["要搜索的知识库 ID 列表"]
    }
}
```

---

## 5. 代码改动范围

### 5.1 新增模块

| 文件 | 说明 |
|------|------|
| `rag/knowledge_base/models.py` | KnowledgeBase 数据模型 |
| `rag/knowledge_base/manager.py` | 知识库 CRUD 管理器 |
| `rag/knowledge_base/registry.py` | 知识库注册表（内存缓存 + 持久化） |
| `rag/api/kb_routes.py` | 知识库管理 API 路由 |

### 5.2 改动模块

| 文件 | 改动 |
|------|------|
| `rag/service.py` | `RagService` 支持按 `kb_id` 创建检索/索引管道 |
| `rag/config.py` | 新增 `KnowledgeBaseConfig`，从 `RagConfig` 派生单个知识库的配置 |
| `rag/retrieval/pipeline.py` | `RetrievalPipeline.run()` 支持多 collection 并行检索 + 合并 |
| `rag/retrieval/hybrid.py` | `HybridRetriever` 支持动态切换 collection |
| `rag/indexing/pipeline.py` | `IndexingPipeline` 按 `kb_id` 写入对应 collection |
| `rag/indexing/bm25_store.py` | BM25 路径改为按知识库独立 |
| `rag/api/main.py` | 注册知识库路由，qa/search 端点增加 `knowledge_base_ids` 参数 |
| `rag/api/openai_compat.py` | RAG 模式支持 `extra_body.knowledge_base_ids` |
| `rag/api/models.py` | 新增知识库相关请求/响应模型 |
| `rag/schemas.py` | `SearchRequest` 增加 `knowledge_base_ids` 字段 |

### 5.3 兼容性

- **默认知识库**：系统自动创建 `default` 知识库，对应当前的 `collection_name`
- **旧 API 兼容**：不传 `knowledge_base_ids` 时搜索所有知识库（或仅 `default`，可配置）
- **数据迁移**：现有 Chroma 集合 `local_rag` 自动关联为 `default` 知识库

---

## 6. 多知识库检索流程

```
用户请求 (query, kb_ids=["kb_tech", "kb_product"])
    │
    ▼
┌─────────────────────────────────┐
│  多知识库检索调度器              │
│  MultiKBRetrievalPipeline       │
│                                 │
│  for kb_id in kb_ids:           │
│    ├─ 获取 kb 对应的 collection │
│    ├─ 向量检索 (ChromaDB)       │
│    ├─ BM25 检索 (独立索引)      │
│    └─ RRF 融合                  │
│                                 │
│  合并所有知识库的结果            │
│  ├─ 去重（跨知识库）            │
│  ├─ Reranker 重排序             │
│  └─ 截取 top_k                  │
└─────────────────────────────────┘
    │
    ▼
生成答案（附带知识库来源标注）
```

### 结果标注

每个检索结果附带 `knowledge_base_id`，用户可知答案来自哪个知识库：

```json
{
    "answer": "vLLM 配置 FP4 量化需要...",
    "references": "...",
    "retrievals": [
        {
            "source": "/data/tech/vllm.md",
            "knowledge_base_id": "kb_tech",
            "score": 0.92,
            "snippet": "..."
        }
    ]
}
```

---

## 7. 实施计划

### Phase 1：基础多知识库（MVP）

**目标**：支持创建、索引、删除多个知识库，问答时可指定知识库。

| 步骤 | 任务 | 预估工作量 |
|------|------|-----------|
| 1 | 设计 `KnowledgeBase` 数据模型 + JSON 持久化 | 0.5 天 |
| 2 | 实现知识库管理器（CRUD） | 0.5 天 |
| 3 | 改造 `RagService` 支持多知识库索引 | 1 天 |
| 4 | 改造检索管道支持多 collection 并行检索 | 1 天 |
| 5 | 新增知识库管理 API 路由 | 0.5 天 |
| 6 | 改造 qa/search/chat 端点支持 `knowledge_base_ids` | 0.5 天 |
| 7 | 数据迁移：现有集合 → default 知识库 | 0.5 天 |
| 8 | 测试 | 1 天 |

**合计：约 5.5 天**

### Phase 2：高级功能

| 功能 | 说明 |
|------|------|
| 智能路由 | 根据 query 自动判断应搜索哪些知识库（LLM 分类或 embedding 相似度） |
| 权限隔离 | 不同 API Key 只能访问指定知识库 |
| 前端管理 | 前端界面支持知识库创建、文档上传、状态监控 |
| 知识库模板 | 预设分块策略、检索参数（如"技术文档"用大 chunk，"FAQ"用小 chunk） |
| 跨库去重 | 多库共享的文档自动去重，避免重复索引 |

### Phase 3：企业级

| 功能 | 说明 |
|------|------|
| 多租户 | 不同租户完全隔离的知识库空间 |
| 版本管理 | 知识库快照、回滚 |
| 自动同步 | 监听源目录变化自动触发增量索引 |
| 分析报表 | 知识库使用统计、热门查询、检索质量评估 |

---

## 8. 配置变更

### 环境变量

```bash
# 多知识库元数据存储方式（json / sqlite）
KB_METADATA_BACKEND=json

# 多知识库元数据文件路径
KB_METADATA_PATH=./storage/knowledge_bases.json

# 默认知识库 ID（兼容旧接口）
KB_DEFAULT_ID=default

# 不指定 kb_ids 时的检索行为：all（搜所有库）/ default（仅搜默认库）
KB_SEARCH_FALLBACK=all
```

### 数据迁移脚本

```bash
# 将现有单知识库数据迁移为多知识库结构
docker compose exec rag-api python -m rag.cli migrate-to-multi-kb \
    --current-collection local_rag \
    --new-kb-id default \
    --new-kb-name "默认知识库"
```
