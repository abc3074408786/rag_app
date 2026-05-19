# RAG 系统优化方案

> 目标：推理速度 ≥70 token/s · 回答准确率 ≥90% · 响应延迟 ≤3 秒/次 · 7×24 稳定运行

---

## 目录

1. [现状分析](#1-现状分析)
2. [推理速度优化（≥70 token/s）](#2-推理速度优化70-tokens)
3. [回答准确率优化（≥90%）](#3-回答准确率优化90)
4. [响应延迟优化（≤3 秒）](#4-响应延迟优化3-秒)
5. [稳定性优化（7×24）](#5-稳定性优化724)
6. [优化优先级路线图](#6-优化优先级路线图)

---

## 1. 现状分析

### 当前架构

```
用户请求
  └─ RetrievalPipeline
       ├─ HybridRetriever（向量 + BM25 → RRF 融合）
       ├─ VLRetriever（可选，图片/表格）
       ├─ MetadataFilter（后过滤）
       └─ VLLMReranker（重排序）
  └─ GenerationPipeline
       └─ VLLMChatClient（LLM 生成）
```

### 性能瓶颈识别

| 环节 | 瓶颈点 | 影响指标 |
|------|--------|----------|
| Embedding 生成 | 每次查询同步调用远程 embedding 服务 | 延迟 |
| Reranker | 对所有候选文档串行打分 | 延迟 |
| LLM 生成 | token/s 受模型部署配置影响 | 速度、延迟 |
| 检索召回 | chunk 质量差导致噪声上下文 | 准确率 |
| 上下文构建 | 无压缩，直接拼接全部 chunk | 准确率、延迟 |
| BM25 索引 | 每次请求从磁盘加载 | 延迟 |

---

## 2. 推理速度优化（≥70 token/s）

推理速度主要由 **LLM 服务端部署配置** 决定，与 RAG 应用层关系较小，但应用层可以减少不必要的 token 消耗。

### 2.1 LLM 服务端配置（最高优先级）

**vLLM 部署参数调优：**

```bash
# 启用连续批处理（默认已开启，确认未被关闭）
--enable-chunked-prefill

# 调整 GPU 显存利用率（建议 0.90~0.95）
--gpu-memory-utilization 0.92

# 启用 FlashAttention（需要 GPU 支持）
--enable-prefix-caching

# 对于 Qwen3 系列，关闭 thinking 模式可显著提升速度
# 在 system prompt 中添加 /no_think 或设置 enable_thinking=False
```

**当前代码中的 temperature 设置：**

```python
# rag/generation/pipeline.py - 当前配置
self.llm = VLLMChatClient(
    temperature=0.1,  # ✅ 低温度有助于稳定输出
    ...
)
```

### 2.2 减少输出 token 数

控制上下文长度，避免 LLM 处理过多无关内容：

```python
# rag/generation/prompts.py - 在 system prompt 中明确要求简洁回答
SYSTEM_PROMPT = """你是一个专业的知识库问答助手。
请基于提供的参考资料回答问题。
要求：
- 回答简洁准确，避免冗余
- 直接给出答案，不要重复问题
- 如果参考资料不足以回答，明确说明
"""
```

### 2.3 流式输出（改善用户体验）

当前 `GenerationPipeline.run()` 是阻塞式调用，可以改为流式：

```python
# rag/generation/pipeline.py - 新增流式方法
async def run_stream(self, query: str, retrievals: list[RetrievalItem]):
    """流式生成，首 token 延迟更低。"""
    context = self._build_context(retrievals)
    system_prompt = self.prompts.get_system_prompt()
    user_prompt = self.prompts.get_qa_prompt(query=query, context=context)
    
    async for chunk in self.llm.stream([
        ("system", system_prompt),
        ("human", user_prompt),
    ]):
        yield chunk
```

```python
# rag/api/main.py - 新增流式问答端点
from fastapi.responses import StreamingResponse

@app.post("/v1/qa/stream")
async def ask_question_stream(payload: AskRequest, ...):
    """流式问答接口，首字节延迟更低。"""
    # 检索阶段同步执行
    result = rag_service.search(...)
    
    # 生成阶段流式返回
    async def generate():
        async for token in gen_pipeline.run_stream(payload.query, result.retrievals):
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")
```

---

## 3. 回答准确率优化（≥90%）

准确率是最核心的优化目标，主要从**检索质量**和**上下文质量**两个维度入手。

### 3.1 分块策略优化（索引质量）

当前配置：`chunk_size=1200, chunk_overlap=200`

**问题：** 固定大小分块会切断语义完整的段落。

**优化方案：**

```python
# 方案 A：启用语义分块（项目已有 semantic_chunker.py）
# rag/ingestion/semantic_chunker.py 已存在，确保在索引时启用

# rag/indexing/pipeline.py - 切换到语义分块
from rag.ingestion.semantic_chunker import SemanticChunker

# 对于结构化文档（技术文档、论文）使用语义分块
self.chunker = SemanticChunker(
    chunk_size=config.chunk_size,
    chunk_overlap=config.chunk_overlap,
    breakpoint_threshold_type="percentile",  # 按语义断点分块
)
```

```python
# 方案 B：父子分块（Small-to-Big Retrieval）
# 检索时用小 chunk（精准匹配），生成时用大 chunk（完整上下文）
CHILD_CHUNK_SIZE = 400    # 用于检索
PARENT_CHUNK_SIZE = 1200  # 用于生成上下文

# 在 metadata 中记录 parent_id，检索到子块后扩展到父块
```

**推荐配置：**

```bash
# .env
CHUNK_SIZE=800          # 从 1200 降低，提升检索精度
CHUNK_OVERLAP=150       # 保持适当重叠
```

### 3.2 查询改写（Query Rewriting）

当前 `RetrievalPipeline.run()` 支持 `rewritten_queries` 参数，但 `service.py` 中未启用。

**启用查询改写：**

```python
# rag/retrieval/query_rewriter.py - 项目已有此文件，确认已集成
# rag/service.py - 在 ask() 中启用查询改写

def ask(self, query: str, ...) -> QAResult:
    # 新增：查询改写
    from rag.retrieval.query_rewriter import QueryRewriter
    rewriter = QueryRewriter(self.config)
    rewritten = rewriter.rewrite(query)  # 生成 2-3 个改写版本
    
    search_result = self.search(
        SearchRequest(
            query=query,
            rewritten_queries=rewritten,  # 多路召回
            strategy=strategy,
            ...
        )
    )
```

### 3.3 上下文压缩（Context Compression）

当前直接将所有 chunk 拼接送入 LLM，噪声较多。

```python
# rag/agent/context/compressor.py - 项目已有此文件
# 在生成前对上下文进行压缩，只保留与问题最相关的句子

# rag/generation/pipeline.py
from agent.context.compressor import ContextCompressor

def run(self, query: str, retrievals: list[RetrievalItem]) -> str:
    if not retrievals:
        return "未检索到相关上下文。"
    
    # 新增：上下文压缩
    compressor = ContextCompressor(self.config)
    compressed_retrievals = compressor.compress(query, retrievals)
    
    context = self._build_context(compressed_retrievals)
    ...
```

### 3.4 Reranker 优化

当前 Reranker 对所有候选文档打分，候选数量影响质量和速度。

```python
# rag/retrieval/reranker.py - 优化候选数量
# 当前：hybrid_top_k=30 个候选送入 reranker
# 建议：先用分数阈值过滤，再送入 reranker

# rag/retrieval/pipeline.py
def run(self, query, ...):
    ...
    # 过滤低分候选，减少 reranker 负担
    SCORE_THRESHOLD = 0.3
    filtered = [item for item in deduped if item.score >= SCORE_THRESHOLD]
    candidates = filtered if filtered else deduped  # 无结果时不过滤
    
    reranked = self.reranker.rerank(
        query=query,
        candidates=candidates[:20],  # 最多送 20 个候选
        top_k=top_k,
    )
```

### 3.5 启用 LLM 元数据抽取

索引时启用 LLM 抽取结构化元数据，可以显著提升检索精度：

```bash
# .env
ENABLE_LLM_EXTRACTION=true
LLM_EXTRACTION_MAX_CHARS=3000
LLM_EXTRACTION_CONCURRENCY=4  # 并发抽取，加快索引速度
```

抽取的元数据（标题、主题、关键词）会写入 chunk metadata，
BM25 和向量检索都能利用这些结构化信息。

### 3.6 混合检索权重调优

当前 `vector_weight=1.0, bm25_weight=1.0`，对于中文知识库建议：

```bash
# 中文技术文档：BM25 权重略高（关键词匹配更准）
VECTOR_WEIGHT=0.8
BM25_WEIGHT=1.2

# 语义理解要求高的场景：向量权重略高
VECTOR_WEIGHT=1.2
BM25_WEIGHT=0.8
```

---

## 4. 响应延迟优化（≤3 秒）

3 秒的延迟预算分配建议：

| 阶段 | 目标耗时 | 当前估计 |
|------|----------|----------|
| Embedding 生成（查询向量化） | ≤200ms | ~300-500ms |
| 向量检索（ChromaDB） | ≤100ms | ~50-100ms |
| BM25 检索 | ≤50ms | ~100-200ms（含磁盘加载） |
| Reranker | ≤300ms | ~500ms-1s |
| LLM 生成（首 token） | ≤1s | ~1-2s |
| 网络 + 其他开销 | ≤350ms | — |

### 4.1 BM25 索引内存缓存（高优先级）

当前每次请求都从磁盘加载 BM25 索引，这是主要延迟来源之一。

```python
# rag/indexing/bm25_store.py - 添加内存缓存
import threading
from functools import lru_cache

class BM25Store:
    _cache: dict = {}  # 类级别缓存
    _cache_lock = threading.Lock()
    
    def load(self):
        cache_key = str(self.index_path)
        mtime = self.index_path.stat().st_mtime if self.index_path.exists() else 0
        
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and cached['mtime'] == mtime:
                self._bm25 = cached['bm25']
                self.documents = cached['documents']
                return
        
        # 从磁盘加载
        self._load_from_disk()
        
        with self._cache_lock:
            self._cache[cache_key] = {
                'mtime': mtime,
                'bm25': self._bm25,
                'documents': self.documents,
            }
```

### 4.2 并行化检索（高优先级）

当前向量检索和 BM25 检索是串行的，可以并行执行：

```python
# rag/retrieval/hybrid.py - 并行执行两路检索
import asyncio
from concurrent.futures import ThreadPoolExecutor

class HybridRetriever:
    def retrieve(self, query: str) -> list[RetrievalItem]:
        """并行执行向量检索和 BM25 检索。"""
        with ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(
                self.vector_search, query, self.config.vector_top_k
            )
            bm25_future = executor.submit(
                self.bm25_search, query, self.config.bm25_top_k
            )
            vector_hits = vector_future.result()
            bm25_hits = bm25_future.result()
        
        fused = self._rrf_fuse(vector_hits=vector_hits, bm25_hits=bm25_hits)
        return [
            RetrievalItem(document=item.document, score=item.fused_score, stage="hybrid")
            for item in fused[: self.config.hybrid_top_k]
        ]
```

### 4.3 Embedding 服务缓存

对相同查询的 embedding 结果进行缓存，避免重复调用远程服务：

```python
# rag/utils/embedding_cache.py - 新建缓存工具
import hashlib
from functools import lru_cache

class CachedEmbeddings:
    """带 LRU 缓存的 Embedding 包装器。"""
    
    def __init__(self, embeddings, cache_size: int = 512):
        self._embeddings = embeddings
        self._cache: dict = {}
        self._cache_size = cache_size
    
    def embed_query(self, text: str) -> list[float]:
        key = hashlib.md5(text.encode()).hexdigest()
        if key not in self._cache:
            if len(self._cache) >= self._cache_size:
                # 简单 FIFO 淘汰
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[key] = self._embeddings.embed_query(text)
        return self._cache[key]
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)
```

```python
# rag/retrieval/hybrid.py - 使用缓存
from rag.utils.embedding_cache import CachedEmbeddings

class HybridRetriever:
    def __init__(self, config: RagConfig) -> None:
        raw_embeddings = create_embeddings(config)
        self.embeddings = CachedEmbeddings(raw_embeddings, cache_size=256)
        self.vector_store = get_vector_store(config, self.embeddings)
        ...
```

### 4.4 减少 Reranker 候选数量

```bash
# .env - 减少送入 reranker 的候选数
HYBRID_TOP_K=15   # 从 30 降低到 15
FINAL_TOP_K=6     # 从 8 降低到 6（减少 LLM 上下文长度）
```

### 4.5 ChromaDB 连接复用

当前每次 `HybridRetriever` 初始化都会创建新的 Chroma 连接，`RagService` 应该复用实例：

```python
# rag/service.py - 确保 retrieval_pipeline 只初始化一次（当前已是单例，✅ 正确）
# 关键：确保 FastAPI 应用中 rag_service 是模块级单例，不要在每次请求中重新创建
# rag/api/main.py 中已正确实现（create_app 中只创建一次）✅
```

---

## 5. 稳定性优化（7×24）

### 5.1 Chroma 连接健壮性

当前代码已有 `_refresh_vector_store()` 处理 collection 失效，但需要补充更多场景：

```python
# rag/retrieval/hybrid.py - 增强错误恢复
def vector_search(self, query: str, top_k: int) -> list[tuple[Document, float]]:
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return self.vector_store.similarity_search_with_score(query, k=top_k)
        except Exception as exc:
            if self._is_missing_collection_error(exc):
                self.logger.info("Chroma collection 已重建，刷新连接（第 %d 次）", attempt + 1)
                self._refresh_vector_store()
                continue
            if attempt == max_retries - 1:
                self.logger.error("向量检索失败（已重试 %d 次）: %s", max_retries, exc)
                return []
            self.logger.warning("向量检索失败，重试中: %s", exc)
    return []
```

### 5.2 API 超时保护

```python
# rag/api/main.py - 为问答接口添加超时保护
import asyncio
from fastapi import HTTPException

@app.post("/v1/qa", response_model=AskResponse)
async def ask_question(payload: AskRequest, ...):
    try:
        # 设置 30 秒超时，防止 LLM 服务无响应时请求挂起
        result = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(
                None, lambda: rag_service.ask(payload.query, ...)
            ),
            timeout=30.0
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="请求超时，请稍后重试")
```

### 5.3 健康检查增强

当前 `/health/ready` 只检查 job backend，建议增加 Chroma 和 BM25 检查：

```python
# rag/api/main.py - 增强就绪检查
@app.get("/health/ready")
def readiness() -> dict:
    checks = {}
    
    # Job backend 检查
    checks["job_backend"] = jobs.healthcheck()
    
    # Chroma 连接检查
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(base_config.chroma_persist_dir))
        client.list_collections()
        checks["chroma"] = True
    except Exception:
        checks["chroma"] = False
    
    # BM25 索引检查
    checks["bm25_index"] = base_config.bm25_index_path.exists()
    
    all_healthy = all(checks.values())
    if not all_healthy:
        raise HTTPException(
            status_code=503,
            detail={"message": "服务未就绪", "checks": checks}
        )
    return {"status": "ready", "checks": checks}
```

### 5.4 索引任务并发保护

防止多个索引任务同时运行导致数据不一致：

```python
# rag/api/jobs.py - 确认已有并发控制（检查 IndexJobManager.submit()）
# 如果没有，添加：
import threading

class IndexJobManager:
    def __init__(self, ...):
        self._index_lock = threading.Lock()
    
    def submit(self, ...):
        # 检查是否有正在运行的任务
        active = [j for j in self.list_jobs() if j.status in {"queued", "running"}]
        if len(active) >= 1:
            raise HTTPException(
                status_code=409,
                detail="已有索引任务在运行，请等待完成后再提交"
            )
        ...
```

### 5.5 日志与监控

```python
# 在关键路径添加结构化日志，便于问题排查
# rag/retrieval/pipeline.py
import time

def run(self, query, ...):
    t0 = time.perf_counter()
    
    # ... 检索逻辑 ...
    
    elapsed = time.perf_counter() - t0
    self.logger.info(
        "检索完成 query_len=%d strategy=%s hits=%d elapsed_ms=%d",
        len(query), strategy, len(reranked), int(elapsed * 1000)
    )
    return reranked
```

---

## 6. 优化优先级路线图

### 第一阶段（1-2 天，延迟和稳定性立竿见影）

| 优先级 | 优化项 | 预期收益 | 改动范围 |
|--------|--------|----------|----------|
| P0 | BM25 内存缓存 | 延迟 -200ms | `bm25_store.py` |
| P0 | 并行化向量+BM25检索 | 延迟 -200ms | `hybrid.py` |
| P0 | 减少 HYBRID_TOP_K（30→15） | 延迟 -200ms | `.env` |
| P1 | API 超时保护 | 稳定性 | `main.py` |
| P1 | 健康检查增强 | 稳定性 | `main.py` |

### 第二阶段（3-5 天，准确率提升）

| 优先级 | 优化项 | 预期收益 | 改动范围 |
|--------|--------|----------|----------|
| P0 | 启用查询改写 | 准确率 +10-15% | `service.py` |
| P0 | 调整 chunk_size（1200→800） | 准确率 +5-10% | `.env` + 重建索引 |
| P1 | 上下文压缩 | 准确率 +5%，延迟 -300ms | `pipeline.py` |
| P1 | Embedding 查询缓存 | 延迟 -100ms | 新建 `embedding_cache.py` |
| P2 | 启用 LLM 元数据抽取 | 准确率 +5-10% | `.env` + 重建索引 |

### 第三阶段（持续优化，速度和体验）

| 优先级 | 优化项 | 预期收益 | 改动范围 |
|--------|--------|----------|----------|
| P1 | 流式输出接口 | 用户体验（首字节延迟） | `main.py` + 前端 |
| P1 | vLLM 部署参数调优 | 速度 +20-30% | 部署配置 |
| P2 | 父子分块策略 | 准确率 +5-10% | `chunker.py` |
| P2 | 混合检索权重调优 | 准确率 +3-5% | `.env` |

---

## 附录：快速配置参考

### 推荐 .env 配置

```bash
# 检索参数（平衡准确率和延迟）
CHUNK_SIZE=800
CHUNK_OVERLAP=150
VECTOR_TOP_K=15
BM25_TOP_K=15
HYBRID_TOP_K=15
FINAL_TOP_K=6

# RRF 融合参数
RRF_K=60
VECTOR_WEIGHT=1.0
BM25_WEIGHT=1.0

# LLM 元数据抽取（索引时启用，提升准确率）
ENABLE_LLM_EXTRACTION=true
LLM_EXTRACTION_CONCURRENCY=4
LLM_EXTRACTION_MAX_CHARS=3000

# 模型超时（防止挂起）
MODEL_REQUEST_TIMEOUT=30.0
```

### 性能基准测试

优化前后建议用以下方式测量：

```bash
# 测量单次问答延迟
curl -w "\n总耗时: %{time_total}s\n" \
  -X POST http://localhost:8000/v1/qa \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-local-key" \
  -d '{"query": "测试问题", "strategy": "hybrid", "top_k": 6}'

# 测量 LLM 推理速度（token/s）
# 在审计日志中查看 latency_ms 和 retrieval_count
tail -f storage/audit_logs/*.jsonl | grep '"event":"qa"'
```

---

## 7. 前端界面优化

当前前端是一个功能完整的管理控制台，但在**用户体验**、**问答交互**和**性能感知**上还有较大提升空间。

### 7.1 问答页面：流式输出（最高优先级）

**现状：** 用户点击"提问"后，整个页面等待后端返回完整答案才显示，延迟感强。

**优化：** 接入后端流式接口，逐 token 渲染，用户立即看到输出。

```javascript
// frontend/js/app.js - 替换 _submitQuestion 中的问答请求
async _submitQuestion() {
    const question = document.getElementById('input-question').value.trim();
    const strategy = document.getElementById('select-strategy').value;
    const topK = parseInt(document.getElementById('input-topk').value);

    // 显示答案区域，清空内容
    const resultCard = document.getElementById('qa-result-card');
    const answerEl = document.getElementById('qa-answer');
    resultCard.style.display = '';
    answerEl.innerHTML = '<span class="streaming-cursor">▋</span>';

    try {
        const response = await fetch(`${apiClient.baseUrl}/v1/qa/stream`, {
            method: 'POST',
            headers: apiClient._getHeaders(),
            body: JSON.stringify({ query: question, strategy, top_k: topK }),
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let fullText = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            const lines = decoder.decode(value).split('\n');
            for (const line of lines) {
                if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
                const data = JSON.parse(line.slice(6));
                if (data.token) {
                    fullText += data.token;
                    // 实时渲染 Markdown
                    answerEl.innerHTML = Markdown.render(fullText) +
                        '<span class="streaming-cursor">▋</span>';
                }
            }
        }

        // 流结束，移除光标，渲染最终结果
        answerEl.innerHTML = Markdown.render(fullText);

    } catch (error) {
        answerEl.innerHTML = `<span class="text-error">请求失败: ${Utils.escapeHtml(error.message)}</span>`;
    }
}
```

```css
/* frontend/css/style.css - 流式光标动画 */
.streaming-cursor {
    display: inline-block;
    animation: blink 0.8s step-end infinite;
    color: var(--accent-color, #4fc3f7);
    font-weight: bold;
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0; }
}
```

### 7.2 问答页面：交互体验改进

**7.2.1 问答历史记录（会话保留）**

当前每次刷新页面问答记录消失，建议在前端维护会话历史：

```javascript
// frontend/js/app.js - 在 RAGApp 构造函数中初始化历史
constructor() {
    // ...
    this.qaSessionHistory = [];  // 当前会话的问答记录
}

// 每次问答后追加到历史
_appendToHistory(question, answer) {
    this.qaSessionHistory.unshift({ question, answer, time: new Date() });
    this._renderQAHistory();
}

_renderQAHistory() {
    const container = document.getElementById('qa-history-list');
    if (!container) return;
    container.innerHTML = this.qaSessionHistory.slice(0, 10).map((item, i) => `
        <div class="qa-history-item" onclick="app._restoreQuestion('${Utils.escapeHtml(item.question)}')">
            <span class="qa-history-q">${Utils.truncate(item.question, 50)}</span>
            <span class="qa-history-time text-muted">${Utils.formatTime(item.time)}</span>
        </div>
    `).join('');
}
```

**7.2.2 快捷键支持**

```javascript
// frontend/js/app.js - 绑定 Ctrl+Enter 提交问题
const textarea = document.getElementById('input-question');
if (textarea) {
    textarea.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            document.getElementById('btn-ask').click();
        }
    });
}
```

**7.2.3 检索来源可视化**

当前参考来源只显示文件名和分数，建议增加相关度进度条：

```javascript
// frontend/js/app.js - 增强来源渲染
_renderSources(retrievals) {
    const container = document.getElementById('qa-sources');
    const maxScore = Math.max(...retrievals.map(r => r.score), 1);

    container.innerHTML = retrievals.map((item, i) => `
        <div class="source-item">
            <div class="source-header">
                <span class="source-index">[${i + 1}]</span>
                <span class="source-file">${Utils.escapeHtml(item.source)}</span>
                <span class="source-page text-muted">第 ${item.page} 页</span>
                <span class="source-score">${(item.score * 100).toFixed(1)}%</span>
            </div>
            <div class="source-bar">
                <div class="source-bar-fill" style="width: ${(item.score / maxScore * 100).toFixed(1)}%"></div>
            </div>
            <div class="source-snippet text-muted">${Utils.escapeHtml(item.snippet)}</div>
        </div>
    `).join('');
}
```

```css
/* frontend/css/style.css */
.source-item {
    padding: 10px 0;
    border-bottom: 1px solid var(--border-color);
}
.source-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
}
.source-bar {
    height: 4px;
    background: var(--bg-secondary);
    border-radius: 2px;
    margin: 4px 0;
}
.source-bar-fill {
    height: 100%;
    background: var(--accent-color, #4fc3f7);
    border-radius: 2px;
    transition: width 0.3s ease;
}
.source-snippet {
    font-size: 0.82rem;
    line-height: 1.5;
    margin-top: 4px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
```

### 7.3 仪表盘：实时性能指标

在仪表盘增加关键性能指标卡片，直观展示是否达标：

```html
<!-- frontend/index.html - 在仪表盘索引统计卡片后新增性能指标卡片 -->
<div class="card">
    <div class="card-header">
        <h3 class="card-title">性能指标</h3>
        <span class="text-muted text-sm">基于最近 50 次问答</span>
    </div>
    <div class="card-body">
        <div class="stats-grid">
            <div class="stat-item">
                <span class="stat-value" id="perf-avg-latency">--</span>
                <span class="stat-label">平均延迟 (ms)</span>
                <span class="stat-target" id="perf-latency-status"></span>
            </div>
            <div class="stat-item">
                <span class="stat-value" id="perf-p95-latency">--</span>
                <span class="stat-label">P95 延迟 (ms)</span>
            </div>
            <div class="stat-item">
                <span class="stat-value" id="perf-success-rate">--</span>
                <span class="stat-label">成功率</span>
                <span class="stat-target" id="perf-success-status"></span>
            </div>
            <div class="stat-item">
                <span class="stat-value" id="perf-total-qa">--</span>
                <span class="stat-label">累计问答次数</span>
            </div>
        </div>
    </div>
</div>
```

```javascript
// frontend/js/app.js - 从审计日志计算性能指标
async _loadPerformanceStats() {
    try {
        const data = await apiClient.getAuditLogs({ limit: 50 });
        const qaLogs = data.filter(e => e.event === 'qa');
        if (qaLogs.length === 0) return;

        const latencies = qaLogs
            .filter(e => e.latency_ms != null)
            .map(e => e.latency_ms)
            .sort((a, b) => a - b);

        const avgLatency = Math.round(latencies.reduce((s, v) => s + v, 0) / latencies.length);
        const p95Latency = latencies[Math.floor(latencies.length * 0.95)] ?? '--';
        const successCount = qaLogs.filter(e => e.status === 'succeeded').length;
        const successRate = ((successCount / qaLogs.length) * 100).toFixed(1) + '%';

        document.getElementById('perf-avg-latency').textContent = avgLatency;
        document.getElementById('perf-p95-latency').textContent = p95Latency;
        document.getElementById('perf-success-rate').textContent = successRate;
        document.getElementById('perf-total-qa').textContent = qaLogs.length;

        // 达标状态标记
        const latencyOk = avgLatency <= 3000;
        const latencyStatus = document.getElementById('perf-latency-status');
        if (latencyStatus) {
            latencyStatus.textContent = latencyOk ? '✅ 达标' : '⚠️ 超标';
            latencyStatus.className = latencyOk ? 'stat-target ok' : 'stat-target warn';
        }
    } catch (e) {
        // 静默失败，不影响主界面
    }
}
```

```css
/* frontend/css/style.css */
.stat-target {
    font-size: 0.75rem;
    margin-top: 2px;
}
.stat-target.ok   { color: #4caf50; }
.stat-target.warn { color: #ff9800; }
```

### 7.4 知识库管理：索引进度实时显示

当前索引任务需要手动点击刷新才能看到进度，建议改为自动轮询：

```javascript
// frontend/js/app.js - 索引任务自动轮询
_startIndexTaskPolling() {
    if (this._indexPollTimer) return;  // 防止重复启动
    this._indexPollTimer = setInterval(async () => {
        const data = await apiClient.getIndexTasks({ limit: 10 });
        const tasks = data.tasks || data.items || data || [];
        const hasActive = tasks.some(t => this._isActiveIndexTask(t));

        this._renderIndexTasks(tasks);

        if (!hasActive) {
            // 没有活跃任务时停止轮询
            clearInterval(this._indexPollTimer);
            this._indexPollTimer = null;
        }
    }, 3000);  // 每 3 秒刷新一次
}

// 创建索引任务后自动启动轮询
async _createIndexTask() {
    // ... 原有逻辑 ...
    Toast.success(`索引任务已创建`);
    this._startIndexTaskPolling();  // 新增：启动自动轮询
}
```

**索引进度条（基于已知文件数估算）：**

```html
<!-- frontend/index.html - 在索引任务表格上方添加进度条 -->
<div id="index-progress-bar" class="index-progress hidden">
    <div class="index-progress-label">
        <span id="index-progress-text">正在索引...</span>
        <span id="index-progress-pct">--</span>
    </div>
    <div class="progress-track">
        <div class="progress-fill" id="index-progress-fill" style="width: 0%"></div>
    </div>
</div>
```

```css
/* frontend/css/style.css */
.index-progress { margin-bottom: 12px; }
.index-progress-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    margin-bottom: 4px;
    color: var(--text-muted);
}
.progress-track {
    height: 6px;
    background: var(--bg-secondary);
    border-radius: 3px;
    overflow: hidden;
}
.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #4fc3f7, #0288d1);
    border-radius: 3px;
    transition: width 0.5s ease;
}
```

### 7.5 全局 UX 改进

**7.5.1 空状态优化**

当前空状态只显示"暂无数据"，建议引导用户操作：

```javascript
// 在各表格空状态中加入操作引导
const emptyKnowledge = `
    <tr><td colspan="4" class="text-center" style="padding: 32px;">
        <div style="color: var(--text-muted);">
            <svg width="40" height="40" ...></svg>
            <p>还没有已索引的文档</p>
            <button class="btn btn-primary btn-sm" onclick="app._navigateTo('knowledge')">
                去创建索引任务
            </button>
        </div>
    </td></tr>
`;
```

**7.5.2 操作反馈增强**

删除、重建等危险操作增加二次确认弹窗（当前已有 `window.confirm`，建议替换为自定义 Modal）：

```javascript
// frontend/js/components.js - 新增确认弹窗组件
class ConfirmDialog {
    static show({ title, message, confirmText = '确认', cancelText = '取消', danger = false }) {
        return new Promise((resolve) => {
            // 动态创建弹窗 DOM
            const modal = document.createElement('div');
            modal.className = 'modal-overlay active';
            modal.innerHTML = `
                <div class="modal" style="max-width: 400px;">
                    <div class="modal-header">
                        <h3>${Utils.escapeHtml(title)}</h3>
                    </div>
                    <div class="modal-body">
                        <p>${Utils.escapeHtml(message)}</p>
                    </div>
                    <div class="modal-footer">
                        <button class="btn btn-outline" id="confirm-cancel">${cancelText}</button>
                        <button class="btn ${danger ? 'btn-danger' : 'btn-primary'}" id="confirm-ok">
                            ${confirmText}
                        </button>
                    </div>
                </div>
            `;
            document.body.appendChild(modal);
            modal.querySelector('#confirm-ok').onclick = () => { modal.remove(); resolve(true); };
            modal.querySelector('#confirm-cancel').onclick = () => { modal.remove(); resolve(false); };
        });
    }
}
```

**7.5.3 页面加载骨架屏**

替换"加载中..."文字为骨架屏，减少视觉跳动：

```css
/* frontend/css/style.css */
.skeleton {
    background: linear-gradient(90deg,
        var(--bg-secondary) 25%,
        var(--bg-tertiary, #2a2a3a) 50%,
        var(--bg-secondary) 75%
    );
    background-size: 200% 100%;
    animation: skeleton-loading 1.5s infinite;
    border-radius: 4px;
    height: 16px;
}

@keyframes skeleton-loading {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

.skeleton-row td { padding: 12px 8px; }
```

```javascript
// 在加载数据前渲染骨架屏
_showTableSkeleton(tbody, cols, rows = 3) {
    tbody.innerHTML = Array(rows).fill(0).map(() => `
        <tr class="skeleton-row">
            ${Array(cols).fill(0).map(() =>
                `<td><div class="skeleton" style="width: ${60 + Math.random() * 30}%"></div></td>`
            ).join('')}
        </tr>
    `).join('');
}
```

### 7.6 前端界面优化优先级

| 优先级 | 优化项 | 用户感知收益 | 改动范围 |
|--------|--------|-------------|----------|
| P0 | 流式输出（逐 token 显示） | 延迟感消失，体验质变 | `app.js` + 后端 |
| P0 | Ctrl+Enter 快捷提交 | 操作效率 | `app.js` 5 行 |
| P1 | 索引任务自动轮询 | 无需手动刷新 | `app.js` |
| P1 | 来源相关度进度条 | 结果可信度直观 | `app.js` + `style.css` |
| P1 | 仪表盘性能指标卡片 | 达标状态一目了然 | `index.html` + `app.js` |
| P2 | 骨架屏替换加载文字 | 视觉体验 | `style.css` + `app.js` |
| P2 | 自定义确认弹窗 | 操作安全感 | `components.js` |
| P2 | 问答会话历史 | 使用连贯性 | `app.js` |
