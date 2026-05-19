# retrieval/ — 混合检索与重排序

实现"召回 + 融合 + 精排"三阶段检索管线，平衡覆盖率和准确率。

## 文件说明

| 文件 | 职责 |
|------|------|
| `hybrid.py` | 混合检索：向量召回 + BM25 召回 + RRF 融合排序 |
| `reranker.py` | Reranker 精排（调用 vLLM Reranker 模型） |
| `pipeline.py` | 检索阶段统一编排，串联召回 → 融合 → 精排 |
| `query_rewriter.py` | 查询改写：结合对话历史生成多个检索查询 |

## 检索流程

```
用户查询
  → QueryRewriter 改写（可选，含历史上下文）
  → 向量检索（ChromaDB，vector_top_k 条）
  → BM25 检索（关键词匹配，bm25_top_k 条）
  → RRF 融合排序（vector_weight + bm25_weight）
  → Reranker 精排（vllm-rerank，输出 final_top_k 条）
  → 返回 RetrievalItem 列表
```

## 关键参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `vector_top_k` | 向量召回数量 | 配置文件定义 |
| `bm25_top_k` | BM25 召回数量 | 配置文件定义 |
| `hybrid_top_k` | RRF 融合后保留数量 | 配置文件定义 |
| `final_top_k` | Reranker 精排后最终数量 | 配置文件定义 |
| `rrf_k` | RRF 融合常数 | 配置文件定义 |
| `vector_weight` / `bm25_weight` | 向量/BM25 权重 | 配置文件定义 |
