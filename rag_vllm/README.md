# rag_vllm/ — vLLM 客户端封装

为 RAG 系统提供统一的 vLLM 模型调用接口，封装 LLM、Embedding、Reranker 三类服务。

## 文件说明

| 文件 | 职责 |
|------|------|
| `chat.py` | LLM 聊天客户端，封装 vLLM 的 chat completion 接口 |
| `embeddings.py` | Embedding 客户端，文本转向量（兼容 LangChain Embeddings 接口） |
| `reranker.py` | Reranker 客户端，调用 vLLM 的 cross-encoder 重排序接口 |
| `vl_embeddings.py` | 视觉语言 Embedding 客户端（图文联合嵌入） |
| `vl_reranker.py` | 视觉语言 Reranker 客户端（图文联合重排序） |
| `endpoints.py` | 服务端点管理，根据配置构建各模型服务的 URL |

## 依赖

```
langchain-core==0.3.80
langchain-openai==0.3.28
requests==2.32.3
```

## 使用方式

该包通过 `requirements.txt` 中的 `-e ./rag_vllm` 以可编辑模式安装，被 `rag/` 核心包引用。

模型服务地址通过环境变量配置：

| 环境变量 | 说明 |
|----------|------|
| `VLLM_LLM_BASE_URL` | LLM 服务地址 |
| `VLLM_EMBED_BASE_URL` | Embedding 服务地址 |
| `VLLM_RERANK_BASE_URL` | Reranker 服务地址 |
