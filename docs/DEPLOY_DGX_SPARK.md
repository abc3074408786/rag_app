# 迁移到 DGX Spark 部署指南

## 前置条件

| 项目 | 要求 |
|------|------|
| 硬件 | NVIDIA DGX Spark (GB10 GPU, ARM64) |
| 操作系统 | Ubuntu / DGX OS |
| Docker | ≥ 24.0 + NVIDIA Container Toolkit |
| Docker Compose | ≥ v2.20 |
| 显存 | 约 50 GB（LLM 30% + Embed 8% + Rerank 8%） |
| 磁盘 | 模型约 80 GB + 存储空间 |

## 步骤一：传输代码到 DGX Spark

### 方式 A：Git 拉取（推荐）

```bash
# 在 DGX Spark 上
git clone <你的仓库地址> ~/rag_app
cd ~/rag_app
```

### 方式 B：从 Windows 直接传输

```powershell
# 在 Windows 上（排除不需要的目录）
scp -r d:\rag_app\* user@<DGX_IP>:~/rag_app/
```

或打包传输（更快）：

```powershell
# Windows 上
cd d:\rag_app
tar -czf rag_app.tar.gz --exclude=storage --exclude=.rag_storage --exclude=models --exclude=hf_cache --exclude=.venv --exclude=__pycache__ .
scp rag_app.tar.gz user@<DGX_IP>:~/

# DGX Spark 上
mkdir -p ~/rag_app && cd ~/rag_app
tar -xzf ~/rag_app.tar.gz
```

## 步骤二：准备模型文件

模型需要放到 `./models/` 目录下：

```bash
cd ~/rag_app
mkdir -p models

# 方法 1: 使用 huggingface-cli 下载
pip install huggingface_hub
huggingface-cli download RedHatAI/Qwen3.6-35B-A3B-NVFP4 --local-dir models/RedHatAI/Qwen3___6-35B-A3B-NVFP4
huggingface-cli download Qwen/Qwen3-Embedding-4B --local-dir models/Qwen/Qwen3-Embedding-4B
huggingface-cli download Qwen/Qwen3-Reranker-4B --local-dir models/Qwen/Qwen3-Reranker-4B

# 方法 2: 如果已有模型，直接拷贝/软链接
ln -s /path/to/your/models/* models/
```

## 步骤三：准备 vLLM 镜像

```bash
# 检查是否已有镜像
docker images | grep vllm

# 如果没有，拉取或构建
# 选项 A：拉取预构建镜像
docker pull vllm/vllm-openai:latest

# 选项 B：使用已构建的 Spark 专用镜像（如果之前已构建）
# 确认 .env.dgx-spark 中的 VLLM_IMAGE 指向正确的标签
# VLLM_IMAGE=vllm-spark:v019-sm121
```

## 步骤四：检查配置

```bash
cd ~/rag_app

# 查看/编辑环境配置
cat .env.dgx-spark
```

**必须检查和修改的项：**

```bash
# 1. API 密钥 —— 改掉默认值！
RAG_API_KEY=<你的安全密钥>

# 2. vLLM 镜像标签 —— 确认与本地镜像匹配
VLLM_IMAGE=vllm-spark:v019-sm121
VLLM_RERANK_IMAGE=vllm/vllm-openai:latest

# 3. 模型路径 —— 确认与实际下载路径一致
VLLM_LLM_MODEL_PATH=/models/RedHatAI/Qwen3___6-35B-A3B-NVFP4
VLLM_EMBED_MODEL_PATH=/models/Qwen/Qwen3-Embedding-4B
VLLM_RERANK_MODEL_PATH=/models/Qwen/Qwen3-Reranker-4B

# 4. 显存分配 —— 根据实际显存调整
VLLM_LLM_GPU_MEMORY_UTILIZATION=0.30
VLLM_EMBED_GPU_MEMORY_UTILIZATION=0.08
VLLM_RERANK_GPU_MEMORY_UTILIZATION=0.08
```

## 步骤五：创建存储目录

```bash
cd ~/rag_app
mkdir -p storage/chroma storage/bm25 storage/postgres storage/redis storage/audit
mkdir -p data hf_cache
```

## 步骤六：构建 RAG 应用镜像

```bash
cd ~/rag_app
docker build -t local-rag-api:cuda13-py310-arm64 .
```

> 首次构建需要约 10-15 分钟（编译 Python 3.10 + 安装依赖）。

## 步骤七：启动所有服务

```bash
cd ~/rag_app

# 启动（后台运行）
docker compose -f docker-compose.dgx-spark.yml up -d

# 查看启动日志
docker compose -f docker-compose.dgx-spark.yml logs -f
```

### 启动顺序（链式依赖）

```
vllm-embed (先启动，约 3-5 分钟)
  └─→ vllm-llm (等 embed 健康后启动，约 3-5 分钟)
      └─→ vllm-rerank (等 llm 健康后启动，约 2-3 分钟)
          └─→ rag-api + index-worker + clawx-proxy
```

**总启动时间约 10-15 分钟**（首次加载模型会更久）。

## 步骤八：验证部署

```bash
# 1. 检查所有容器状态
docker compose -f docker-compose.dgx-spark.yml ps

# 2. 检查健康状态
curl http://localhost:8010/health/ready

# 3. 测试问答接口
curl -X POST http://localhost:8010/v1/qa \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me" \
  -d '{"query": "测试问题", "strategy": "hybrid"}'

# 4. 访问前端界面
# 浏览器打开 http://<DGX_IP>:8010
```

## 常用运维命令

```bash
# 查看实时日志
docker compose -f docker-compose.dgx-spark.yml logs -f rag-api
docker compose -f docker-compose.dgx-spark.yml logs -f vllm-llm

# 重启单个服务
docker compose -f docker-compose.dgx-spark.yml restart rag-api

# 停止所有服务
docker compose -f docker-compose.dgx-spark.yml down

# 停止并清除数据（谨慎！）
docker compose -f docker-compose.dgx-spark.yml down -v

# 查看 GPU 使用
nvidia-smi

# 查看显存分配
watch -n 2 nvidia-smi
```

## 端口映射

| 端口 | 服务 | 说明 |
|------|------|------|
| 8010 | rag-api | RAG 主服务 + 前端界面 |
| 18000 | vllm-llm | LLM 推理（OpenAI 兼容） |
| 18001 | vllm-embed | Embedding（仅 localhost） |
| 18002 | vllm-rerank | Reranker（仅 localhost） |
| 18010 | clawx-proxy | LLM 代理（可选） |

## 故障排查

| 症状 | 可能原因 | 解决方法 |
|------|----------|----------|
| vllm 容器反复重启 | 显存不足 | 降低 `GPU_MEMORY_UTILIZATION` |
| 模型加载超时 | 模型文件缺失/路径错误 | 检查 `VLLM_*_MODEL_PATH` 与 `./models/` |
| rag-api 无法连接 vllm | 容器网络问题 | `docker network ls`，确认在同一网络 |
| 索引任务卡住 | Redis/Postgres 连接失败 | 检查 `job-redis` 和 `job-postgres` 容器状态 |
| 前端显示空白 | 静态文件未挂载 | 确认 `frontend/` 目录在镜像中 |
