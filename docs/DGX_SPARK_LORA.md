# DGX Spark 上的 LoRA 微调流程

适用目标：

1. 在线 RAG 完成脱敏、上传和建索引
2. 用 teacher model 蒸馏 Q&A 训练集
3. 在 DGX Spark 上对本地基础模型做 LoRA 微调
4. 将 adapter 合并回完整模型
5. 断网后使用“微调后的本地模型 + 本地 RAG”离线运行

## 1. 准备训练环境

如果你的 DGX Spark 是“直接跑镜像”的部署方式，推荐把 LoRA 训练放进**单独训练容器**，不要把训练依赖塞进正在跑的 `rag-api` 推理镜像。

最低要求：

- 当前仓库已同步到 DGX Spark 主机
- 已有一个 **DGX Spark / CUDA / ARM64 兼容的 PyTorch 训练镜像**
- 基础模型已在宿主机 `./models/...` 下可读，并且应是可训练的 HF BF16/FP16 权重目录，不是 NVFP4 推理 checkpoint

训练容器通过 `docker-compose.dgx-spark.train.yml` 和 `scripts/run_lora_container.sh` 启动。

先指定训练镜像：

```bash
cd ~/rag_app
export LORA_TRAIN_IMAGE='your-arm64-pytorch-image'
```

如果训练镜像里**还没有** `peft/transformers/datasets/accelerate`，容器入口脚本会优先尝试在仓库根目录创建 `.venv-train` 并安装 `requirements-train.txt`。

如果镜像里缺少 `python3-venv`，脚本会自动退回到 `.pydeps-train/`，用 `pip --target` 安装依赖，不需要你手工进容器补包。

如果训练镜像里这些依赖已经齐备，可以跳过容器内安装：

```bash
export LORA_SKIP_PIP_INSTALL=true
```

先做一次容器自检：

```bash
bash scripts/run_lora_container.sh python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
```

## 2. 生成训练集

先用在线 RAG 索引好的知识库蒸馏训练集：

```bash
python scripts/generate_sft_dataset.py \
  --kb-id your_kb_id \
  --rag-base-url http://127.0.0.1:8010 \
  --rag-api-key your-rag-api-key \
  --base-url https://your-teacher-model-api/v1 \
  --api-key your-teacher-api-key \
  --model your-teacher-model \
  --format messages \
  --mode grounded \
  --sample-chunks 80 \
  --qas-per-chunk 2 \
  --max-examples 160 \
  --output eval/your_kb_sft.jsonl
```

建议：

- `--format messages`：优先推荐，适合大多数指令微调模型
- `--mode grounded`：会把检索上下文一起写进 user turn，更符合“离线模型 + 本地 RAG”的使用方式

## 3. 执行 LoRA 微调

开始训练前，建议先停掉占 GPU 的在线推理服务：

```bash
docker compose -f docker-compose.dgx-spark.yml stop \
  rag-api index-worker clawx-proxy vllm-llm vllm-embed vllm-rerank
```

训练命令建议在训练容器里跑。以 `.env.dgx-spark` 里的模型路径为例：

```bash
bash scripts/run_lora_container.sh \
  python scripts/train_lora.py \
  --model-name-or-path /models/Qwen/Qwen3___6-35B-A3B \
  --data-path eval/your_kb_sft.jsonl \
  --output-dir outputs/lora-qwen35b-kb1 \
  --dataset-format messages \
  --max-seq-length 4096 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 16 \
  --num-train-epochs 3 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --gradient-checkpointing \
  --bf16
```

说明：

- 默认是**标准 LoRA**，不是 QLoRA
- 只有在你的环境明确支持时，才建议加 `--load-in-4bit`
- 默认只对 `assistant` 响应部分计算 loss；如果你确实要对整段 prompt 也训练，可以加 `--train-on-prompt`
- `--target-modules auto` 会根据模型中的线性层自动推断；如果你已有固定经验，也可以手工传入，例如：
  `--target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
- 如果这里直接报 `from_pretrained` 相关错误，通常说明 `/models/...` 里的目录更偏向 **vLLM 推理格式**或 NVFP4 压缩 checkpoint，不是 `transformers` 可训练的 HF 权重目录。那时要换成可训练的 BF16/FP16 基座模型再训。

## 4. 合并 LoRA adapter

训练完成后，把 adapter 合回完整模型目录：

```bash
bash scripts/run_lora_container.sh \
  python scripts/merge_lora.py \
  --base-model /models/Qwen/Qwen3___6-35B-A3B \
  --adapter-path outputs/lora-qwen35b-kb1 \
  --output-dir /models/Qwen3___6-35B-A3B-kb1-merged
```

合并后，你会得到一个新的完整模型目录，可直接用于离线推理。

如果目标部署仍然需要 NVFP4，下一步应使用 `docs/DGX_SPARK_NVFP4.md` 里的 ModelOpt 流程，把这个 merged BF16/FP16 模型量化成 NVFP4。不要把 llmcompressor 路径当作 NVIDIA 官方量化方案。

## 5. 切换 RAG 到微调后的模型

推荐直接用脚本改 `.env.dgx-spark`，不要手工编辑：

```bash
python scripts/switch_dgx_model.py \
  --env-file .env.dgx-spark \
  --model-dir ./models/Qwen3___6-35B-A3B-kb1-merged \
  --write-manifest
```

如果你想先预览而不落盘：

```bash
python scripts/switch_dgx_model.py \
  --env-file .env.dgx-spark \
  --model-dir ./models/Qwen3___6-35B-A3B-kb1-merged \
  --dry-run
```

确认后重启 `vllm-llm` 与 `rag-api`：

```bash
docker compose -f docker-compose.dgx-spark.yml restart vllm-llm rag-api clawx-proxy
```

## 6. 断网离线运行

只要以下内容都已在 DGX Spark 本地准备好，就可以断网运行：

- merged 后的本地模型目录
- embedding / reranker 本地模型目录
- `storage/` 下的索引与持久化数据
- `kb_data/` 下的知识库文件

离线运行时，注意不要再依赖公网 teacher model 或 Hugging Face 下载。

切换完模型后，建议先执行离线就绪检查：

```bash
python scripts/check_offline_ready.py --env-file .env.dgx-spark
```

这个检查会确认：

- merged 后的 LLM 模型目录是否真实存在
- embedding / reranker 模型是否都在本地
- Chroma 与 BM25 索引是否已落盘
- `kb_data/` 与 `storage/` 挂载目录是否齐备

## 7. 风险与建议

- 这个训练入口默认优先兼容性，不追求极限吞吐
- 如果你后续要做更大规模训练，可以再接入 `deepspeed` 或更激进的多卡并行方案
- `4bit/QLoRA` 在 ARM64 / DGX Spark 上是否稳定，强依赖你的 PyTorch 与量化栈；不要在首轮流程里把它当默认选项
- 微调不会替代 RAG。你的目标流程应该仍然是“本地微调模型 + 本地 RAG”组合，而不是单独依赖微调模型记住全部知识
