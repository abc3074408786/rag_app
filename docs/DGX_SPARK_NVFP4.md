# DGX Spark 上把 Merged HF 模型导出为 NVFP4

适用场景：

1. 你已经完成 LoRA 微调。
2. 你已经得到一个可正常加载的 merged Hugging Face 模型目录。
3. 你希望把这个 merged 模型继续压成适合 DGX Spark / vLLM 部署的 NVFP4 checkpoint。

这一步不是训练，也不是再次蒸馏，而是后训练量化（PTQ）。

## 1. 正确顺序

对于你现在这条链路，顺序应该是：

```text
HF BF16/FP16 base model -> LoRA fine-tune -> merged HF model -> ModelOpt NVFP4 quantization -> offline serving
```

不要直接对 `LoRA adapter` 做 NVFP4。
也不要直接在 `NVFP4` 推理权重目录上做 LoRA 训练。

## 2. 官方量化路径

DGX Spark / NVIDIA runtime 对齐的 NVFP4 量化路径应使用 NVIDIA TensorRT Model Optimizer，也就是 Python 包里的 `modelopt`。

参考 NVIDIA DGX Spark NVFP4 文档：<https://build.nvidia.com/spark/nvfp4-quantization/overview>；ModelOpt 文档：<https://nvidia.github.io/Model-Optimizer/>。

仓库中的官方路径脚本是：

```text
scripts/quantize_modelopt_nvfp4.py
```

`llmcompressor` 不是 NVIDIA 官方 NVFP4 导出链路。仓库里的 `scripts/quantize_nvfp4.py` 只保留为 compressed-tensors / llmcompressor 的实验兼容路径，不再作为默认推荐方案。

推荐在带有 CUDA / ARM64 / PyTorch / ModelOpt 的训练或量化容器里运行。若当前镜像没有 `modelopt`，需要安装 NVIDIA TensorRT Model Optimizer 对应版本；不要用 `requirements-quantize.txt` 代替它，那个文件是给旧的 llmcompressor 实验路径准备的。

## 3. 量化输入

推荐输入：

- `--model-name-or-path`：你刚合并出来的完整 HF BF16/FP16 模型目录
- `--data-path`：本地领域校准集，直接用前面蒸馏出来的 `messages/alpaca/raw` JSONL

对于你现在的流程，最直接就是：

- merged 模型：`/models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full`
- 校准集：`eval_model/data_clean_sft.jsonl`

## 4. 执行 ModelOpt NVFP4 量化

示例命令：

```bash
cd ~/rag_app
export LORA_TRAIN_IMAGE='vllm-spark:v019-sm121'
export LORA_SKIP_PIP_INSTALL=true

sudo rm -rf /models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full-nvfp4

bash scripts/run_lora_container.sh \
  python scripts/quantize_modelopt_nvfp4.py \
  --model-name-or-path /models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full \
  --data-path eval_model/data_clean_sft.jsonl \
  --output-dir /models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full-nvfp4 \
  --dataset-format messages \
  --num-calibration-samples 160 \
  --max-seq-length 1024 \
  --config default \
  --device-map cuda \
  --trust-remote-code
```

说明：

- `--config default` 使用 `modelopt.torch.quantization.NVFP4_DEFAULT_CFG`。
- `--config awq-lite` / `awq-full` 可用于尝试 AWQ 校准配置，但要用基准集比较效果后再采用。
- `--max-seq-length 1024` 是更保守的起点；确认显存足够后再提高。
- `--num-calibration-samples 160` 会使用当前 160 条 SFT 样本做校准。

如果量化过程 OOM，优先降低：

1. `--num-calibration-samples`
2. `--max-seq-length`
3. 改用 `--device-map auto --max-gpu-memory <N>GiB --max-cpu-memory <N>GiB --offload-folder /tmp/modelopt-offload`

## 5. 量化输出

成功后会得到一个新的 NVFP4 模型目录，例如：

```text
/models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full-nvfp4
```

脚本还会写出：

- `modelopt_quantization_manifest.json`

用于记录量化器、配置、输入模型、校准集、样本数和序列长度。

## 6. 切换 DGX Spark 到 NVFP4 模型

量化完成后，切换 `.env.dgx-spark`：

```bash
python scripts/switch_dgx_model.py \
  --env-file .env.dgx-spark \
  --model-dir ./models/Qwen/Qwen3___6-35B-A3B-data_clean-merged-full-nvfp4 \
  --write-manifest
```

检查离线运行条件：

```bash
python scripts/check_offline_ready.py --env-file .env.dgx-spark
```

然后启动或重启服务：

```bash
docker compose -f docker-compose.dgx-spark.yml up -d
docker compose -f docker-compose.dgx-spark.yml ps
```

## 7. llmcompressor 实验路径

如果只是想对 compressed-tensors / llmcompressor 做实验，可以仍然运行：

```text
scripts/quantize_nvfp4.py
```

但这条路径不再称为官方 NVFP4 方案，也不建议作为 DGX Spark 生产部署默认链路。它依赖的 `requirements-quantize.txt` / `requirements-quantize-vllm-latest.txt` 也只对应这个实验路径。

## 8. 常见问题

### 为什么不能直接在 NVFP4 模型上做 LoRA？

因为 NVFP4 目录本质上是压缩后的推理 checkpoint，不等价于普通可训练 HF BF16/FP16 权重目录。`transformers + peft` 对这类权重的注入和训练支持并不等价。

### 为什么先 merge 再量化？

LoRA adapter 只保存增量权重，ModelOpt 量化需要面对最终要部署的完整模型权重。正确流程是先得到完整 merged HF 模型，再对这个目录做 PTQ。

### 如果量化后效果变差怎么办？

先保留 merged BF16/FP16 模型作为回退，分别用 RAG 问答集跑基准。再尝试增加校准样本、调整 `--max-seq-length`，或比较 `default`、`awq-lite`、`awq-full` 配置。
