# scripts/ — 工具脚本

开发和运维辅助脚本。

| 文件 | 说明 |
|------|------|
| `benchmark_llm.py` | LLM 性能基准测试（单请求延迟、吞吐量） |
| `benchmark_llm_concurrent.py` | LLM 并发压测（多线程并发请求） |
| `generate_eval_dataset.py` | 用 LLM 自动生成 RAG 评测集（JSON） |
| `generate_sft_dataset.py` | 从知识库索引 chunk 蒸馏 LoRA / SFT 问答训练集（JSONL） |
| `migrate_dgx_spark_scp.ps1` | 从 Windows 通过 SCP 只迁移本次新增/修改文件到 DGX Spark |
| `train_lora.py` | 读取 `messages/alpaca/raw` JSONL 训练集，执行本地模型 LoRA 微调 |
| `merge_lora.py` | 将训练完成的 LoRA adapter 合并回基础模型，输出完整离线模型 |
| `quantize_nvfp4.py` | 将 merged Hugging Face 模型基于本地校准集压成 NVFP4 compressed-tensors 模型 |
| `container_lora_entrypoint.sh` | DGX Spark 训练容器入口：准备 `.venv-train` 并执行 LoRA 相关命令 |
| `run_lora_container.sh` | 用 `docker compose run` 启动 DGX Spark 训练容器并执行命令 |
| `switch_dgx_model.py` | 把 `.env.dgx-spark` 切换到指定 merged 模型目录 |
| `check_offline_ready.py` | 检查 DGX Spark 离线运行所需的模型、索引和挂载目录是否齐备 |
| `verify_imports.py` | 验证项目所有模块可正常导入 |
| `verify_runtime.sh` | 运行时环境验证（检查 Python、GPU、依赖等） |
| `run-cluster-node.sh` | 集群节点启动脚本 |

## 长上下文压测

```bash
python scripts/benchmark_llm_concurrent.py --prompt-repeat-chars 30000 --concurrency 1 --rounds 1 --max-tokens 128 --timeout 600
```

也可以用 `--prompt-file path/to/prompt.txt` 从文件读取长 prompt。
