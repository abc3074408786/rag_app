# DGX Spark SCP 迁移

这一步只负责把本次新增/修改的文件从 Windows 迁到 DGX Spark。前提是 DGX Spark 上已经有一份基础 `rag_app` 工程目录。

## 迁移内容

默认只迁移我这次新增/修改的运行文件：

- `scripts/generate_sft_dataset.py`
- `scripts/train_lora.py`
- `scripts/merge_lora.py`
- `scripts/quantize_nvfp4.py`
- `scripts/container_lora_entrypoint.sh`
- `scripts/run_lora_container.sh`
- `scripts/_envfile.py`
- `scripts/switch_dgx_model.py`
- `scripts/check_offline_ready.py`
- `scripts/migrate_dgx_spark_scp.ps1`
- `docker-compose.dgx-spark.train.yml`
- `requirements-train.txt`
- `requirements-quantize.txt`
- `docs/DGX_SPARK_LORA.md`
- `docs/DGX_SPARK_NVFP4.md`
- `docs/MIGRATE_DGX_SPARK_SCP.md`
- `docs/README.md`
- `scripts/README.md`

默认还会在 DGX Spark 上删除已经撤掉的旧文件：

- `scripts/distill.py`
- `tests/test_distill.py`
- 对应的 `__pycache__` 文件

默认不迁移测试文件。需要测试文件时加 `-IncludeTests`。

## Windows 上执行

在 Windows PowerShell 里运行：

```powershell
cd D:\rag_app
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP
```

如果 SSH 不是 22 端口：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP `
  -Port 2222
```

如果需要指定私钥：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP `
  -IdentityFile C:\Users\you\.ssh\id_ed25519
```

如果也要把我新增的测试文件带过去：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP `
  -IncludeTests
```

如果确实要恢复到全量迁移旧模式，必须显式加 `-FullWorkspace`：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP `
  -FullWorkspace
```

建议先 dry run 看命令，不实际传输：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\migrate_dgx_spark_scp.ps1 `
  -DgxHost user@DGX_IP `
  -DryRun
```

## DGX Spark 上检查

迁移完成后：

```bash
ssh user@DGX_IP
cd ~/rag_app
ls -la
ls -la scripts/generate_sft_dataset.py scripts/train_lora.py scripts/merge_lora.py
ls -la scripts/switch_dgx_model.py scripts/check_offline_ready.py requirements-train.txt
```

确认旧文件已经不存在：

```bash
test ! -f scripts/distill.py
test ! -f tests/test_distill.py
```

## 迁移后启动

在 DGX Spark 上：

```bash
cd ~/rag_app
docker compose -f docker-compose.dgx-spark.yml config
docker build -t local-rag-api:cuda13-py310-arm64 .
docker compose -f docker-compose.dgx-spark.yml up -d
docker compose -f docker-compose.dgx-spark.yml ps
curl http://127.0.0.1:8010/health/ready
```

这个脚本不会迁移知识库、模型或索引。迁移完成后，下一步仍然是在 DGX Spark 现有工程里使用这些新增脚本继续做 Q&A/SFT 训练集生成、LoRA 微调、合并和离线切换。
