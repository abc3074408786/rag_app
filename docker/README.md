# docker/ — Docker 辅助脚本

| 文件 | 说明 |
|------|------|
| `start-vllm-service.sh` | vLLM 容器入口脚本，根据参数（`llm` / `embed` / `rerank`）启动对应模型服务，自动配置模型路径、端口和运行参数 |

## 使用方式

在 `docker-compose.dgx-spark.yml` 中作为容器 entrypoint 调用：

```yaml
entrypoint: ["/bin/bash", "/opt/rag/docker/start-vllm-service.sh", "llm"]
# 或 "embed"、"rerank"
```

脚本通过环境变量读取模型路径和参数，无需硬编码。
