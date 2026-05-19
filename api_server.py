"""FastAPI 应用程序入口模块。

提供 RAG 服务的 HTTP API 服务器启动入口，
通过 Uvicorn 运行 FastAPI 应用实例。
"""

from __future__ import annotations

import uvicorn

from rag.api.main import app
from rag.api.settings import load_api_settings


def main() -> None:
    """启动 API 服务器，使用 Uvicorn 运行 FastAPI 应用。

    从配置中加载主机地址和端口号，然后启动 Uvicorn ASGI 服务器。
    """
    settings = load_api_settings()  # 加载 API 服务器配置（host、port 等）
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
