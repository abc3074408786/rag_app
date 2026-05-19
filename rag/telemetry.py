"""遥测禁用模块。

提供 ChromaDB 产品遥测的空操作实现，用于禁用 ChromaDB
内置的产品遥测数据收集功能，保护用户隐私。
"""

from __future__ import annotations

from chromadb.config import System
from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class NoOpProductTelemetry(ProductTelemetryClient):
    """ChromaDB 产品遥测空操作客户端。

    继承 ChromaDB 的 ProductTelemetryClient，将所有遥测事件
    丢弃不做任何处理，从而禁用 ChromaDB 的产品遥测功能。
    """

    def __init__(self, system: System) -> None:
        """初始化空操作遥测客户端。

        Args:
            system: ChromaDB 系统配置对象。
        """
        super().__init__(system)

    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        """捕获遥测事件（空操作，不做任何处理）。

        Args:
            event: ChromaDB 产品遥测事件对象，将被忽略。
        """
        return None
