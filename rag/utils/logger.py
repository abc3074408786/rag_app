"""
日志工具模块。

统一项目日志格式与输出级别，提供全局复用的 logger 创建方法。
支持标准输出格式：时间 | 级别 | 模块名 | 信息。
"""

# 日志工具模块
# 统一项目日志格式与输出级别，提供全局复用的 logger 创建方法

from __future__ import annotations
import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    创建并配置统一格式的日志对象。

    避免重复添加处理器，标准格式：时间 | 级别 | 模块名 | 信息。

    Args:
        name: 日志记录器的名称，通常使用模块名（如 __name__）。

    Returns:
        logging.Logger: 配置好的日志记录器实例，已绑定控制台处理器和格式化器。
    """
    logger = logging.getLogger(name)

    # 如果已配置处理器，直接返回（避免重复日志）
    if logger.handlers:
        return logger

    # 输出到控制台
    handler = logging.StreamHandler(sys.stdout)

    # 日志格式定义
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    # 绑定处理器并设置日志级别
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 禁止向上传递日志，避免重复打印

    return logger
