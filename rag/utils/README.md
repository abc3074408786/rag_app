# utils/ — 通用工具

跨模块复用的工具函数和基础设施。

## 文件说明

| 文件 | 职责 |
|------|------|
| `logger.py` | 统一日志配置，提供 `get_logger()` 工厂函数 |
| `text.py` | 文本处理工具集：空白符归一化、安全文件读取、表格转 Markdown、chunk ID 生成、中文分词等 |

## 主要工具函数

- `normalize_whitespace(text)` — 合并多余空白符
- `safe_read_text(path)` — 自动检测编码读取文本文件
- `table_to_markdown(rows)` — 二维列表转 Markdown 表格
- `get_logger(name)` — 获取带统一格式的 logger 实例
