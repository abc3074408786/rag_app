# ingestion/ — 文档解析与分块

将原始文档转换为标准化的文本 chunk，供索引阶段使用。

## 文件说明

| 文件 | 职责 |
|------|------|
| `parser.py` | **MultiFormatParser** — 多格式文档解析器 |
| `chunker.py` | 文本分块策略，按 `chunk_size` / `chunk_overlap` 切分 |
| `metadata_extractor.py` | 文档元数据提取（文件大小、修改时间等） |

## 支持的文档格式

| 类型 | 格式 | 解析方式 |
|------|------|----------|
| 纯文本 | `.txt`, `.md`, `.html` | 直接读取 |
| 结构化数据 | `.json`, `.jsonl`, `.csv` | 提取 content 字段 / 转 Markdown 表格 |
| 办公文档 | `.docx`, `.doc`, `.pptx`, `.xlsx`, `.xls` | python-docx / python-pptx / pandas / LibreOffice 转换 |
| PDF | `.pdf` | pdfplumber（文本 + 表格）+ pypdf 回退 |
| 图片 | `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff` | Tesseract OCR（中英文） |

## 多模态特性

- **OCR**：PDF 扫描件（页面文本 < 40 字符自动触发）和纯图片均支持 Tesseract 中英文识别
- **VL 图片保存**：PDF 每页可渲染为 PNG，路径写入 metadata 的 `vl_image_path`，供视觉语言模型使用
- **表格保留**：表格内容转为 Markdown 格式，保留结构信息

## 优先级逻辑

若数据目录下存在 `cleaned_dataset.jsonl`，解析器会**只读取该文件**，跳过目录中的其他文件，避免清洗结果与原始文档重复入库。
