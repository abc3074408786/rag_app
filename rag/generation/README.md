# generation/ — 答案生成与引用追踪

将检索到的文档片段组织为上下文，调用 LLM 生成基于证据的回答，并追踪引用来源。

## 文件说明

| 文件 | 职责 |
|------|------|
| `pipeline.py` | 生成管线：构建 Prompt → 调用 LLM → 返回答案 |
| `prompts.py` | Prompt 模板管理，定义系统提示词和上下文组织格式 |
| `citation.py` | 引用追踪器：验证 `[1][2]` 标记与检索上下文的对应关系，生成参考文献列表（含文件路径和页码） |
| `evaluator.py` | 答案质量评估器，用于评价生成结果的相关性和准确性 |

## 工作流程

检索结果（RetrievalItem 列表）
  → prompts.py 构建带上下文的 Prompt
  → pipeline.py 调用 vLLM LLM 生成回答
  → citation.py 提取并验证引用标记
  → 返回 answer + references + retrievals

## 引用格式

答案中使用 `[编号]` 标记引用来源，参考文献列表格式：

[1] 项目A/产品手册.pdf (第 3 页)
[2] 技术规范.docx (第 1 页)
