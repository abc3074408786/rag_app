"""
生成模块（基于检索上下文回答）

本模块是 RAG 系统生成阶段的入口，统一导出以下核心组件：

- GenerationPipeline: 生成管道，基于检索上下文调用 LLM 生成答案
- CitationTracker:     引用追溯器，验证答案中引用标记的有效性
- CitationReport:      引用验证报告数据结构
- OutputEvaluator:     输出质量评估器，多维度评估生成答案质量
- EvaluationResult:    评估结果数据结构
- PromptManager:       提示词模板管理器，集中管理各领域 prompt 模板
"""


from rag.generation.pipeline import GenerationPipeline
from rag.generation.citation import CitationTracker, CitationReport
from rag.generation.evaluator import OutputEvaluator, EvaluationResult
from rag.generation.prompts import PromptManager
from rag.generation.context_compressor import ContextCompressor

__all__ = [
    "GenerationPipeline",
    "CitationTracker",
    "CitationReport",
    "OutputEvaluator",
    "EvaluationResult",
    "PromptManager",
    "ContextCompressor",
]
