"""多知识库管理模块。

提供知识库的创建、查询、更新、删除功能，以及多知识库索引和检索调度。
"""

from rag.knowledge_base.models import (
    BUILTIN_TEMPLATES,
    KBStatus,
    KBTemplate,
    KnowledgeBase,
)
from rag.knowledge_base.manager import KnowledgeBaseManager

__all__ = [
    "BUILTIN_TEMPLATES",
    "KBStatus",
    "KBTemplate",
    "KnowledgeBase",
    "KnowledgeBaseManager",
]
