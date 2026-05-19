"""知识库数据模型。

定义 KnowledgeBase 实体和序列化方法，支持 JSON 持久化。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

KBStatus = Literal["empty", "indexing", "ready", "error"]


# ---- 知识库模板预设 ----

@dataclass
class KBTemplate:
    """知识库参数模板。"""
    id: str
    name: str
    description: str = ""
    chunk_size: int = 1200
    chunk_overlap: int = 200
    vector_top_k: int = 20
    bm25_top_k: int = 20
    hybrid_top_k: int = 30
    final_top_k: int = 8
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KBTemplate":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})


BUILTIN_TEMPLATES: dict[str, KBTemplate] = {
    "general": KBTemplate(
        id="general", name="通用文档",
        description="适合大多数文档类型的默认参数",
        chunk_size=1200, chunk_overlap=200,
        vector_top_k=20, bm25_top_k=20, final_top_k=8,
    ),
    "tech_doc": KBTemplate(
        id="tech_doc", name="技术文档",
        description="大 chunk 保留完整代码块和技术上下文",
        chunk_size=2000, chunk_overlap=400,
        vector_top_k=15, bm25_top_k=15, final_top_k=6,
    ),
    "faq": KBTemplate(
        id="faq", name="FAQ / 问答对",
        description="小 chunk 适合短问答对，高召回",
        chunk_size=500, chunk_overlap=50,
        vector_top_k=30, bm25_top_k=30, final_top_k=10,
    ),
    "legal": KBTemplate(
        id="legal", name="法律/合规文档",
        description="中等 chunk，高精度检索",
        chunk_size=1000, chunk_overlap=150,
        vector_top_k=25, bm25_top_k=25, final_top_k=5,
        vector_weight=0.8, bm25_weight=1.0,
    ),
    "paper": KBTemplate(
        id="paper", name="论文 / 学术文献",
        description="按论文章节语义切分，保留摘要、方法、实验、结果等结构",
        chunk_size=1000, chunk_overlap=120,
        vector_top_k=25, bm25_top_k=25, final_top_k=8,
        vector_weight=1.0, bm25_weight=0.9,
    ),
}


@dataclass
class KnowledgeBase:
    """单个知识库的元数据描述。

    Attributes:
        id:              唯一标识符，同时用作 ChromaDB collection 名前缀
        name:            显示名称
        description:     可选描述
        source_dir:      数据源目录路径
        collection:      ChromaDB 集合名（自动派生: kb_{id}）
        bm25_path:       BM25 索引文件相对路径
        doc_count:       已索引的源文档（文件）数量
        chunk_count:     已索引的分块数量
        status:          当前状态
        created_at:      创建时间 ISO 格式
        updated_at:      最近一次索引完成时间
        allowed_api_keys: 绑定的 API Key 列表（空 = 不限制）
        retrieval_config: per-KB 检索参数覆盖
        chunking_config:  per-KB 分块参数覆盖
        template_id:     创建时使用的模板 ID
        dedup_enabled:   索引时是否启用跨库去重
        extra:           扩展字段（预留）
    """

    id: str
    name: str
    description: str = ""
    source_dir: str = ""
    collection: str = ""
    bm25_path: str = ""
    doc_count: int = 0
    chunk_count: int = 0
    status: KBStatus = "empty"
    created_at: str = ""
    updated_at: str = ""
    allowed_api_keys: list[str] = field(default_factory=list)
    retrieval_config: dict[str, Any] = field(default_factory=dict)
    chunking_config: dict[str, Any] = field(default_factory=dict)
    template_id: str = ""
    dedup_enabled: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.collection:
            self.collection = f"kb_{self.id}"
        if not self.bm25_path:
            self.bm25_path = f"storage/bm25/{self.id}.pkl"
        if not self.created_at:
            self.created_at = _now_iso()

    # ---- 序列化 ----

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnowledgeBase:
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
