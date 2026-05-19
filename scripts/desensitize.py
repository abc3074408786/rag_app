#!/usr/bin/env python3
"""文档脱敏工具：上传到在线 RAG 前，先把敏感信息替换掉。

支持三种模式：
  1. 规则脱敏（默认）：用正则匹配 + 替换，速度快
  2. NER 脱敏（推荐）：用 NER 模型识别人名/机构/地址，离线运行
  3. LLM 脱敏：让大模型识别并替换敏感信息，最智能但需要网络

安装 NER 依赖（二选一）：
  # 方案 A: SpaCy（轻量）
  pip install spacy
  python -m spacy download zh_core_web_trf    # 最准，需 GPU（~400MB）
  python -m spacy download zh_core_web_sm     # 轻量版，CPU 即可（~50MB）

  # 方案 B: HanLP（中文最强）
  pip install hanlp

用法：
  # 规则脱敏（最快，但人名/公司名可能漏）
  python scripts/desensitize.py --input docs/ --output docs_clean/

  # NER + 规则（推荐，离线，识别率高）
  python scripts/desensitize.py --input docs/ --output docs_clean/ --use-ner

  # NER + 规则 + 自定义敏感词表
  python scripts/desensitize.py --input docs/ --output docs_clean/ --use-ner --sensitive-words words.txt

  # LLM 脱敏（需要在线大模型）
  python scripts/desensitize.py --input docs/ --output docs_clean/ --use-llm \
    --llm-base-url https://api.openai.com/v1 --llm-model gpt-4o-mini --llm-api-key sk-xxx \
    --allow-remote-llm
  注意：默认只允许本地/内网 LLM 地址；公网地址必须显式加 --allow-remote-llm。

脱敏规则：
  第1层 正则:  手机号、身份证、银行卡、邮箱（格式固定的）
  第2层 NER:   人名、机构名、地址（需要语义理解的）
  第3层 词表:  你自己维护的敏感词（客户名、项目名等）

JSONL 格式支持：
  当输入为 .jsonl 文件时，默认递归脱敏所有文本字段；像 image_paths 这类结构字段可通过参数保留原样。
  用法：
    python scripts/desensitize.py --input data.jsonl --output data_clean.jsonl --jsonl
    python scripts/desensitize.py --input data.jsonl --output data_clean.jsonl --jsonl --content-field text

输出目录会写入 .rag_desensitized 标记；索引入口默认要求该标记存在。
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.desensitization import write_desensitized_marker


# ============================================================
# NER 脱敏（SpaCy / HanLP）
# ============================================================

class NERDesensitizer:
    """基于 NER 模型的脱敏器：识别人名、机构、地址等实体。"""

    def __init__(self, backend: str = "auto"):
        """
        backend: "spacy", "hanlp", 或 "auto"（自动检测可用的）
        """
        self._backend = backend
        self._nlp = None
        self._hanlp_ner = None
        self._counters: dict[str, int] = {}
        self._mapping: dict[str, str] = {}
        self._init_backend()

    def _init_backend(self):
        """初始化 NER 后端。"""
        if self._backend in ("spacy", "auto"):
            try:
                import spacy
                # 尝试加载中文模型（从大到小）
                for model_name in ["zh_core_web_trf", "zh_core_web_lg", "zh_core_web_md", "zh_core_web_sm"]:
                    try:
                        self._nlp = spacy.load(model_name)
                        self._backend = "spacy"
                        print(f"  NER 后端: SpaCy ({model_name})")
                        return
                    except OSError:
                        continue
                if self._backend == "spacy":
                    raise ImportError("未找到中文 SpaCy 模型，请运行: python -m spacy download zh_core_web_sm")
            except ImportError:
                if self._backend == "spacy":
                    raise

        if self._backend in ("hanlp", "auto"):
            try:
                import hanlp
                self._hanlp_ner = hanlp.load(hanlp.pretrained.ner.MSRA_NER_ELECTRA_SMALL_ZH)
                self._backend = "hanlp"
                print("  NER 后端: HanLP")
                return
            except ImportError:
                if self._backend == "hanlp":
                    raise

        if self._nlp is None and self._hanlp_ner is None:
            raise ImportError(
                "未找到 NER 后端，请安装:\n"
                "  pip install spacy && python -m spacy download zh_core_web_sm\n"
                "  或: pip install hanlp"
            )

    def _get_placeholder(self, category: str, original: str) -> str:
        if original in self._mapping:
            return self._mapping[original]
        self._counters.setdefault(category, 0)
        self._counters[category] += 1
        placeholder = f"[{category}_{self._counters[category]:03d}]"
        self._mapping[original] = placeholder
        return placeholder

    def _extract_entities_spacy(self, text: str) -> list[tuple[str, str, int, int]]:
        """SpaCy NER：返回 [(实体文本, 类型, 起始, 结束)]。"""
        doc = self._nlp(text)
        entities = []
        for ent in doc.ents:
            entities.append((ent.text, ent.label_, ent.start_char, ent.end_char))
        return entities

    def _extract_entities_hanlp(self, text: str) -> list[tuple[str, str, int, int]]:
        """HanLP NER：返回 [(实体文本, 类型, 起始, 结束)]。"""
        # HanLP 需要分句
        sentences = re.split(r'[。！？\n]+', text)
        entities = []
        offset = 0
        for sent in sentences:
            if not sent.strip():
                offset += len(sent) + 1
                continue
            results = self._hanlp_ner([list(sent)])
            if results and results[0]:
                for entity_text, entity_type, start, end in results[0]:
                    entities.append((entity_text, entity_type, offset + start, offset + end))
            offset += len(sent) + 1
        return entities

    # NER 标签 → 脱敏类别 的映射
    _LABEL_MAP = {
        # SpaCy 标签
        "PERSON": "姓名", "PER": "姓名",
        "ORG": "机构", "ORGANIZATION": "机构",
        "GPE": "地名", "LOC": "地名", "LOCATION": "地名",
        "FAC": "地址",
        # HanLP 标签
        "nr": "姓名", "ns": "地名", "nt": "机构",
    }

    def extract_and_replace(self, text: str) -> str:
        """用 NER 识别实体并替换。"""
        if self._backend == "spacy":
            entities = self._extract_entities_spacy(text)
        else:
            entities = self._extract_entities_hanlp(text)

        # 按位置从后往前替换（避免位移问题）
        entities.sort(key=lambda x: x[2], reverse=True)

        for ent_text, ent_label, start, end in entities:
            category = self._LABEL_MAP.get(ent_label)
            if not category:
                continue
            # 跳过太短的实体（单字通常是误识别）
            if len(ent_text) < 2:
                continue
            placeholder = self._get_placeholder(category, ent_text)
            text = text[:start] + placeholder + text[end:]

        return text

    def get_mapping(self) -> dict[str, str]:
        return dict(self._mapping)


# ============================================================
# 敏感词表脱敏
# ============================================================

class DictDesensitizer:
    """基于自定义词表的脱敏器。"""

    def __init__(self, words_file: str):
        self._words: list[str] = []
        self._counters: dict[str, int] = {}
        self._mapping: dict[str, str] = {}
        self._load(words_file)

    def _load(self, path: str):
        p = Path(path)
        if not p.exists():
            print(f"  ⚠ 敏感词表不存在: {path}")
            return
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        # 格式: 每行一个词，或 "词<TAB>类别"
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            word = parts[0].strip()
            if word:
                self._words.append(word)
        # 按长度降序排（先匹配长词）
        self._words.sort(key=len, reverse=True)
        print(f"  敏感词表: {len(self._words)} 个词")

    def _get_placeholder(self, original: str) -> str:
        if original in self._mapping:
            return self._mapping[original]
        self._counters.setdefault("敏感词", 0)
        self._counters["敏感词"] += 1
        placeholder = f"[敏感词_{self._counters['敏感词']:03d}]"
        self._mapping[original] = placeholder
        return placeholder

    def desensitize(self, text: str) -> str:
        for word in self._words:
            if word in text:
                placeholder = self._get_placeholder(word)
                text = text.replace(word, placeholder)
        return text

    def get_mapping(self) -> dict[str, str]:
        return dict(self._mapping)


# ============================================================
# 规则脱敏
# ============================================================

class RuleDesensitizer:
    """基于正则的规则脱敏器。"""

    def __init__(self):
        self._counters: dict[str, int] = {}
        self._mapping: dict[str, str] = {}  # 原文 → 替换值，保证同一实体一致替换

    def _get_placeholder(self, category: str, original: str) -> str:
        """为同一个原始值返回相同的占位符。"""
        if original in self._mapping:
            return self._mapping[original]
        self._counters.setdefault(category, 0)
        self._counters[category] += 1
        placeholder = f"[{category}_{self._counters[category]:03d}]"
        self._mapping[original] = placeholder
        return placeholder

    @staticmethod
    def _mask_id_card(match: re.Match) -> str:
        value = match.group(0)
        return f"{value[:3]}{'*' * 11}{value[-4:]}"

    @staticmethod
    def _mask_bank_card(match: re.Match) -> str:
        value = match.group(0)
        digits = re.sub(r"\D", "", value)
        if not 16 <= len(digits) <= 19:
            return value
        return f"{digits[:4]}{'*' * (len(digits) - 8)}{digits[-4:]}"

    @staticmethod
    def _mask_mobile(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if digits.startswith("86") and len(digits) == 13:
            digits = digits[2:]
        return f"{digits[:3]}****{digits[-4:]}"

    @staticmethod
    def _mask_landline(match: re.Match) -> str:
        value = match.group(0)
        digits = re.sub(r"\D", "", value)
        if len(digits) < 10:
            return value
        area_len = 3 if digits[:3] in {"010", "020", "021", "022", "023", "024", "025", "027", "028", "029"} else 4
        area = digits[:area_len]
        return f"{area}-****{digits[-4:]}"

    def desensitize(self, text: str) -> str:
        """对文本做规则脱敏。"""
        # API Key / token / password values.
        text = re.sub(
            r"(?i)\b((?:api[_-]?key|access[_-]?key|secret|token|password|passwd|pwd|私钥|密钥|密码)\s*[:=]\s*)([A-Za-z0-9_./+=\-]{8,})",
            lambda m: f"{m.group(1)}{self._get_placeholder('密钥', m.group(2))}",
            text,
        )
        text = re.sub(
            r"\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b",
            lambda m: self._get_placeholder("密钥", m.group(0)),
            text,
        )

        # 邮箱: zhang.san+test@company.com → z***@company.com
        text = re.sub(
            r"(?<![A-Za-z0-9.!#$%&'*+/=?^_`{|}~-])([A-Za-z0-9.!#$%&'*+/=?^_`{|}~-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]*@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})",
            lambda m: f"{m.group(1)}***@{m.group(2)}",
            text,
        )

        # 身份证: 18位 → 前3后4，带出生日期和校验位约束，降低误伤长数字。
        text = re.sub(
            r"(?<![A-Za-z0-9])[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[0-9Xx](?![A-Za-z0-9])",
            self._mask_id_card,
            text,
        )

        # 统一社会信用代码: 18 位大写字母/数字（排除 I/O/S/V/Z）
        text = re.sub(
            r"(?<![A-Za-z0-9])([0-9A-HJ-NPQRTUWXY]{2})[0-9A-HJ-NPQRTUWXY]{14}([0-9A-HJ-NPQRTUWXY]{2})(?![A-Za-z0-9])",
            lambda m: f"{m.group(1)}{'*' * 14}{m.group(2)}",
            text,
            flags=re.IGNORECASE,
        )

        # 银行卡: 16-19位数字，可带空格或短横线 → 前4后4
        text = re.sub(
            r"(?<![A-Za-z0-9])\d{4}(?:[ -]?\d{4}){3}(?:[ -]?\d{1,3})?(?![A-Za-z0-9])",
            self._mask_bank_card,
            text,
        )

        # 手机号: 13812345678 / +86 138 1234 5678 → 138****5678
        text = re.sub(
            r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d[-\s]?\d{4}[-\s]?\d{4}(?!\d)",
            self._mask_mobile,
            text,
        )

        # 固定电话: 021-12345678 → 021-****5678
        text = re.sub(
            r"(?<!\d)0\d{2,3}[-\s]?\d{7,8}(?!\d)",
            self._mask_landline,
            text,
        )

        # 金额: ¥123,456.78 / 123万元 / 500 元 → [金额_N]
        text = re.sub(
            r'[¥￥$]\s*[\d,]+(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?\s*(?:万|亿|千|百|十)?\s*(?:元|块)(?:钱)?',
            lambda m: self._get_placeholder("金额", m.group(0)),
            text,
        )

        # 中文姓名（2-4个汉字，前面有"姓名""联系人""负责人"等提示词）
        text = re.sub(
            r'((?:姓名|联系人|负责人|经办人|签字|审批人|申请人|客户经理|法人|法定代表人)[：:\s]+)([\u4e00-\u9fff]{2,4})',
            lambda m: f"{m.group(1)}{self._get_placeholder('姓名', m.group(2))}",
            text,
        )

        # 公司/机构名
        text = re.sub(
            r'[\u4e00-\u9fffA-Za-z0-9（）()·]{2,40}(?:有限责任公司|股份有限公司|集团有限公司|有限公司|研究院|医院|学校|银行|证券|保险|基金|集团|科技|技术|生物|农业|食品|中心)',
            lambda m: self._get_placeholder("公司", m.group(0)),
            text,
        )
        text = re.sub(
            r'\b[A-Z][A-Za-z0-9&.,\- ]{1,60}\s+(?:Inc\.?|Ltd\.?|LLC|Corp\.?|Corporation|Company|Co\.)\b',
            lambda m: self._get_placeholder("公司", m.group(0)),
            text,
        )

        # 详细地址：覆盖省市区、直辖市、街道门牌等常见写法。
        text = re.sub(
            r'(?:[\u4e00-\u9fff]{2,7}(?:省|自治区))?[\u4e00-\u9fff]{2,7}市[\u4e00-\u9fff]{2,10}(?:区|县|镇|旗)[\u4e00-\u9fffA-Za-z0-9]{1,30}(?:大道|大街|路|街|巷|道|弄|村)[\u4e00-\u9fffA-Za-z0-9\-]*(?:号|室|楼|栋|单元)?',
            lambda m: self._get_placeholder("地址", m.group(0)),
            text,
        )

        # IPv4 和车牌号。
        text = re.sub(
            r'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b',
            lambda m: self._get_placeholder("IP", m.group(0)),
            text,
        )
        text = re.sub(
            r'(?<![\u4e00-\u9fffA-Za-z0-9])[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{5,6}(?![\u4e00-\u9fffA-Za-z0-9])',
            lambda m: self._get_placeholder("车牌", m.group(0)),
            text,
        )

        return text

    def get_mapping(self) -> dict[str, str]:
        """返回脱敏映射表（原文 → 替换值），方便还原。"""
        return dict(self._mapping)


# ============================================================
# LLM 脱敏
# ============================================================

DESENSITIZE_PROMPT = """请对以下文本进行脱敏处理：
1. 将所有人名替换为 [姓名_N]
2. 将所有公司/机构名替换为 [公司_N]
3. 将所有手机号替换为 138****XXXX 格式
4. 将所有身份证号替换为 前3后4 格式
5. 将所有具体金额替换为 [金额_N]
6. 将所有详细地址替换为 [地址_N]
7. 保留日期、技术术语、产品名称不变
8. 同一个实体在全文中用相同的编号

只输出脱敏后的文本，不要解释。

原文：
{text}"""


def _is_private_or_local_url(base_url: str) -> bool:
    """Return True for local, private-network, or Docker-style single-label hosts."""
    parsed = urlparse(base_url)
    host = parsed.hostname
    if not host:
        return False

    lowered = host.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"}:
        return True
    if "." not in lowered:
        return True
    if lowered.endswith((".local", ".lan", ".internal")):
        return True

    try:
        ip = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def llm_desensitize(
    text: str,
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_chars: int = 3000,
    allow_remote: bool = False,
) -> str:
    """用 LLM 做语义脱敏。"""
    if not allow_remote and not _is_private_or_local_url(base_url):
        raise ValueError(
            "LLM 脱敏默认禁止向公网地址发送原文。"
            "请改用本地/内网模型，或确认风险后添加 --allow-remote-llm。"
        )

    # 文本太长时分段处理
    if len(text) > max_chars:
        chunks = [text[i:i+max_chars] for i in range(0, len(text), max_chars)]
        results = []
        for chunk in chunks:
            results.append(
                llm_desensitize(
                    chunk,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    max_chars=max_chars,
                    allow_remote=allow_remote,
                )
            )
        return "".join(results)

    prompt = DESENSITIZE_PROMPT.format(text=text)
    root = base_url.rstrip("/")
    endpoint = f"{root}/chat/completions" if root.endswith("/v1") else f"{root}/v1/chat/completions"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    return data["choices"][0]["message"]["content"]


# ============================================================
# 文件处理
# ============================================================

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".log", ".rst"}
DEFAULT_JSONL_PRESERVE_FIELDS = {"image_paths"}


def _parse_field_names(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def _count_char_changes(original: str, cleaned: str) -> int:
    shared = sum(1 for a, b in zip(original, cleaned) if a != b)
    return shared + abs(len(original) - len(cleaned))


def _desensitize_json_value(
    value: Any,
    rule_desensitizer: RuleDesensitizer,
    *,
    preserve_fields: set[str],
    current_key: str | None = None,
    ner_desensitizer: NERDesensitizer | None = None,
    dict_desensitizer: DictDesensitizer | None = None,
    use_llm: bool = False,
    llm_kwargs: dict | None = None,
) -> Any:
    if current_key and current_key in preserve_fields:
        return value

    if isinstance(value, str):
        return _desensitize_text(
            value,
            rule_desensitizer,
            ner_desensitizer=ner_desensitizer,
            dict_desensitizer=dict_desensitizer,
            use_llm=use_llm,
            llm_kwargs=llm_kwargs,
        )

    if isinstance(value, list):
        return [
            _desensitize_json_value(
                item,
                rule_desensitizer,
                preserve_fields=preserve_fields,
                current_key=current_key,
                ner_desensitizer=ner_desensitizer,
                dict_desensitizer=dict_desensitizer,
                use_llm=use_llm,
                llm_kwargs=llm_kwargs,
            )
            for item in value
        ]

    if isinstance(value, dict):
        return {
            key: _desensitize_json_value(
                item,
                rule_desensitizer,
                preserve_fields=preserve_fields,
                current_key=key,
                ner_desensitizer=ner_desensitizer,
                dict_desensitizer=dict_desensitizer,
                use_llm=use_llm,
                llm_kwargs=llm_kwargs,
            )
            for key, item in value.items()
        }

    return value


def _desensitize_text(
    text: str,
    rule_desensitizer: RuleDesensitizer,
    *,
    ner_desensitizer: NERDesensitizer | None = None,
    dict_desensitizer: DictDesensitizer | None = None,
    use_llm: bool = False,
    llm_kwargs: dict | None = None,
) -> str:
    """对文本做脱敏处理，返回脱敏后的文本。"""
    if use_llm and llm_kwargs:
        return llm_desensitize(text, **llm_kwargs)
    cleaned = text
    # 第1层：自定义词表
    if dict_desensitizer:
        cleaned = dict_desensitizer.desensitize(cleaned)
    # 第2层：NER 模型
    if ner_desensitizer:
        cleaned = ner_desensitizer.extract_and_replace(cleaned)
    # 第3层：正则规则
    cleaned = rule_desensitizer.desensitize(cleaned)
    return cleaned


def process_jsonl(
    input_path: Path,
    output_path: Path,
    rule_desensitizer: RuleDesensitizer,
    *,
    content_field: str = "content",
    preserve_fields: set[str] | None = None,
    ner_desensitizer: NERDesensitizer | None = None,
    dict_desensitizer: DictDesensitizer | None = None,
    use_llm: bool = False,
    llm_kwargs: dict | None = None,
) -> dict[str, Any]:
    """处理 JSONL 文件：默认递归脱敏所有文本字段，可按字段名保留结构字段。

    JSONL 每行格式：
      {"id": "...", "source": "...", "content": "md内容", ...}
    """
    preserve_fields = set(DEFAULT_JSONL_PRESERVE_FIELDS if preserve_fields is None else preserve_fields)
    lines = input_path.read_text(encoding="utf-8", errors="replace").splitlines()
    total_lines = 0
    changed_lines = 0
    total_changes = 0

    out_lines: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            out_lines.append(line)
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue

        if not isinstance(record, dict):
            out_lines.append(json.dumps(record, ensure_ascii=False))
            continue

        total_lines += 1
        cleaned_record = _desensitize_json_value(
            record,
            rule_desensitizer,
            preserve_fields=preserve_fields,
            ner_desensitizer=ner_desensitizer,
            dict_desensitizer=dict_desensitizer,
            use_llm=use_llm,
            llm_kwargs=llm_kwargs,
        )

        if cleaned_record != record:
            changed_lines += 1
            changes = _count_char_changes(
                json.dumps(record, ensure_ascii=False, sort_keys=True),
                json.dumps(cleaned_record, ensure_ascii=False, sort_keys=True),
            )
            total_changes += changes
            record = cleaned_record

        out_lines.append(json.dumps(record, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    return {
        "file": str(input_path.name),
        "total_records": total_lines,
        "changed_records": changed_lines,
        "total_char_changes": total_changes,
    }


def process_file(
    input_path: Path,
    output_path: Path,
    rule_desensitizer: RuleDesensitizer,
    *,
    ner_desensitizer: NERDesensitizer | None = None,
    dict_desensitizer: DictDesensitizer | None = None,
    use_llm: bool = False,
    llm_kwargs: dict | None = None,
) -> dict[str, Any]:
    """处理单个文件，返回统计信息。

    处理顺序：
      1. 自定义词表（精确匹配）
      2. NER 模型（人名/机构/地址）
      3. 正则规则（手机/证件/金额）
      4. 或 LLM（替代以上所有）
    """
    text = input_path.read_text(encoding="utf-8", errors="replace")
    original_len = len(text)

    cleaned = _desensitize_text(
        text, rule_desensitizer,
        ner_desensitizer=ner_desensitizer,
        dict_desensitizer=dict_desensitizer,
        use_llm=use_llm,
        llm_kwargs=llm_kwargs,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned, encoding="utf-8")

    changes = sum(1 for a, b in zip(text, cleaned) if a != b)
    return {
        "file": str(input_path.name),
        "original_chars": original_len,
        "changes": changes,
        "change_rate": round(changes / max(original_len, 1) * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="文档脱敏工具（规则 + NER + 词表）")
    parser.add_argument("--input", required=True, help="输入文件或目录")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--use-ner", action="store_true", help="启用 NER 模型识别人名/机构/地址")
    parser.add_argument("--ner-backend", default="auto", choices=["auto", "spacy", "hanlp"], help="NER 后端")
    parser.add_argument("--sensitive-words", default="", help="自定义敏感词表文件（每行一个词）")
    parser.add_argument("--use-llm", action="store_true", help="使用 LLM 脱敏（最智能，需要在线API）")
    parser.add_argument("--llm-base-url", default="", help="LLM API 地址")
    parser.add_argument("--llm-model", default="", help="模型名")
    parser.add_argument("--llm-api-key", default="", help="API Key")
    parser.add_argument("--allow-remote-llm", action="store_true", help="允许把原文发送到公网 LLM API（默认禁止）")
    parser.add_argument("--extensions", default=".txt,.md,.csv,.json,.jsonl", help="处理的文件扩展名")
    parser.add_argument("--jsonl", action="store_true", help="输入为 JSONL 格式，默认递归脱敏所有文本字段")
    parser.add_argument("--content-field", default="content", help="JSONL 中需要脱敏的主内容字段名（默认 content）")
    parser.add_argument("--jsonl-preserve-fields", default="image_paths", help="JSONL 中不做脱敏的字段名，多个用逗号分隔")
    parser.add_argument("--save-mapping", default="", help="保存脱敏映射表（JSON）")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    extensions = set(args.extensions.split(","))

    if not input_path.exists():
        print(f"❌ 输入路径不存在: {input_path}")
        return 1

    # 收集文件
    skipped_jsonl_files: list[Path] = []
    if input_path.is_file():
        files = [input_path]
    else:
        candidate_files = [f for f in input_path.rglob("*") if f.suffix in extensions and f.is_file()]
        skipped_jsonl_files = [f for f in candidate_files if f.suffix == ".jsonl"]
        files = [f for f in candidate_files if f.suffix != ".jsonl"]

    if not files:
        print(f"❌ 没有找到匹配的文件（扩展名: {extensions}）")
        if skipped_jsonl_files:
            print(f"  已跳过目录中的 JSONL 文件: {len(skipped_jsonl_files)}")
        return 1

    mode_desc = "LLM 脱敏" if args.use_llm else ("NER + 规则" if args.use_ner else "纯规则")
    print(f"文档脱敏")
    print(f"  输入: {input_path}")
    print(f"  输出: {output_dir}")
    print(f"  文件数: {len(files)}")
    if skipped_jsonl_files:
        print(f"  跳过 JSONL: {len(skipped_jsonl_files)}")
    print(f"  模式: {mode_desc}")
    print()

    rule_desensitizer = RuleDesensitizer()
    ner_desensitizer = None
    dict_desensitizer = None
    llm_kwargs = None
    jsonl_preserve_fields = _parse_field_names(args.jsonl_preserve_fields)

    if args.use_ner and not args.use_llm:
        try:
            ner_desensitizer = NERDesensitizer(backend=args.ner_backend)
        except ImportError as e:
            print(f"❌ {e}")
            return 1

    if args.sensitive_words:
        dict_desensitizer = DictDesensitizer(args.sensitive_words)

    if args.use_llm:
        if not args.llm_base_url or not args.llm_model:
            print("❌ LLM 模式需要 --llm-base-url 和 --llm-model")
            return 1
        llm_kwargs = {
            "base_url": args.llm_base_url,
            "model": args.llm_model,
            "api_key": args.llm_api_key,
            "allow_remote": args.allow_remote_llm,
        }

    stats = []
    failed_files: list[str] = []
    for f in files:
        rel_path = f.relative_to(input_path) if input_path.is_dir() else Path(f.name)
        out_path = output_dir / rel_path
        print(f"  处理: {rel_path}...", end=" ", flush=True)
        try:
            if args.jsonl or f.suffix == ".jsonl":
                info = process_jsonl(
                    f, out_path, rule_desensitizer,
                    content_field=args.content_field,
                    preserve_fields=jsonl_preserve_fields,
                    ner_desensitizer=ner_desensitizer,
                    dict_desensitizer=dict_desensitizer,
                    use_llm=args.use_llm,
                    llm_kwargs=llm_kwargs,
                )
                stats.append(info)
                print(f"✓ {info['changed_records']}/{info['total_records']} 条记录被脱敏")
            else:
                info = process_file(
                    f, out_path, rule_desensitizer,
                    ner_desensitizer=ner_desensitizer,
                    dict_desensitizer=dict_desensitizer,
                    use_llm=args.use_llm,
                    llm_kwargs=llm_kwargs,
                )
                stats.append(info)
                print(f"✓ 改动 {info['change_rate']}%")
        except Exception as exc:
            print(f"✗ {exc}")
            failed_files.append(f"{rel_path}: {exc}")

    if failed_files:
        print("\n  ❌ 部分文件脱敏失败，输出目录不会写入脱敏标记：")
        for item in failed_files:
            print(f"  - {item}")
        return 1

    # 合并所有映射表
    if args.save_mapping and not args.use_llm:
        all_mappings: dict[str, str] = {}
        all_mappings.update(rule_desensitizer.get_mapping())
        if ner_desensitizer:
            all_mappings.update(ner_desensitizer.get_mapping())
        if dict_desensitizer:
            all_mappings.update(dict_desensitizer.get_mapping())
        Path(args.save_mapping).write_text(
            json.dumps(all_mappings, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n  映射表已保存: {args.save_mapping}（共 {len(all_mappings)} 条）")

    has_jsonl_input = args.jsonl or any(f.suffix == ".jsonl" for f in files)
    marker = write_desensitized_marker(
        output_dir,
        mode=mode_desc,
        content_field=args.content_field,
        files_processed=len(stats),
        jsonl_content_only=False,
        jsonl_preserve_fields=sorted(jsonl_preserve_fields) if has_jsonl_input else [],
    )
    print(f"\n  脱敏标记已写入: {marker}")
    print(f"\n  完成! 脱敏文件在: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
