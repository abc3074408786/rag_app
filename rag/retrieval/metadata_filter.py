# -*- coding: utf-8 -*-
"""
元数据过滤器

功能：在检索前/后对结果进行元数据维度过滤。
支持构建 ChromaDB where 条件子句用于检索前过滤，
以及对检索结果进行后过滤，确保返回结果满足元数据约束。
"""

from __future__ import annotations

import re
from typing import Any

from rag.schemas import RetrievalItem
from rag.utils.logger import get_logger


class MetadataFilter:
    """元数据过滤器

    提供两种过滤模式：
    1. 检索前过滤：构建 ChromaDB where 子句，在向量检索时直接过滤
    2. 检索后过滤：对已返回的检索结果按元数据条件进行二次筛选
    """

    def __init__(self) -> None:
        """初始化元数据过滤器。"""
        self.logger = get_logger(__name__)
        self.logger.info("元数据过滤器初始化完成")

    def build_where_clause(self, filters: dict[str, Any]) -> dict:
        """构建 ChromaDB where 过滤条件。

        将用户传入的过滤条件字典转换为 ChromaDB 兼容的 where 子句。
        支持的操作符：
        - 精确匹配：{"source": "file.pdf"} -> {"source": "file.pdf"}
        - $eq 等于：{"source": {"$eq": "file.pdf"}}
        - $ne 不等于：{"source": {"$ne": "file.pdf"}}
        - $in 包含于：{"source": {"$in": ["a.pdf", "b.pdf"]}}
        - $nin 不包含于：{"source": {"$nin": ["a.pdf", "b.pdf"]}}
        - 多条件组合：自动使用 $and 连接

        Args:
            filters: 过滤条件字典，键为元数据字段名，值为期望值或操作符字典。

        Returns:
            ChromaDB 兼容的 where 子句字典。

        Raises:
            ValueError: 当过滤条件格式不合法时抛出异常。
        """
        if not filters:
            return {}

        conditions = []

        for key, value in filters.items():
            if isinstance(value, dict):
                # 值为字典时，视为操作符表达式
                condition = self._parse_operator_condition(key, value)
            else:
                # 值为普通类型时，视为精确匹配
                condition = {key: value}
            conditions.append(condition)

        # 多个条件使用 $and 组合
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def filter_results(
        self,
        results: list[RetrievalItem],
        filters: dict[str, Any],
    ) -> list[RetrievalItem]:
        """对检索结果进行后过滤。

        遍历检索结果列表，逐条检查文档元数据是否满足过滤条件，
        只保留满足所有条件的结果。

        Args:
            results: 检索结果列表。
            filters: 过滤条件字典，键为元数据字段名，值为期望值或操作符字典。

        Returns:
            过滤后的检索结果列表。
        """
        if not filters or not results:
            return results

        self.logger.info("对 %d 条检索结果进行元数据后过滤，条件数: %d", len(results), len(filters))

        filtered = []
        for item in results:
            metadata = item.document.metadata
            # 检查是否满足所有过滤条件
            match = True
            for key, condition in filters.items():
                if not self._match_condition(metadata, key, condition):
                    match = False
                    break
            if match:
                filtered.append(item)

        self.logger.info("元数据过滤后保留 %d 条结果（过滤掉 %d 条）", len(filtered), len(results) - len(filtered))
        return filtered

    def _match_condition(self, metadata: dict, key: str, condition: Any) -> bool:
        """检查单条元数据是否满足指定条件。

        Args:
            metadata: 文档元数据字典。
            key: 要检查的元数据字段名。
            condition: 期望值或操作符字典。

        Returns:
            是否满足条件。
        """
        # 获取元数据中的实际值，字段不存在时返回 None
        actual_value = metadata.get(key)

        if isinstance(condition, dict):
            # 操作符表达式
            for operator, operand in condition.items():
                if not self._evaluate_operator(actual_value, operator, operand):
                    return False
            return True
        else:
            # 精确匹配
            return actual_value == condition

    @staticmethod
    def _evaluate_operator(actual_value: Any, operator: str, operand: Any) -> bool:
        """评估单个操作符表达式。

        Args:
            actual_value: 元数据中的实际值。
            operator: 操作符名称（$eq, $ne, $in, $nin, $gt, $gte, $lt, $lte, $contains, $regex）。
            operand: 操作符的右操作数。

        Returns:
            操作符表达式是否成立。
        """
        if operator == "$eq":
            # 等于
            return actual_value == operand
        elif operator == "$ne":
            # 不等于
            return actual_value != operand
        elif operator == "$in":
            # 包含于列表
            return actual_value in operand
        elif operator == "$nin":
            # 不包含于列表
            return actual_value not in operand
        elif operator == "$gt":
            # 大于
            if actual_value is None:
                return False
            return actual_value > operand
        elif operator == "$gte":
            # 大于等于
            if actual_value is None:
                return False
            return actual_value >= operand
        elif operator == "$lt":
            # 小于
            if actual_value is None:
                return False
            return actual_value < operand
        elif operator == "$lte":
            # 小于等于
            if actual_value is None:
                return False
            return actual_value <= operand
        elif operator == "$contains":
            # 字符串包含
            if actual_value is None:
                return False
            return str(operand) in str(actual_value)
        elif operator == "$regex":
            # 正则匹配
            if actual_value is None:
                return False
            return bool(re.search(str(operand), str(actual_value)))
        else:
            # 未知操作符，默认不匹配
            return False

    @staticmethod
    def _parse_operator_condition(key: str, value: dict) -> dict:
        """解析操作符条件为 ChromaDB where 子句格式。

        Args:
            key: 元数据字段名。
            value: 操作符字典，如 {"$eq": "xxx"} 或 {"$in": ["a", "b"]}。

        Returns:
            ChromaDB 兼容的条件字典。

        Raises:
            ValueError: 当操作符不被 ChromaDB 支持时抛出异常。
        """
        # ChromaDB 原生支持的操作符
        chromadb_operators = {"$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"}

        for operator, operand in value.items():
            if operator in chromadb_operators:
                return {key: {operator: operand}}
            else:
                raise ValueError(
                    f"ChromaDB where 子句不支持操作符 '{operator}'，"
                    f"支持的操作符: {chromadb_operators}"
                )

        return {key: value}
