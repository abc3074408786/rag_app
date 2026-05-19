"""RAG 命令行接口模块。

提供 RAG 系统的命令行工具入口，支持全量索引构建、增量索引更新
和基于检索增强的问答等操作。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rag import RagService, load_config
from rag.desensitization import (
    DesensitizationRequiredError,
    require_desensitized_source_enabled,
    validate_desensitized_source_dir,
)


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。

    定义四个子命令：
    - index: 全量索引构建
    - index-incremental: 增量索引更新
    - search: 仅执行检索
    - ask: 基于检索的问答

    Returns:
        配置好子命令和参数的 ArgumentParser 实例。
    """
    parser = argparse.ArgumentParser(description="RAG 命令行工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 全量索引构建子命令
    index_cmd = subparsers.add_parser("index", help="执行全量索引构建")
    index_cmd.add_argument("--source", required=True, help="知识库文档目录路径")
    index_cmd.add_argument(
        "--no-recreate",
        action="store_true",
        help="追加文档到现有 Chroma 集合，而非重建集合。",
    )

    # 增量索引更新子命令
    inc_cmd = subparsers.add_parser("index-incremental", help="执行增量索引更新")
    inc_cmd.add_argument("--source", required=True, help="知识库文档目录路径")

    # 检索子命令
    search_cmd = subparsers.add_parser("search", help="执行文档检索")
    search_cmd.add_argument("--query", required=True, help="检索查询文本")
    search_cmd.add_argument(
        "--strategy",
        choices=["hybrid", "vector", "bm25", "exact"],
        default="hybrid",
        help="检索策略，默认为 hybrid。",
    )
    search_cmd.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="返回结果数量，默认使用配置中的 final_top_k。",
    )
    search_cmd.add_argument(
        "--snippet-chars",
        type=int,
        default=500,
        help="每条结果显示的片段字符数。",
    )

    # 问答子命令
    ask_cmd = subparsers.add_parser("ask", help="执行基于检索增强的问答")
    ask_cmd.add_argument("--query", required=True, help="用户问题文本")
    ask_cmd.add_argument(
        "--show-context",
        action="store_true",
        help="在答案后显示检索到的上下文片段。",
    )

    return parser


def _run_index(source: str, no_recreate: bool) -> None:
    """执行全量索引构建。

    Args:
        source: 知识库文档目录路径。
        no_recreate: 是否不重建索引。为 True 时追加到现有集合，
            为 False 时删除已有集合重新创建。
    """
    _ensure_desensitized_source_allowed(source)
    service = RagService(load_config())
    stats = service.build_index(source_dir=source, recreate=not no_recreate)
    print("全量索引构建完成")
    print(f"- 扫描文件数: {stats.scanned_files}")
    print(f"- 跳过文件数: {stats.skipped_files}")
    print(f"- 解析单元数: {stats.parsed_units}")
    print(f"- 分块数: {stats.chunks}")


def _run_incremental(source: str) -> None:
    """执行增量索引更新。

    Args:
        source: 知识库文档目录路径。
    """
    _ensure_desensitized_source_allowed(source)
    service = RagService(load_config())
    stats = service.build_index_incremental(source_dir=source)
    print("增量索引更新完成")
    print(f"- 扫描文件数: {stats.scanned_files}")
    print(f"- 变更文件数: {stats.changed_files}")
    print(f"- 删除文件数: {stats.deleted_files}")
    print(f"- 解析单元数: {stats.parsed_units}")
    print(f"- 新增分块数: {stats.chunks_added}")
    print(f"- 分块总数: {stats.chunks_total}")


def _run_search(
    query: str,
    strategy: str,
    top_k: int | None,
    snippet_chars: int,
) -> None:
    """执行检索并打印命中的上下文片段。"""
    from rag.schemas import SearchRequest

    service = RagService(load_config())
    result = service.search(
        SearchRequest(
            query=query,
            strategy=strategy,
            top_k=top_k,
        )
    )

    print("检索结果")
    print(f"- 查询: {result.query}")
    print(f"- 策略: {result.strategy}")
    print(f"- 命中数: {len(result.retrievals)}")

    for idx, item in enumerate(result.retrievals, start=1):
        source = item.document.metadata.get("source", "unknown")
        page = item.document.metadata.get("page", "na")
        chunk_id = item.document.metadata.get("chunk_id", "na")
        snippet = item.document.page_content.strip()[: max(0, snippet_chars)]
        print(f"\n[{idx}] stage={item.stage} score={item.score:.4f}")
        print(f"source={source} page={page} chunk_id={chunk_id}")
        print(snippet)


def _run_ask(query: str, show_context: bool) -> None:
    """执行基于检索增强的问答。

    Args:
        query: 用户问题文本。
        show_context: 是否在答案后显示检索到的上下文文档。
    """
    service = RagService(load_config())
    result = service.ask(query)

    print("答案")
    print(result.answer)

    if result.references:
        print("\n参考来源")
        print(result.references)

    if show_context:
        print("\n检索到的上下文")
        for idx, item in enumerate(result.retrievals, start=1):
            source = item.document.metadata.get("source", "unknown")
            page = item.document.metadata.get("page", "na")
            print(f"[{idx}] stage={item.stage} score={item.score:.4f} source={source} page={page}")
            print(item.document.page_content[:500])
            print("-" * 60)


def _ensure_desensitized_source_allowed(source: str) -> None:
    if not require_desensitized_source_enabled(default=False):
        return
    try:
        validate_desensitized_source_dir(Path(source))
    except DesensitizationRequiredError as exc:
        raise SystemExit(str(exc)) from exc


def main() -> None:
    """CLI 主入口函数。

    解析命令行参数，根据子命令分发到对应的处理函数。
    """
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "index":
        _run_index(source=args.source, no_recreate=args.no_recreate)
    elif args.command == "index-incremental":
        _run_incremental(source=args.source)
    elif args.command == "search":
        _run_search(
            query=args.query,
            strategy=args.strategy,
            top_k=args.top_k,
            snippet_chars=args.snippet_chars,
        )
    elif args.command == "ask":
        _run_ask(query=args.query, show_context=args.show_context)


if __name__ == "__main__":
    main()
