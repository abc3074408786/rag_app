#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ChromaDB 数据查看脚本。

用于调试时直接连接 ChromaDB 本地持久化目录，查看集合、文档内容和元数据。

用法：
    # 查看所有集合
    python scripts/chroma_inspect.py

    # 查看指定集合的文档（默认前 10 条）
    python scripts/chroma_inspect.py --collection breeding_knowledge

    # 分页查看
    python scripts/chroma_inspect.py --collection breeding_knowledge --limit 20 --offset 40

    # 按来源过滤
    python scripts/chroma_inspect.py --collection breeding_knowledge --source "报告.pdf"

    # 显示完整内容（默认截取前 500 字符）
    python scripts/chroma_inspect.py --collection breeding_knowledge --full

    # 统计各来源的文档数量
    python scripts/chroma_inspect.py --collection breeding_knowledge --stats

    # 指定 ChromaDB 目录（Docker 环境下可能需要）
    python scripts/chroma_inspect.py --chroma-dir /storage/chroma
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path


def get_client(chroma_dir: str):
    import chromadb
    return chromadb.PersistentClient(path=chroma_dir)


def cmd_list_collections(client) -> None:
    collections = client.list_collections()
    if not collections:
        print("没有找到任何集合。")
        return
    print(f"共 {len(collections)} 个集合：\n")
    for col in collections:
        # 兼容不同版本：旧版返回 Collection 对象，新版返回字符串
        if isinstance(col, str):
            name = col
            count = client.get_collection(col).count()
        else:
            name = col.name
            count = col.count()
        print(f"  - {name}  ({count} 条文档)")


def cmd_show_documents(
    client,
    collection_name: str,
    limit: int,
    offset: int,
    source_filter: str | None,
    show_full: bool,
    snippet_chars: int,
) -> None:
    try:
        col = client.get_collection(collection_name)
    except Exception as exc:
        print(f"错误：无法获取集合 '{collection_name}': {exc}")
        sys.exit(1)

    total = col.count()
    print(f"集合: {collection_name}  (共 {total} 条文档)\n")

    where_filter = None
    if source_filter:
        where_filter = {"source": {"$eq": source_filter}}

    result = col.get(
        limit=limit,
        offset=offset,
        where=where_filter,
        include=["documents", "metadatas"],
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    if not ids:
        print("（无文档）")
        return

    print(f"显示第 {offset + 1} ~ {offset + len(ids)} 条：\n")
    print("=" * 80)

    for i, (doc_id, doc, meta) in enumerate(zip(ids, documents, metadatas)):
        print(f"\n[{offset + i + 1}] ID: {doc_id}")
        if meta:
            source = meta.get("source", "-")
            page = meta.get("page", "-")
            chunk_id = meta.get("chunk_id", "-")
            print(f"    来源: {source}  |  页码: {page}  |  chunk_id: {chunk_id}")
            other_keys = {k: v for k, v in meta.items() if k not in ("source", "page", "chunk_id")}
            if other_keys:
                print(f"    其他元数据: {json.dumps(other_keys, ensure_ascii=False)}")
        if doc:
            content = doc if show_full else doc[:snippet_chars]
            if not show_full and len(doc) > snippet_chars:
                content += f"\n    ... (共 {len(doc)} 字符，已截取前 {snippet_chars})"
            print(f"    内容: {content}")
        print("-" * 80)


def cmd_stats(client, collection_name: str) -> None:
    try:
        col = client.get_collection(collection_name)
    except Exception as exc:
        print(f"错误：无法获取集合 '{collection_name}': {exc}")
        sys.exit(1)

    total = col.count()
    print(f"集合: {collection_name}  (共 {total} 条文档)\n")

    # 获取所有元数据（分批以防数据量大）
    source_counter: Counter[str] = Counter()
    batch_size = 1000
    offset = 0
    while True:
        result = col.get(limit=batch_size, offset=offset, include=["metadatas"])
        metas = result.get("metadatas") or []
        if not metas:
            break
        for meta in metas:
            source = (meta or {}).get("source", "(未知)")
            source_counter[source] += 1
        offset += len(metas)
        if len(metas) < batch_size:
            break

    print(f"{'来源文件':<60} {'文档数':>8}")
    print("-" * 70)
    for source, count in source_counter.most_common():
        display = source if len(source) <= 58 else "..." + source[-55:]
        print(f"{display:<60} {count:>8}")
    print("-" * 70)
    print(f"{'合计':<60} {total:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ChromaDB 数据查看工具")
    parser.add_argument(
        "--chroma-dir",
        default=os.getenv("CHROMA_PERSIST_DIR", "./storage/chroma"),
        help="ChromaDB 持久化目录路径（默认 ./storage/chroma）",
    )
    parser.add_argument(
        "--collection", "-c",
        default=None,
        help="要查看的集合名称（不指定则列出所有集合）",
    )
    parser.add_argument("--limit", "-n", type=int, default=10, help="显示条数（默认 10）")
    parser.add_argument("--offset", "-o", type=int, default=0, help="起始偏移（默认 0）")
    parser.add_argument("--source", "-s", default=None, help="按来源文件过滤")
    parser.add_argument("--full", "-f", action="store_true", help="显示完整文档内容")
    parser.add_argument("--snippet", type=int, default=500, help="截取字符数（默认 500）")
    parser.add_argument("--stats", action="store_true", help="按来源统计文档数量")

    args = parser.parse_args()

    chroma_dir = str(Path(args.chroma_dir).resolve())
    if not Path(chroma_dir).exists():
        print(f"错误：ChromaDB 目录不存在: {chroma_dir}")
        sys.exit(1)

    client = get_client(chroma_dir)

    if args.collection is None:
        cmd_list_collections(client)
    elif args.stats:
        cmd_stats(client, args.collection)
    else:
        cmd_show_documents(
            client,
            collection_name=args.collection,
            limit=args.limit,
            offset=args.offset,
            source_filter=args.source,
            show_full=args.full,
            snippet_chars=args.snippet,
        )


if __name__ == "__main__":
    main()
