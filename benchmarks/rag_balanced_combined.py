"""混合评测：把 SciFact 500 + ArguAna 500 的 qrels-preserving 子集合成一个语料。

评测：BM25 / 纯向量 / RRF 四路（0.35 正文 / 0.10 标题 / 0.10 精确 / 0.45 向量）。
复用已经构建好的两套真实 embedding SQLite 索引，只合并 chunks + 重新跑 query。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
import rag_beir_bench as beir  # noqa: E402
import rag_balanced_bench as balanced  # noqa: E402
from rag_bench import CachedEmbedder  # noqa: E402
from mini_agent.agent.tools.knowledge import (  # noqa: E402
    KnowledgeBase,
    _read_sqlite,
    _write_sqlite,
)
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import build_embedder  # noqa: E402

KS = (1, 3, 5, 10)
VARIANTS = (
    ("BM25", 1.0, 0.0, 0.0, "weighted"),
    ("纯向量", 0.0, 0.0, 0.0, "weighted"),
    ("RRF 四路", 0.35, 0.10, 0.10, "rrf"),
)


def _prefix_chunks(name: str, path: Path):
    meta, chunks = _read_sqlite(path)
    if not chunks:
        raise RuntimeError(f"缺少索引：{path}")
    for chunk in chunks:
        chunk.source = f"{name}:{chunk.source}"
        chunk.id = f"{name}:{chunk.id}"
    return meta, chunks


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-limit", type=int, default=500)
    parser.add_argument("--doc-limit", type=int, default=600)
    args = parser.parse_args(argv)
    common.prepare_dirs()

    combined_meta = None
    combined_chunks = []
    stats = []
    queries = []
    for name in ("scifact", "arguana"):
        print(f"加载 {name} ...", flush=True)
        docs, part_queries, item = balanced._load(name, args.query_limit, args.doc_limit)
        stats.append(item)
        for query in part_queries:
            queries.append(
                beir._Query(
                    id=f"{name}:{query.id}",
                    text=query.text,
                    relevant=frozenset(
                        f"{name}:{doc_id}" for doc_id in query.relevant
                    ),
                )
            )
        index_db = common.WORK_DIR / "balanced-index" / name / "index.sqlite3"
        meta, chunks = _prefix_chunks(name, index_db)
        if combined_meta is None:
            combined_meta = meta
        combined_chunks.extend(chunks)

    combined_dir = common.WORK_DIR / "balanced-index" / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined_db = combined_dir / "index.sqlite3"
    meta = {
        "version": 2,
        "chunk_size": 500,
        "overlap": 50,
        "embedder": combined_meta.get("embedder", ""),
        "dims": combined_meta.get("dims"),
    }
    _write_sqlite(combined_db, meta, combined_chunks)
    print(
        f"合并语料：{len(combined_chunks)} chunks，{len(queries)} queries",
        flush=True,
    )

    embedder = CachedEmbedder(build_embedder(load_config()))
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=combined_dir,
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    print("loaded chunks", len(kb), flush=True)
    print("批量嵌入 1000 条 query ...", flush=True)
    query_vectors = await kb._embed_texts([query.text for query in queries])

    results = []
    for label, lexical, heading, exact, fusion in VARIANTS:
        kb.lexical_weight = lexical
        kb.heading_weight = heading
        kb.exact_weight = exact
        kb.fusion = fusion
        matched = {k: 0 for k in KS}
        reciprocal, ndcg, p1 = [], [], 0
        latencies = []
        total_rel = 0
        for query_index, query in enumerate(queries):
            total_rel += len(query.relevant)
            started = time.perf_counter()
            hits = await kb.search_hits(
                query.text,
                top_k=20,
                query_vector=query_vectors[query_index] if lexical < 1.0 else None,
            )
            latencies.append((time.perf_counter() - started) * 1000)
            ranked, seen = [], set()
            for hit in hits:
                if hit.source and hit.source not in seen:
                    seen.add(hit.source)
                    ranked.append(hit.source)
            first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in query.relevant), None)
            reciprocal.append(1.0 / first if first else 0.0)
            ndcg.append(beir._ndcg_at(ranked, query.relevant, 10))
            if ranked and ranked[0] in query.relevant:
                p1 += 1
            for k in KS:
                matched[k] += sum(1 for doc_id in ranked[:k] if doc_id in query.relevant)
        results.append(
            {
                "variant": label,
                "docs": len({chunk.source for chunk in combined_chunks}),
                "queries": len(queries),
                "chunks": len(kb),
                "recall": {k: round(matched[k] / total_rel, 4) if total_rel else 0.0 for k in KS},
                "p1": round(p1 / len(queries), 4) if queries else 0.0,
                "mrr10": round(statistics.mean(reciprocal), 4) if reciprocal else 0.0,
                "ndcg10": round(statistics.mean(ndcg), 4) if ndcg else 0.0,
                "latency_ms": common.summarize_ms(latencies),
            }
        )

    rows = [
        [
            r["variant"],
            common.percent(r["recall"][1]),
            common.percent(r["recall"][3]),
            common.percent(r["recall"][5]),
            common.percent(r["recall"][10]),
            common.percent(r["p1"]),
            f"{r['mrr10']:.3f}",
            f"{r['ndcg10']:.3f}",
            f"{r['latency_ms']['p50']:.1f}ms",
            str(r["chunks"]),
        ]
        for r in results
    ]
    common.print_table(
        ["配置", "R@1", "R@3", "R@5", "R@10", "P@1", "MRR@10", "nDCG@10", "P50", "片段"],
        rows,
    )

    markdown = [
        "# 合并子集检索评测",
        "",
        "- 语料：SciFact 500 query + ArguAna 500 query 的 qrels-preserving 子集合并为一个索引",
        "- 嵌入：真实 text-embedding-v3（复用已构建索引）",
        "- 比较：BM25 / 纯向量 / RRF 四路 0.35/0.10/0.10/0.45",
        "",
    ]
    for item in stats:
        markdown.append(
            f"- **{item['name']}**：{item['docs']} docs、{item['queries']} queries、"
            f"{item['relevant_docs']} 相关文档"
        )
    markdown.extend(
        [
            "",
            "| 配置 | R@1 | R@3 | R@5 | R@10 | P@1 | MRR@10 | nDCG@10 | P50 | 片段 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} | {row[9]} |"
        for row in rows
    )
    markdown.append("\n> 两个子集合并后，SciFact 查询也可能检索到 ArguAna 干扰文档，反之亦然；这是统一的 1,000 query 评测。")
    json_path, md_path = common.save_report(
        "rag-balanced-combined",
        {"stats": stats, "results": results},
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))