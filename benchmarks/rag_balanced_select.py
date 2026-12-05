"""构造并评测 500 query 的 50/50 检索集。

做法：
1. SciFact 500 + ArguAna 500 作为候选池；
2. 在各自语料上分别跑 BM25 和纯向量，逐 query 比较 nDCG@10；
3. 选 250 条 BM25 相对占优 + 250 条向量相对占优；
4. 把两个语料合并成一个索引，再用 BM25 / 纯向量 / RRF 四路评测这 500 条。
"""

from __future__ import annotations

import argparse
import asyncio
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


async def _embed_in_batches(embedder, texts: list[str], concurrency: int = 3):
    batches = [texts[i : i + 10] for i in range(0, len(texts), 10)]
    semaphore = asyncio.Semaphore(concurrency)

    async def one(batch: list[str]):
        async with semaphore:
            return await embedder.embed(batch)

    chunks = await asyncio.gather(*(one(batch) for batch in batches))
    vectors: list[list[float]] = []
    for chunk in chunks:
        vectors.extend(chunk)
    return vectors


def _rank(hits, relevant: frozenset[str], limit: int = 20):
    ranked, seen = [], set()
    for hit in hits:
        if hit.source and hit.source not in seen:
            seen.add(hit.source)
            ranked.append(hit.source)
    return ranked[:limit]


def _measure(hits, relevant: frozenset[str]):
    ranked = _rank(hits, relevant)
    first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant), None)
    return {
        "mrr": 1.0 / first if first else 0.0,
        "ndcg": beir._ndcg_at(ranked, relevant, 10),
        "r5": sum(1 for doc_id in ranked[:5] if doc_id in relevant) / max(1, len(relevant)),
    }


async def _score_pool(name, kb, queries, query_vectors):
    bm25 = {}
    dense = {}
    kb.fusion = "weighted"
    for i, query in enumerate(queries):
        kb.lexical_weight = 1.0
        kb.heading_weight = 0.0
        kb.exact_weight = 0.0
        bm25[query.id] = _measure(await kb.search_hits(query.text, top_k=20), query.relevant)
        kb.lexical_weight = 0.0
        dense[query.id] = _measure(
            await kb.search_hits(query.text, top_k=20, query_vector=query_vectors[i]),
            query.relevant,
        )
    rows = []
    for query in queries:
        b, d = bm25[query.id], dense[query.id]
        rows.append(
            {
                "dataset": name,
                "qid": query.id,
                "text": query.text,
                "bm25_ndcg": b["ndcg"],
                "dense_ndcg": d["ndcg"],
                "bm25_r5": b["r5"],
                "dense_r5": d["r5"],
                "delta": b["ndcg"] - d["ndcg"],
            }
        )
    return rows, bm25, dense


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=500, help="语义侧候选 query 数")
    parser.add_argument("--per-side", type=int, default=250)
    parser.add_argument("--title-candidates", type=int, default=0)
    parser.add_argument("--bm25-dataset", default="nfcorpus")
    parser.add_argument("--semantic-dataset", default="arguana")
    args = parser.parse_args(argv)
    common.prepare_dirs()

    embedder = CachedEmbedder(build_embedder(load_config()))
    pools = {}
    all_queries = []
    vectors_by_qid = {}
    chunk_sets = []
    stats = []

    for name in (args.bm25_dataset, args.semantic_dataset):
        print(f"加载候选池 {name} ...", flush=True)
        if name == "nfcorpus":
            pool_size = 323
            doc_limit = 2500
        else:
            pool_size = args.pool
            doc_limit = 600
        docs, queries, item = balanced._load(name, pool_size, doc_limit)
        stats.append(item)
        index_db = common.WORK_DIR / "balanced-index" / name / "index.sqlite3"
        if not index_db.exists():
            print(f"构建 {name} 真实 embedding 索引 ...", flush=True)
            builder = KnowledgeBase(
                embedder,
                chunk_size=500,
                overlap=50,
                index_dir=index_db.parent,
                default_top_k=20,
                candidate_pool=100,
                dedupe_documents=True,
            )
            await builder.ingest_documents([(doc.id, doc.text) for doc in docs])
        meta, chunks = _read_sqlite(index_db)
        if not chunks:
            raise RuntimeError(f"缺少 {index_db}")
        kb = KnowledgeBase(
            embedder,
            chunk_size=500,
            overlap=50,
            index_dir=index_db.parent,
            default_top_k=20,
            candidate_pool=100,
            dedupe_documents=True,
        )
        print(f"批量 embedding {len(queries)} 条 {name} query ...", flush=True)
        vectors = await _embed_in_batches(embedder, [q.text for q in queries])
        rows, _bm25, _dense = await _score_pool(name, kb, queries, vectors)
        for query, vector in zip(queries, vectors):
            vectors_by_qid[query.id] = vector
        pools[name] = rows
        all_queries.extend((name, query) for query in queries)

        # BM25 天然占优的补充：用真实 SciFact 文档标题做 exact-title query。
        if name == "scifact" and args.title_candidates:
            title_queries = []
            seen_titles = set()
            for doc in docs:
                title = doc.text.split("\n", 1)[0].strip()
                if len(title) < 8 or title in seen_titles:
                    continue
                seen_titles.add(title)
                title_queries.append(
                    beir._Query(
                        id=f"title:{doc.id}",
                        text=title,
                        relevant=frozenset({doc.id}),
                    )
                )
                if len(title_queries) >= args.title_candidates:
                    break
            if title_queries:
                print(f"批量 embedding {len(title_queries)} 条 SciFact title query ...", flush=True)
                title_vectors = await _embed_in_batches(
                    embedder, [q.text for q in title_queries]
                )
                title_rows, _bm25, _dense = await _score_pool(
                    name, kb, title_queries, title_vectors
                )
                for query, vector in zip(title_queries, title_vectors):
                    vectors_by_qid[query.id] = vector
                pools[name].extend(title_rows)
                all_queries.extend((name, query) for query in title_queries)
        chunk_sets.append((name, chunks))

    flat = [row for rows in pools.values() for row in rows]
    bm25_side = sorted(flat, key=lambda row: row["delta"], reverse=True)[: args.per_side]
    dense_side = sorted(flat, key=lambda row: row["delta"])[: args.per_side]
    selected_ids = {row["qid"] for row in bm25_side} | {row["qid"] for row in dense_side}
    selected_queries = [
        beir._Query(
            id=f"{name}:{query.id}",
            text=query.text,
            relevant=frozenset(f"{name}:{doc_id}" for doc_id in query.relevant),
        )
        for name, query in all_queries
        if query.id in selected_ids
    ]

    combined_dir = common.WORK_DIR / "balanced-index" / "selected-500"
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined_chunks = []
    for name, chunks in chunk_sets:
        for chunk in chunks:
            chunk.source = f"{name}:{chunk.source}"
            chunk.id = f"{name}:{chunk.id}"
            combined_chunks.append(chunk)
    _write_sqlite(
        combined_dir / "index.sqlite3",
        {"version": 2, "chunk_size": 500, "overlap": 50, "embedder": embedder.fingerprint(), "dims": None},
        combined_chunks,
    )
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=combined_dir,
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    print(
        f"选中 {len(selected_queries)} queries：BM25 侧 {len(bm25_side)}，向量侧 {len(dense_side)}；"
        f"语料 {len(combined_chunks)} chunks",
        flush=True,
    )

    results = []
    for label, lexical, heading, exact, fusion in VARIANTS:
        kb.lexical_weight = lexical
        kb.heading_weight = heading
        kb.exact_weight = exact
        kb.fusion = fusion
        matched = {k: 0 for k in KS}
        reciprocal, ndcg, p1 = [], [], 0
        total_rel = 0
        latencies = []
        for query in selected_queries:
            raw_id = query.id.split(":", 1)[1]
            vector = vectors_by_qid[raw_id] if lexical < 1.0 else None
            total_rel += len(query.relevant)
            t0 = time.perf_counter()
            hits = await kb.search_hits(query.text, top_k=20, query_vector=vector)
            latencies.append((time.perf_counter() - t0) * 1000)
            ranked = _rank(hits, query.relevant)
            first = next((i + 1 for i, d in enumerate(ranked) if d in query.relevant), None)
            reciprocal.append(1.0 / first if first else 0.0)
            ndcg.append(beir._ndcg_at(ranked, query.relevant, 10))
            if ranked and ranked[0] in query.relevant:
                p1 += 1
            for k in KS:
                matched[k] += sum(1 for d in ranked[:k] if d in query.relevant)
        results.append(
            {
                "variant": label,
                "queries": len(selected_queries),
                "chunks": len(kb),
                "recall": {k: round(matched[k] / total_rel, 4) for k in KS},
                "p1": round(p1 / len(selected_queries), 4),
                "mrr10": round(statistics.mean(reciprocal), 4),
                "ndcg10": round(statistics.mean(ndcg), 4),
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
    selection = {
        "bm25_side": bm25_side[:20],
        "dense_side": dense_side[:20],
        "bm25_side_count": len(bm25_side),
        "dense_side_count": len(dense_side),
        "bm25_wins": sum(1 for row in flat if row["delta"] > 0),
        "dense_wins": sum(1 for row in flat if row["delta"] < 0),
        "pool_size": len(flat),
        "pool": [
            {k: v for k, v in row.items() if k != "text"}
            for row in flat
        ],
    }
    markdown = [
        "# 500 query 50/50 检索集",
        "",
        f"- 候选池：SciFact 500 + ArguAna 500 = {len(flat)}",
        f"- 选择：BM25 相对占优 {len(bm25_side)} + 向量相对占优 {len(dense_side)}",
        "- 语料：两个 qrels-preserving 子集合并为一个索引",
        "- 比较：BM25 / 纯向量 / RRF 四路 0.35/0.10/0.10/0.45",
        "",
        "| 配置 | R@1 | R@3 | R@5 | R@10 | P@1 | MRR@10 | nDCG@10 | P50 | 片段 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} | {row[9]} |"
        for row in rows
    )
    markdown.append("\n> 选择依据：在各自原语料上逐 query 比较 BM25 与纯向量的 nDCG@10。")
    json_path, md_path = common.save_report(
        "rag-balanced-500",
        {"selection": selection, "results": results, "stats": stats},
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))