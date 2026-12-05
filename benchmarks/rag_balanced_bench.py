"""BM25 占优 + 语义向量占优的平衡评测：500 + 500 条真实 query。

数据：
- BM25 占优：BEIR SciFact（train+test qrels，取前 500 query）
- 语义占优：BEIR ArguAna（取前 500 query）

只比较 BM25 / 纯向量 / RRF（BM25+向量），统一真实 embedding。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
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
from rag_bench import CachedEmbedder  # noqa: E402
from mini_agent.agent.tools.knowledge import KnowledgeBase  # noqa: E402
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import build_embedder  # noqa: E402

KS = (1, 3, 5, 10)
VARIANTS = (
    ("BM25", 1.0, 0.0, 0.0, "weighted"),
    ("纯向量", 0.0, 0.0, 0.0, "weighted"),
    ("RRF 四路", 0.35, 0.10, 0.10, "rrf"),
)


def _load(name: str, query_limit: int, doc_limit: int):
    path = beir._download_and_extract(name)
    docs = [
        beir._Doc(
            id=str(row["_id"]),
            text=f"{row.get('title', '')}\n{row.get('text', '')}".strip(),
        )
        for row in beir._load_jsonl(path / "corpus.jsonl")
    ]
    query_rows = {
        str(row["_id"]): str(row.get("text", ""))
        for row in beir._load_jsonl(path / "queries.jsonl")
    }
    qrels: dict[str, set[str]] = {}
    for split in ("test.tsv", "train.tsv"):
        split_path = path / "qrels" / split
        if split_path.exists():
            for qid, relevant in beir._load_qrels(split_path).items():
                qrels.setdefault(qid, set()).update(relevant)

    query_ids = [
        qid for qid in query_rows if qid in qrels and query_rows[qid].strip()
    ][:query_limit]
    queries = [
        beir._Query(
            id=qid,
            text=query_rows[qid],
            relevant=frozenset(qrels[qid]),
        )
        for qid in query_ids
    ]
    relevant_ids = {doc_id for query in queries for doc_id in query.relevant}
    selected_ids = set(relevant_ids)
    for doc in docs:
        if len(selected_ids) >= doc_limit:
            break
        selected_ids.add(doc.id)
    docs = [doc for doc in docs if doc.id in selected_ids]
    return docs, queries, {
        "name": name,
        "docs": len(docs),
        "queries": len(queries),
        "relevant_docs": len(relevant_ids),
        "source": beir._DATASETS[name],
    }


async def _eval_dataset(name: str, docs, queries, embedder) -> list[dict]:
    root = common.WORK_DIR / "balanced-index" / name
    root.mkdir(parents=True, exist_ok=True)
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=root,
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    if (root / "index.sqlite3").exists():
        index_seconds = 0.0
    else:
        started = time.perf_counter()
        await kb.ingest_documents([(doc.id, doc.text) for doc in docs])
        index_seconds = time.perf_counter() - started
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
        for query in queries:
            total_rel += len(query.relevant)
            t0 = time.perf_counter()
            hits = await kb.search_hits(query.text, top_k=20)
            latencies.append((time.perf_counter() - t0) * 1000)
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
                "dataset": name,
                "variant": label,
                "docs": len(docs),
                "queries": len(queries),
                "chunks": len(kb),
                "index_seconds": round(index_seconds, 2),
                "recall": {k: round(matched[k] / total_rel, 4) if total_rel else 0.0 for k in KS},
                "p1": round(p1 / len(queries), 4) if queries else 0.0,
                "mrr10": round(statistics.mean(reciprocal), 4) if reciprocal else 0.0,
                "ndcg10": round(statistics.mean(ndcg), 4) if ndcg else 0.0,
                "latency_ms": common.summarize_ms(latencies),
            }
        )
    return results


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-limit", type=int, default=500)
    parser.add_argument("--doc-limit", type=int, default=2000)
    args = parser.parse_args(argv)
    common.prepare_dirs()
    embedder = CachedEmbedder(build_embedder(load_config()))
    all_results, stats = [], []
    for name in ("scifact", "arguana"):
        print(f"加载 {name} ...", flush=True)
        docs, queries, item = _load(name, args.query_limit, args.doc_limit)
        stats.append(item)
        print(
            f"{name}: {len(docs)} docs / {len(queries)} queries / "
            f"{sum(len(q.relevant) for q in queries)} qrels",
            flush=True,
        )
        all_results.extend(await _eval_dataset(name, docs, queries, embedder))

    rows = [
        [
            r["dataset"],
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
        for r in all_results
    ]
    headers = ["数据集", "配置", "R@1", "R@3", "R@5", "R@10", "P@1", "MRR@10", "nDCG@10", "P50", "片段"]
    common.print_table(headers, rows)

    markdown = [
        "# 平衡检索评测：BM25 占优 + 语义占优",
        "",
        f"- 每侧 query 上限：{args.query_limit}；每侧文档上限：{args.doc_limit}",
        "- BM25 占优：BEIR SciFact（train+test qrels）；语义占优：BEIR ArguAna",
        "- 只比较 BM25 / 纯向量 / RRF 二路（BM25+向量）；真实 embedding。",
        "",
    ]
    for item in stats:
        markdown.append(
            f"- **{item['name']}**：{item['docs']} docs、{item['queries']} queries、"
            f"{item['relevant_docs']} 相关文档；{item['source']}"
        )
    markdown.extend(
        [
            "",
            "| 数据集 | 配置 | R@1 | R@3 | R@5 | R@10 | P@1 | MRR@10 | nDCG@10 | P50 | 片段 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} | {row[9]} | {row[10]} |"
        for row in rows
    )
    markdown.append("\n> 两侧各 500 query；文档是 qrels-preserving 子集，不是各自全量语料。")
    json_path, md_path = common.save_report(
        "rag-balanced",
        {"stats": stats, "results": all_results, "query_limit": args.query_limit},
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))