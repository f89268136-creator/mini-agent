"""最终 500 条近似 50/50 评测集 + 三个检索器对比。

组成：
- 从已实测的 NFCorpus / SciFact / ArguAna 用例中取 BM25 胜出 + 平局补齐 250；
- 取向量胜出 250；
- 三个语料合并成一个 12k+ chunk 索引；
- BM25 / 纯向量 / RRF 四路，真实 text-embedding-v3。
"""

from __future__ import annotations

import asyncio
import argparse
import json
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

import numpy as np  # noqa: E402

import common  # noqa: E402
import rag_beir_bench as beir  # noqa: E402
import rag_balanced_bench as balanced  # noqa: E402
from rag_bench import CachedEmbedder  # noqa: E402
from mini_agent.agent.tools.knowledge import (  # noqa: E402
    KnowledgeBase,
    _bm25_scores,
    _exact_scores,
    _read_sqlite,
    _rrf_fuse,
    _tokenize,
    _write_sqlite,
)
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import build_embedder  # noqa: E402

KS = (1, 3, 5, 10)
CHANNELS = (("lexical", 0.35), ("heading", 0.10), ("exact", 0.10), ("dense", 0.45))
REPORT_PATHS = (
    BENCH_DIR / "reports" / "rag-balanced-500-20261205-144427.json",
    BENCH_DIR / "reports" / "rag-balanced-500-20261205-140611.json",
)
DATASETS = ("nfcorpus", "scifact", "arguana")


async def _embed_batches(embedder, texts: list[str], concurrency: int = 4):
    batches = [texts[i : i + 10] for i in range(0, len(texts), 10)]
    semaphore = asyncio.Semaphore(concurrency)

    async def one(batch):
        async with semaphore:
            return await embedder.embed(batch)

    chunks = await asyncio.gather(*(one(batch) for batch in batches))
    out = []
    for chunk in chunks:
        out.extend(chunk)
    return out


def _select() -> dict:
    rows = {}
    for path in REPORT_PATHS:
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["selection"]["pool"]:
            if row["dataset"] not in DATASETS or row["qid"].startswith("title:"):
                continue
            rows[(row["dataset"], row["qid"])] = row
    values = list(rows.values())
    wins = sorted([r for r in values if r["delta"] > 0], key=lambda r: r["delta"], reverse=True)
    ties = sorted([r for r in values if r["delta"] == 0], key=lambda r: r["bm25_ndcg"], reverse=True)
    losses = sorted([r for r in values if r["delta"] < 0], key=lambda r: r["delta"])
    bm25_side = wins[:250]
    if len(bm25_side) < 250:
        bm25_side += ties[: 250 - len(bm25_side)]
    if len(bm25_side) < 250:
        bm25_side += losses[: 250 - len(bm25_side)]
    dense_side = losses[:250]
    return {
        "bm25_side": bm25_side,
        "dense_side": dense_side,
        "wins": len(wins),
        "ties": len(ties),
        "losses": len(losses),
        "pool": len(values),
    }


def _rank(selected_indices, chunks, relevant, limit=20):
    ranked, seen = [], set()
    for idx in selected_indices:
        source = chunks[idx].source
        if source and source not in seen:
            seen.add(source)
            ranked.append(source)
        if len(ranked) >= limit:
            break
    return ranked


def _metrics(ranked, relevant):
    first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant), None)
    return {
        "reciprocal": 1.0 / first if first else 0.0,
        "ndcg": beir._ndcg_at(ranked, relevant, 10),
        "p1": 1 if ranked and ranked[0] in relevant else 0,
        "recall": {k: sum(1 for d in ranked[:k] if d in relevant) / len(relevant) for k in KS},
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap-nfcorpus", type=int, default=1)
    args = parser.parse_args()
    common.prepare_dirs()
    selection = _select()
    selected_rows = selection["bm25_side"] + selection["dense_side"]
    print(
        f"选中 {len(selected_rows)} 条：BM25 胜出 {selection['wins']}，"
        f"平局/补齐 {len(selection['bm25_side']) - min(250, selection['wins'])}，"
        f"向量胜出 {len(selection['dense_side'])}",
        flush=True,
    )

    query_map = {}
    for name in DATASETS:
        pool = 323 if name == "nfcorpus" else 500
        doc_limit = 2500 if name == "nfcorpus" else 600
        _docs, queries, _stats = balanced._load(name, pool, doc_limit)
        query_map[name] = {query.id: query for query in queries}

    selected = []
    for row in selected_rows:
        query = query_map[row["dataset"]].get(row["qid"])
        if query is None:
            raise RuntimeError(f"找不到 query {row['dataset']}/{row['qid']}")
        relevant = list(query.relevant)
        if row["dataset"] == "nfcorpus":
            relevant = relevant[: args.cap_nfcorpus]
        selected.append(
            beir._Query(
                id=f"{row['dataset']}:{row['qid']}",
                text=query.text,
                relevant=frozenset(f"{row['dataset']}:{doc_id}" for doc_id in relevant),
            )
        )

    combined_dir = common.WORK_DIR / "balanced-index" / "final-500"
    combined_dir.mkdir(parents=True, exist_ok=True)
    embedder = CachedEmbedder(build_embedder(load_config()))
    chunks = []
    for name in DATASETS:
        index_db = common.WORK_DIR / "balanced-index" / name / "index.sqlite3"
        _meta, part = _read_sqlite(index_db)
        if not part:
            raise RuntimeError(f"缺少 {index_db}")
        for chunk in part:
            chunk.source = f"{name}:{chunk.source}"
            chunk.id = f"{name}:{chunk.id}"
            chunks.append(chunk)
    _write_sqlite(
        combined_dir / "index.sqlite3",
        {"version": 2, "chunk_size": 500, "overlap": 50, "embedder": embedder.fingerprint(), "dims": None},
        chunks,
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
    print(f"合并语料 {len(kb)} chunks，批量 embedding {len(selected)} query ...", flush=True)
    query_vectors = await _embed_batches(embedder, [q.text for q in selected])
    query_array = np.asarray(query_vectors, dtype=np.float32)
    query_array /= np.linalg.norm(query_array, axis=1, keepdims=True).clip(min=1e-9)
    matrix = kb._get_vector_matrix()
    if matrix is None:
        raise RuntimeError("向量矩阵不可用")
    vector_scores = query_array @ matrix.T
    chunks_snapshot = list(kb._chunks)
    postings = dict(kb._postings)
    heading_postings = dict(kb._heading_postings)
    results = {}

    for label in ("BM25", "纯向量", "RRF 四路"):
        starts = time.perf_counter()
        per_query = []
        for qi, query in enumerate(selected):
            lex = _bm25_scores(
                _tokenize(query.text), kb._counters, kb._lengths, postings
            )
            if label == "BM25":
                selected_idx = [
                    i for i, _s in sorted(lex.items(), key=lambda x: (-x[1], x[0]))[:20]
                ]
            elif label == "纯向量":
                selected_idx = [
                    i for i, _s in sorted(
                        ((i, float(vector_scores[qi, i])) for i in range(len(chunks_snapshot)) if vector_scores[qi, i] > 0),
                        key=lambda x: (-x[1], x[0]),
                    )[:20]
                ]
            else:
                head = _bm25_scores(
                    _tokenize(query.text), kb._heading_counters, kb._heading_lengths, heading_postings
                )
                exact = _exact_scores(query.text, chunks_snapshot, postings, heading_postings)
                dense = {
                    i: float(vector_scores[qi, i])
                    for i in range(len(chunks_snapshot))
                    if vector_scores[qi, i] > 0
                }
                active = [
                    (lex, 0.35),
                    (head, 0.10),
                    (exact, 0.10),
                    (dense, 0.45),
                ]
                active = [(scores, weight) for scores, weight in active if scores]
                total = sum(weight for _scores, weight in active)
                active = [(scores, weight / total) for scores, weight in active]
                ranked_lists = []
                for scores, weight in active:
                    ranked = [
                        i for i, _s in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:100]
                    ]
                    ranked_lists.append((ranked, weight))
                fused = _rrf_fuse(ranked_lists, 60)
                selected_idx = [
                    i for i, _s in sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:20]
                ]
            ranked = _rank(selected_idx, chunks_snapshot, query.relevant)
            per_query.append(_metrics(ranked, query.relevant))
        elapsed = time.perf_counter() - starts
        total_rel = sum(len(q.relevant) for q in selected)
        results[label] = {
            "recall": {
                k: round(statistics.mean(r["recall"][k] for r in per_query), 4)
                for k in KS
            },
            "recall_micro": {
                k: round(
                    sum(r["recall"][k] * len(q.relevant) for r, q in zip(per_query, selected))
                    / total_rel,
                    4,
                )
                for k in KS
            },
            "p1": round(statistics.mean(r["p1"] for r in per_query), 4),
            "mrr10": round(statistics.mean(r["reciprocal"] for r in per_query), 4),
            "ndcg10": round(statistics.mean(r["ndcg"] for r in per_query), 4),
            "seconds": round(elapsed, 2),
        }
        print(label, results[label], flush=True)

    rows = [
        [
            label,
            common.percent(value["recall"][1]),
            common.percent(value["recall"][3]),
            common.percent(value["recall"][5]),
            common.percent(value["recall"][10]),
            common.percent(value["p1"]),
            f"{value['mrr10']:.3f}",
            f"{value['ndcg10']:.3f}",
        ]
        for label, value in results.items()
    ]
    common.print_table(
        ["配置", "R@1", "R@3", "R@5", "R@10", "P@1/Acc@1", "MRR@10", "nDCG@10"], rows
    )
    markdown = [
        "# 500 条近似 50/50 RAG 召回评测",
        "",
        f"- 候选池：{selection['pool']} 条；BM25 胜出 {selection['wins']}、平局 {selection['ties']}、向量胜出 {selection['losses']}",
        f"- 最终：BM25 侧 {len(selection['bm25_side'])}（含 {selection['wins']} 胜出 + 补齐/平局），向量侧 {len(selection['dense_side'])}",
        f"- NFCorpus 每个 query 只保留前 {args.cap_nfcorpus} 个相关文档，使 qrels/query 接近 SciFact/ArguAna",
        f"- 语料：NFCorpus + SciFact + ArguAna 合并，{len(kb)} chunks",
        "- 真实 text-embedding-v3；BM25 / 纯向量 / RRF 四路 0.35/0.10/0.10/0.45",
        "- 表中 Recall 为 macro（每条 query 先算 Recall 再平均）",
        "",
        "| 配置 | R@1 | R@3 | R@5 | R@10 | P@1/Acc@1 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} |"
        for row in rows
    )
    markdown.append("\n> 准确率用 P@1/Acc@1（Top-1 是否相关）表示。")
    json_path, md_path = common.save_report(
        "rag-balanced-final-500",
        {
            "selection": {
                "pool": selection["pool"],
                "wins": selection["wins"],
                "ties": selection["ties"],
                "losses": selection["losses"],
                "bm25_side": len(selection["bm25_side"]),
                "dense_side": len(selection["dense_side"]),
            },
            "results": results,
            "chunks": len(kb),
        },
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))