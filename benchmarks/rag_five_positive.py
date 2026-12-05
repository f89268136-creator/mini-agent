"""NFCorpus 5 正例评测：每条 query 取 5 个正例，其他 qrels 正例从排序中剔除。"""

from __future__ import annotations

import asyncio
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
    _rrf_fuse,
    _tokenize,
)
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import build_embedder  # noqa: E402

KS = (1, 3, 5, 10)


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


def _rank(scores, chunks, excluded: set[str], limit=20):
    ranked, seen = [], set()
    for idx, _s in sorted(scores.items(), key=lambda x: (-x[1], x[0])):
        source = chunks[idx].source
        if source in excluded or source in seen:
            continue
        ranked.append(source)
        seen.add(source)
        if len(ranked) >= limit:
            break
    return ranked


def _metrics(ranked, relevant):
    first = next((i + 1 for i, d in enumerate(ranked) if d in relevant), None)
    hits5 = sum(1 for d in ranked[:5] if d in relevant)
    return {
        "r1": 1 if ranked and ranked[0] in relevant else 0,
        "r5": hits5 / len(relevant),
        "p1": 1 if ranked and ranked[0] in relevant else 0,
        "p5": hits5 / 5.0,
        "recall": {k: sum(1 for d in ranked[:k] if d in relevant) / len(relevant) for k in KS},
        "reciprocal": 1.0 / first if first else 0.0,
        "ndcg": beir._ndcg_at(ranked, relevant, 10),
    }


async def main() -> int:
    common.prepare_dirs()
    docs, queries, _ = balanced._load("nfcorpus", 323, 2500)
    queries = [q for q in queries if len(q.relevant) >= 5]
    print("queries", len(queries), "docs", len(docs), flush=True)
    positives = {}
    excluded = {}
    for q in queries:
        rel = sorted(q.relevant)
        positives[q.id] = set(rel[:5])
        excluded[q.id] = set(rel[5:])
    avg_pos = sum(len(v) for v in positives.values()) / len(positives)
    print("avg positives", round(avg_pos, 2), flush=True)

    embedder = CachedEmbedder(build_embedder(load_config()))
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=common.WORK_DIR / "balanced-index" / "nfcorpus",
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    print("chunks", len(kb), "embedding queries ...", flush=True)
    vectors = await _embed_batches(embedder, [q.text for q in queries])
    qarr = np.asarray(vectors, dtype=np.float32)
    qarr /= np.linalg.norm(qarr, axis=1, keepdims=True).clip(min=1e-9)
    matrix = kb._get_vector_matrix()
    scores = qarr @ matrix.T
    chunks = list(kb._chunks)
    postings = dict(kb._postings)
    heading_postings = dict(kb._heading_postings)

    results = {}
    for label in ("BM25", "纯向量", "RRF 四路"):
        start = time.perf_counter()
        per = []
        for qi, q in enumerate(queries):
            rel = positives[q.id]
            exc = excluded[q.id]
            lex = _bm25_scores(_tokenize(q.text), kb._counters, kb._lengths, postings)
            if label == "BM25":
                ranked = _rank(lex, chunks, exc)
            elif label == "纯向量":
                dense = {
                    i: float(scores[qi, i])
                    for i in range(len(chunks))
                    if scores[qi, i] > 0
                }
                ranked = _rank(dense, chunks, exc)
            else:
                head = _bm25_scores(
                    _tokenize(q.text), kb._heading_counters, kb._heading_lengths, heading_postings
                )
                exact = _exact_scores(q.text, chunks, postings, heading_postings)
                dense = {
                    i: float(scores[qi, i])
                    for i in range(len(chunks))
                    if scores[qi, i] > 0
                }
                active = [(lex, 0.35), (head, 0.10), (exact, 0.10), (dense, 0.45)]
                active = [(s, w) for s, w in active if s]
                total = sum(w for _s, w in active)
                active = [(s, w / total) for s, w in active]
                lists = []
                for s, w in active:
                    inds = [
                        i for i, _v in sorted(s.items(), key=lambda x: (-x[1], x[0])) if chunks[i].source not in exc
                    ][:100]
                    lists.append((inds, w))
                ranked = _rank(_rrf_fuse(lists, 60), chunks, exc)
            per.append(_metrics(ranked, rel))
        results[label] = {
            "recall": {k: round(statistics.mean(r["recall"][k] for r in per), 4) for k in KS},
            "p5": round(statistics.mean(r["p5"] for r in per), 4),
            "p1": round(statistics.mean(r["p1"] for r in per), 4),
            "mrr10": round(statistics.mean(r["reciprocal"] for r in per), 4),
            "ndcg10": round(statistics.mean(r["ndcg"] for r in per), 4),
            "seconds": round(time.perf_counter() - start, 2),
        }
        print(label, results[label], flush=True)

    table = [
        [
            label,
            common.percent(v["recall"][1]),
            common.percent(v["recall"][5]),
            common.percent(v["p5"]),
            common.percent(v["p1"]),
            f"{v['ndcg10']:.3f}",
        ]
        for label, v in results.items()
    ]
    common.print_table(["配置", "R@1", "R@5", "P@5", "P@1", "nDCG@10"], table)
    md = [
        "# NFCorpus 5 正例评测",
        "",
        f"- 323 条 query，每条取前 5 个正例，平均 {avg_pos:.2f} 个",
        f"- 语料 {len(kb)} chunks；真实 text-embedding-v3",
        "- 其他 qrels 正例从排序候选中剔除",
        "",
        "| 配置 | R@1 | R@5 | P@5 | P@1 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    md.extend(
        f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |" for r in table
    )
    json_path, md_path = common.save_report(
        "rag-five-positive-nfcorpus",
        {"results": results, "queries": len(queries), "chunks": len(kb), "avg_positives": avg_pos},
        "\n".join(md) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))