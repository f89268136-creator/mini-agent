"""方案 B：真正的单正例评测。

每条 query 只保留 1 个正例；该 query 的其他 qrels 相关文档在排序时从候选集合中剔除。
这样 Top-5 不会因为“返回了另一个真实相关文档”而被判错。
"""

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
import rag_balanced_final as final  # noqa: E402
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
    ranked = []
    for idx, _score in sorted(scores.items(), key=lambda x: (-x[1], x[0])):
        source = chunks[idx].source
        if source in excluded:
            continue
        ranked.append(idx)
        if len(ranked) >= limit:
            break
    return ranked


def _metrics(indices, chunks, relevant: set[str]):
    ranked = []
    seen = set()
    for idx in indices:
        source = chunks[idx].source
        if source not in seen:
            seen.add(source)
            ranked.append(source)
    first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant), None)
    return {
        "reciprocal": 1.0 / first if first else 0.0,
        "ndcg": beir._ndcg_at(ranked, relevant, 10),
        "p1": 1 if ranked and ranked[0] in relevant else 0,
        "recall": {k: sum(1 for d in ranked[:k] if d in relevant) for k in KS},
    }


async def main() -> int:
    common.prepare_dirs()
    selection = final._select()
    rows = selection["bm25_side"] + selection["dense_side"]
    query_map = {}
    for name in ("nfcorpus", "scifact", "arguana"):
        pool = 323 if name == "nfcorpus" else 500
        doc_limit = 2500 if name == "nfcorpus" else 600
        _docs, queries, _stats = balanced._load(name, pool, doc_limit)
        query_map[name] = {query.id: query for query in queries}

    selected = []
    excluded_by_qid = {}
    for row in rows:
        source = row["dataset"]
        query = query_map[source][row["qid"]]
        full = sorted(query.relevant)
        positive = full[0]
        selected.append(
            beir._Query(
                id=f"{source}:{row['qid']}",
                text=query.text,
                relevant=frozenset({f"{source}:{positive}"}),
            )
        )
        excluded_by_qid[f"{source}:{query.id}"] = {
            f"{source}:{doc_id}" for doc_id in full[1:]
        }

    embedder = CachedEmbedder(build_embedder(load_config()))
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=common.WORK_DIR / "balanced-index" / "final-500",
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    print(f"单正例语料 {len(kb)} chunks，embedding {len(selected)} query ...", flush=True)
    query_vectors = await _embed_batches(embedder, [q.text for q in selected])
    query_array = np.asarray(query_vectors, dtype=np.float32)
    query_array /= np.linalg.norm(query_array, axis=1, keepdims=True).clip(min=1e-9)
    matrix = kb._get_vector_matrix()
    if matrix is None:
        raise RuntimeError("向量矩阵不可用")
    vector_scores = query_array @ matrix.T
    chunks = list(kb._chunks)
    postings = dict(kb._postings)
    heading_postings = dict(kb._heading_postings)

    results = {}
    for label in ("BM25", "纯向量", "RRF 四路"):
        starts = time.perf_counter()
        per_query = []
        for qi, query in enumerate(selected):
            excluded = excluded_by_qid[query.id]
            lex = _bm25_scores(_tokenize(query.text), kb._counters, kb._lengths, postings)
            if label == "BM25":
                indices = _rank(lex, chunks, excluded, 20)
            elif label == "纯向量":
                dense = {
                    i: float(vector_scores[qi, i])
                    for i in range(len(chunks))
                    if vector_scores[qi, i] > 0
                }
                indices = _rank(dense, chunks, excluded, 20)
            else:
                head = _bm25_scores(
                    _tokenize(query.text), kb._heading_counters, kb._heading_lengths, heading_postings
                )
                exact = _exact_scores(query.text, chunks, postings, heading_postings)
                dense = {
                    i: float(vector_scores[qi, i])
                    for i in range(len(chunks))
                    if vector_scores[qi, i] > 0
                }
                active = [(lex, 0.35), (head, 0.10), (exact, 0.10), (dense, 0.45)]
                active = [(scores, weight) for scores, weight in active if scores]
                total = sum(weight for _scores, weight in active)
                active = [(scores, weight / total) for scores, weight in active]
                ranked_lists = []
                for scores, weight in active:
                    ranked = []
                    for idx, _score in sorted(scores.items(), key=lambda x: (-x[1], x[0])):
                        if chunks[idx].source in excluded:
                            continue
                        ranked.append(idx)
                        if len(ranked) >= 100:
                            break
                    ranked_lists.append((ranked, weight))
                fused = _rrf_fuse(ranked_lists, 60)
                indices = _rank(fused, chunks, excluded, 20)
            per_query.append(_metrics(indices, chunks, query.relevant))
        results[label] = {
            "recall": {k: round(statistics.mean(r["recall"][k] for r in per_query), 4) for k in KS},
            "p1": round(statistics.mean(r["p1"] for r in per_query), 4),
            "mrr10": round(statistics.mean(r["reciprocal"] for r in per_query), 4),
            "ndcg10": round(statistics.mean(r["ndcg"] for r in per_query), 4),
            "seconds": round(time.perf_counter() - starts, 2),
        }
        print(label, results[label], flush=True)

    table = [
        [
            label,
            common.percent(v["recall"][1]),
            common.percent(v["recall"][3]),
            common.percent(v["recall"][5]),
            common.percent(v["recall"][10]),
            common.percent(v["p1"]),
            f"{v['mrr10']:.3f}",
            f"{v['ndcg10']:.3f}",
        ]
        for label, v in results.items()
    ]
    common.print_table(
        ["配置", "R@1", "R@3", "R@5", "R@10", "P@1/Acc@1", "MRR@10", "nDCG@10"], table
    )
    markdown = [
        "# 方案 B：单正例评测",
        "",
        "- 每条 query 只保留 1 个正例；该 query 的其他 qrels 相关文档在排序时剔除",
        f"- 语料：NFCorpus + SciFact + ArguAna 合并，{len(kb)} chunks",
        "- 真实 text-embedding-v3；BM25 / 纯向量 / RRF 四路 0.35/0.10/0.10/0.45",
        "",
        "| 配置 | R@1 | R@3 | R@5 | R@10 | P@1/Acc@1 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} |"
        for row in table
    )
    markdown.append("\n> 这是单正例口径：其他 qrels 正例不会作为误判候选。")
    json_path, md_path = common.save_report(
        "rag-single-positive-500",
        {"results": results, "chunks": len(kb)},
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))