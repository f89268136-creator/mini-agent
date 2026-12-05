"""去掉 NFCorpus，缺的 query 用 SciFact 其他部分补齐后评测。"""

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


def _rank(scores, chunks, relevant, limit=20):
    ranked, seen = [], set()
    for idx, _score in sorted(scores.items(), key=lambda x: (-x[1], x[0])):
        source = chunks[idx].source
        if source in seen:
            continue
        ranked.append(source)
        seen.add(source)
        if len(ranked) >= limit:
            break
    return ranked


def _metrics(ranked, relevant):
    first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant), None)
    return {
        "reciprocal": 1.0 / first if first else 0.0,
        "ndcg": beir._ndcg_at(ranked, relevant, 10),
        "p1": 1 if ranked and ranked[0] in relevant else 0,
        "p5": sum(1 for d in ranked[:5] if d in relevant) / 5.0,
        "recall": {k: sum(1 for d in ranked[:k] if d in relevant) / len(relevant) for k in KS},
    }


async def main() -> int:
    common.prepare_dirs()
    selection = final._select()
    rows = [
        row for row in selection["bm25_side"] + selection["dense_side"]
        if row["dataset"] != "nfcorpus"
    ]
    print("去掉 NFCorpus 后保留", len(rows), "条；需要补", 500 - len(rows), flush=True)

    _docs, scifact_queries, _stats = balanced._load("scifact", 500, 600)
    scifact_first = {q.id for q in scifact_queries}
    _all_docs, scifact_all, _stats2 = balanced._load("scifact", 1109, 99999)
    existing_docs = {doc.id for doc in _docs}
    extra = [
        q for q in scifact_all
        if q.id not in scifact_first and set(q.relevant) <= existing_docs
    ]
    print("可用于补齐的 SciFact query", len(extra), flush=True)
    need = 500 - len(rows)
    extras = extra[:need]
    if len(extras) < need:
        raise RuntimeError("SciFact 可用补齐 query 不足")

    query_map = {
        "scifact": {q.id: q for q in scifact_all},
        "arguana": {},
    }
    _a_docs, arguana_queries, _ = balanced._load("arguana", 500, 600)
    query_map["arguana"] = {q.id: q for q in arguana_queries}

    selected = []
    for row in rows:
        query = query_map[row["dataset"]][row["qid"]]
        selected.append(
            beir._Query(
                id=f"{row['dataset']}:{query.id}",
                text=query.text,
                relevant=frozenset(f"{row['dataset']}:{d}" for d in query.relevant),
            )
        )
    for query in extras:
        selected.append(
            beir._Query(
                id=f"scifact:{query.id}",
                text=query.text,
                relevant=frozenset(f"scifact:{d}" for d in query.relevant),
            )
        )
    print("最终 query", len(selected), flush=True)

    embedder = CachedEmbedder(build_embedder(load_config()))
    kb = KnowledgeBase(
        embedder,
        chunk_size=500,
        overlap=50,
        index_dir=common.WORK_DIR / "balanced-index" / "combined",
        default_top_k=20,
        candidate_pool=100,
        dedupe_documents=True,
    )
    print("语料", len(kb), "chunks；embedding query ...", flush=True)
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
            lex = _bm25_scores(_tokenize(query.text), kb._counters, kb._lengths, postings)
            if label == "BM25":
                ranked = _rank(lex, chunks, query.relevant)
            elif label == "纯向量":
                dense = {
                    i: float(vector_scores[qi, i])
                    for i in range(len(chunks))
                    if vector_scores[qi, i] > 0
                }
                ranked = _rank(dense, chunks, query.relevant)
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
                    inds = [i for i, _s in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:100]]
                    ranked_lists.append((inds, weight))
                fused = _rrf_fuse(ranked_lists, 60)
                ranked = _rank(fused, chunks, query.relevant)
            per_query.append(_metrics(ranked, query.relevant))
        results[label] = {
            "recall": {k: round(statistics.mean(r["recall"][k] for r in per_query), 4) for k in KS},
            "p1": round(statistics.mean(r["p1"] for r in per_query), 4),
            "p5": round(statistics.mean(r["p5"] for r in per_query), 4),
            "mrr10": round(statistics.mean(r["reciprocal"] for r in per_query), 4),
            "ndcg10": round(statistics.mean(r["ndcg"] for r in per_query), 4),
            "seconds": round(time.perf_counter() - starts, 2),
        }
        print(label, results[label], flush=True)

    table = [
        [label, common.percent(v["recall"][1]), common.percent(v["recall"][3]),
         common.percent(v["recall"][5]), common.percent(v["recall"][10]),
         common.percent(v["p1"]), common.percent(v["p5"]),
         f"{v['mrr10']:.3f}", f"{v['ndcg10']:.3f}"]
        for label, v in results.items()
    ]
    common.print_table(
        ["配置", "R@1", "R@3", "R@5", "R@10", "P@1/Acc@1", "P@5", "MRR@10", "nDCG@10"], table
    )
    markdown = [
        "# 去 NFCorpus 后的 500 条评测",
        "",
        f"- 原 500 条去掉 NFCorpus 后剩 {len(rows)} 条；用 SciFact 其他 query 补 {len(extras)} 条",
        f"- 语料：SciFact + ArguAna（无 NFCorpus），{len(kb)} chunks",
        "- 真实 text-embedding-v3；BM25 / 纯向量 / RRF 四路 0.35/0.10/0.10/0.45",
        "",
        "| 配置 | R@1 | R@3 | R@5 | R@10 | P@1/Acc@1 | P@5 | MRR@10 | nDCG@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    markdown.extend(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} |"
        for row in table
    )
    json_path, md_path = common.save_report(
        "rag-no-nfcorpus-500",
        {"results": results, "chunks": len(kb), "filled": len(extras)},
        "\n".join(markdown) + "\n",
    )
    print("报告", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))