"""真实 BEIR 检索基准：SciFact / NFCorpus + 官方 qrels。

用法：
    python mini_agent/benchmarks/rag_beir_bench.py
    python mini_agent/benchmarks/rag_beir_bench.py --datasets scifact,nfcorpus

数据来源（BEIR 官方数据集）：
- https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
- https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
- https://github.com/beir-cellar/beir

说明：默认使用 HashingEmbedder（离线、零密钥、可复现），因此“向量”列是
特征哈希基线，不是语义 embedding；BM25 是真实词法基线。真实语义数字请用
``--embedder config`` 并确保本机可访问 embedding 端点。
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import statistics
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
from rag_bench import CachedEmbedder  # noqa: E402
from mini_agent.agent.tools.knowledge import (  # noqa: E402
    configure_knowledge_base,
    reset_knowledge_base,
)
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import (  # noqa: E402
    HashingEmbedder,
    build_embedder,
    embedder_from_env,
)

KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class _Doc:
    id: str
    text: str


@dataclass(frozen=True)
class _Query:
    id: str
    text: str
    relevant: frozenset[str]


_DATASETS = {
    "scifact": (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    ),
    "nfcorpus": (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
    ),
    "arguana": (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip"
    ),
}


def _download_and_extract(name: str) -> Path:
    root = common.WORK_DIR / "beir"
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    corpus = target / "corpus.jsonl"
    if corpus.exists():
        return target

    archive = root / f"{name}.zip"
    if not archive.exists():
        print(f"下载 BEIR {name}: {_DATASETS[name]}", flush=True)
        urllib.request.urlretrieve(_DATASETS[name], archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
    if not corpus.exists():
        raise RuntimeError(f"BEIR 解压后找不到 {corpus}")
    return target


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_qrels(path: Path) -> dict[str, frozenset[str]]:
    relevant: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            try:
                score = float(row.get("score", 0) or 0)
            except (TypeError, ValueError):
                score = 0
            if score <= 0:
                continue
            qid = str(row.get("query-id") or row.get("query_id") or "").strip()
            did = str(row.get("corpus-id") or row.get("corpus_id") or "").strip()
            if qid and did:
                relevant.setdefault(qid, set()).add(did)
    return {key: frozenset(value) for key, value in relevant.items()}


def load_dataset(name: str) -> tuple[str, list[_Doc], list[_Query], dict]:
    path = _download_and_extract(name)
    docs = [
        _Doc(
            id=str(row["_id"]),
            text=f"{row.get('title', '')}\n{row.get('text', '')}".strip(),
        )
        for row in _load_jsonl(path / "corpus.jsonl")
    ]
    queries_raw = {str(row["_id"]): str(row.get("text", "")) for row in _load_jsonl(path / "queries.jsonl")}
    qrels_path = path / "qrels" / "test.tsv"
    if not qrels_path.exists():
        qrels_path = path / "qrels" / "train.tsv"
    qrels = _load_qrels(qrels_path)
    queries = [
        _Query(id=qid, text=queries_raw.get(qid, ""), relevant=relevant)
        for qid, relevant in qrels.items()
        if qid in queries_raw and queries_raw[qid].strip()
    ]
    stats = {
        "name": name,
        "docs": len(docs),
        "queries": len(queries),
        "qrels_pairs": sum(len(item.relevant) for item in queries),
        "source": _DATASETS[name],
    }
    return name, docs, queries, stats


def _ndcg_at(ranked: list[str], relevant: frozenset[str], k: int) -> float:
    dcg = 0.0
    for index, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0


VARIANTS = {
    "bm25": ("BM25 词法", 1.0, 0.0, 0.0, "weighted"),
    "a_lexical": ("A: BM25+标题+精确", 0.70, 0.15, 0.15, "weighted"),
    "pure": ("纯向量 Hashing", 0.0, 0.0, 0.0, "weighted"),
    "hybrid": ("混合 lexical=0.35", 0.35, 0.10, 0.10, "weighted"),
    "rrf": ("RRF 四路 0.35/0.10/0.10/0.45", 0.35, 0.10, 0.10, "rrf"),
    "rrf2": ("RRF 二路 0.50/0.50", 0.50, 0.00, 0.00, "rrf"),
    "rrf4": ("RRF 四路 0.35/0.10/0.10/0.45", 0.35, 0.10, 0.10, "rrf"),
}


async def evaluate_dataset(
    name: str,
    docs: list[_Doc],
    queries: list[_Query],
    embedder,
    *,
    variant_keys: list[str],
    index_root: Path,
) -> list[dict]:
    variants = [VARIANTS[key] for key in variant_keys]
    results = []
    for label, lexical, heading, exact, fusion in variants:
        reset_knowledge_base()
        index_dir = index_root / f"{name}-{label.replace(' ', '_').replace(':', '')}"
        if index_dir.exists():
            import shutil

            shutil.rmtree(index_dir, ignore_errors=True)
        index_dir.mkdir(parents=True, exist_ok=True)
        kb = configure_knowledge_base(
            embedder,
            chunk_size=500,
            overlap=50,
            index_dir=index_dir,
            lexical_weight=lexical,
            heading_weight=heading,
            exact_weight=exact,
            fusion=fusion,
            default_top_k=20,
            candidate_pool=100,
            dedupe_documents=True,
        )
        started = time.perf_counter()
        await kb.ingest_documents([(doc.id, doc.text) for doc in docs])
        index_seconds = time.perf_counter() - started

        matched = {k: 0 for k in KS}
        reciprocal: list[float] = []
        ndcg: list[float] = []
        p1_hits = 0
        latencies: list[float] = []
        total_relevant = 0
        for query in queries:
            total_relevant += len(query.relevant)
            query_started = time.perf_counter()
            hits = await kb.search_hits(query.text, top_k=20)
            latencies.append((time.perf_counter() - query_started) * 1000)
            ranked: list[str] = []
            seen: set[str] = set()
            for hit in hits:
                if hit.source and hit.source not in seen:
                    seen.add(hit.source)
                    ranked.append(hit.source)
            first = next((i + 1 for i, doc_id in enumerate(ranked) if doc_id in query.relevant), None)
            reciprocal.append(1.0 / first if first else 0.0)
            ndcg.append(_ndcg_at(ranked, query.relevant, 10))
            if ranked and ranked[0] in query.relevant:
                p1_hits += 1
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
                "recall": {k: round(matched[k] / total_relevant, 4) if total_relevant else 0.0 for k in KS},
                "p1": round(p1_hits / len(queries), 4) if queries else 0.0,
                "mrr10": round(statistics.mean(reciprocal), 4) if reciprocal else 0.0,
                "ndcg10": round(statistics.mean(ndcg), 4) if ndcg else 0.0,
                "latency_ms": common.summarize_ms(latencies),
            }
        )
    reset_knowledge_base()
    return results


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="scifact,nfcorpus")
    parser.add_argument(
        "--max-docs",
        type=int,
        default=0,
        help="0=全量；>0 时构造 qrels-preserving 子集（保留所有相关文档，再补干扰文档）",
    )
    parser.add_argument(
        "--variants",
        default="bm25",
        help="逗号分隔：bm25,a_lexical,pure,hybrid,rrf,rrf2,rrf4；rrf/rrf4=四路，rrf2=两路；全量 pure/hybrid 较慢",
    )
    parser.add_argument("--embedder", choices=("hashing", "env", "config"), default="hashing")
    args = parser.parse_args(argv)
    common.prepare_dirs()

    if args.embedder == "hashing":
        embedder = HashingEmbedder(256)
        embedder_kind = "HashingEmbedder(256) 离线（非语义，仅流程/基线）"
    elif args.embedder == "env":
        embedder = CachedEmbedder(embedder_from_env())
        embedder_kind = f"env 真实嵌入 {embedder.fingerprint()}"
    else:
        config = load_config()
        embedder = CachedEmbedder(build_embedder(config))
        embedder_kind = f"config 真实嵌入 {embedder.fingerprint()}"

    all_results = []
    stats = []
    for name in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        print(f"加载 BEIR {name} ...", flush=True)
        _, docs, queries, dataset_stats = load_dataset(name)
        if args.max_docs and len(docs) > args.max_docs:
            relevant_ids = {doc_id for query in queries for doc_id in query.relevant}
            selected_ids = set(relevant_ids)
            for doc in docs:
                if len(selected_ids) >= args.max_docs:
                    break
                selected_ids.add(doc.id)
            docs = [doc for doc in docs if doc.id in selected_ids]
            dataset_stats["docs"] = len(docs)
            dataset_stats["subset"] = f"qrels-preserving max_docs={args.max_docs}"
        stats.append(dataset_stats)
        print(
            f"{name}: {len(docs)} 文档 / {len(queries)} 查询 / "
            f"{dataset_stats['qrels_pairs']} 个 qrels 对",
            flush=True,
        )
        all_results.extend(
            await evaluate_dataset(
                name,
                docs,
                queries,
                embedder,
                variant_keys=[item.strip() for item in args.variants.split(",") if item.strip()],
                index_root=common.WORK_DIR / "beir-index",
            )
        )

    headers = ["数据集", "配置", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "P@1", "MRR@10", "nDCG@10", "P50", "片段"]
    rows = []
    for item in all_results:
        rows.append(
            [
                item["dataset"],
                item["variant"],
                common.percent(item["recall"][1]),
                common.percent(item["recall"][3]),
                common.percent(item["recall"][5]),
                common.percent(item["recall"][10]),
                common.percent(item["p1"]),
                f"{item['mrr10']:.3f}",
                f"{item['ndcg10']:.3f}",
                f"{item['latency_ms']['p50']:.1f}ms",
                str(item["chunks"]),
            ]
        )
    common.print_table(headers, rows)

    markdown = [
        "# 真实 BEIR 检索基准",
        "",
        f"- 嵌入：{embedder_kind}",
        f"- 本轮配置：{args.variants}",
        "- 数据：BEIR 官方 SciFact / NFCorpus；BM25 是真实词法基线，Hashing 向量是非语义基线。",
        "",
    ]
    for item in stats:
        markdown.append(
            f"- **{item['name']}**：{item['docs']} 文档、{item['queries']} 查询、"
            f"{item['qrels_pairs']} 个 qrels 对"
            + (f"；{item['subset']}" if item.get("subset") else "")
            + f"；来源 {item['source']}"
        )
    markdown.extend(
        [
            "",
            "| 数据集 | 配置 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | P@1 | MRR@10 | nDCG@10 | P50 | 片段 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    markdown.extend(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} | {row[9]} | {row[10]} |" for row in rows)
    markdown.extend(
        [
            "",
            "> 说明：BEIR qrels 是查询-文档级相关性；本基准按文档去重后计算 Recall/MRR/nDCG。",
            "> Hashing 向量只验证流程，不代表语义 embedding 质量；真实语义数字请用 `--embedder config`。",
        ]
    )
    json_path, md_path = common.save_report(
        "rag-beir",
        {"embedder": embedder_kind, "datasets": stats, "results": all_results},
        "\n".join(markdown) + "\n",
    )
    print(f"报告：{json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))