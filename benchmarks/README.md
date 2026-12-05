# benchmarks

给 RAG 检索与简历提供**可复现的量化数据**。不依赖 pytest，结果写到 `reports/`（JSON + Markdown）。

## 运行

```bash
# 全部（离线哈希嵌入，只验证流程与性能）
python mini_agent/benchmarks/run_all.py

# RAG：基础集 / harder 集 / 340 片段综合集
python mini_agent/benchmarks/rag_bench.py
python mini_agent/benchmarks/rag_bench.py --mode hard
python mini_agent/benchmarks/rag_bench.py --mode full

# 真实嵌入（读取 ~/.mini_agent 配置与钥匙串凭据）
python mini_agent/benchmarks/rag_bench.py --mode full --embedder config
# 或自行指定端点：--embedder env + OPENAI_BASE_URL / OPENAI_API_KEY / EMBEDDING_MODEL
```

其余基准：`context_bench.py`（上下文压缩 token）、`subagent_bench.py`（子代理并发/取消）、`checkpoint_bench.py`（文件回滚）、`feishu_bench.py`（飞书 CardKit 流式）、`recovery_bench.py`（工具/回合故障恢复）。

```bash
python mini_agent/benchmarks/feishu_bench.py
python mini_agent/benchmarks/recovery_bench.py
python mini_agent/benchmarks/rag_beir_bench.py --datasets scifact,nfcorpus --variants bm25
python mini_agent/benchmarks/rag_balanced_bench.py --doc-limit 600
```

## 指标口径

- `Recall@k = |Top-k ∩ Rel| / |Rel|`；`Rel` 是该查询**在语料中的全部相关文档**（不是“标注的期望引用数”，标注必须覆盖完整相关集）；
- `P@1`：首条是否相关；`P@5 = Top-5 中相关条数 / 5`——单相关查询上限只有 20%，准确率主看 `P@1`；
- `MRR`：首个相关结果的排名倒数，取 Top-5；
- `重复率@5`：Top-5 中“副本”来源占比（用于衡量去重）。

## 三种模式

| 模式 | 语料 | 查询 | 用途 |
| --- | --- | --- | --- |
| basic | 30 篇 / 60 片段 | 24 条 exact | 冒烟测试；指标饱和（全 100%） |
| hard | 310 篇 / 640 片段 | 40 条，含 exact/paraphrase/stuffing/dedupe | 早期对比，保留作回归 |
| full | 170 篇 / **340 片段** | 110 条 / 122 条期望引用 | 综合评测：exact 12、normal 24、semantic 12、keyword 6、multi 6、proper 10、code 10、numeric 20、confuser 10 |

`full` 集生成时用 `_build_chunks` 断言恰好 340 片段；`confuser` 是每个专名对应一篇“旧版/已废弃、编号相近、数值不同”的干扰文档。

## full 集实测（DashScope `text-embedding-v3`）

| 配置 | Recall@1 | Recall@3 | Recall@5 | P@1 | P@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 词法 | 71.3% | 89.3% | 91.0% | 79.1% | 20.2% | 0.833 |
| 纯向量 | 69.7% | 93.4% | 95.1% | 77.3% | 21.1% | 0.845 |
| 混合 0.35（加权） | 74.6% | 94.3% | **99.2%** | 82.7% | 22.0% | **0.888** |
| 混合 0.60（加权） | 71.3% | 91.0% | 98.4% | 79.1% | 21.8% | 0.858 |
| RRF 0.35 | 73.0% | 94.3% | 96.7% | 80.9% | 21.4% | 0.869 |
| **RRF 0.50** | **75.4%** | 91.8% | 97.5% | **83.6%** | 21.6% | 0.881 |
| RRF 0.65 | 75.4% | 89.3% | 92.6% | 83.6% | 20.5% | 0.867 |

分档 Recall@5 / P@1（混合 0.35 / BM25 / 纯向量）：`semantic` 91.7/16.7% · 16.7/0% · 91.7/91.7%；`numeric` 100/85% · 100/80% · 75/5%；`keyword` 100/33.3% · 100/0% · 100/100%；exact、normal、multi、proper、code、confuser 接近满分。

结论：单一检索方式都有硬伤——BM25 语义改写 P@1 0%，纯向量数字查询 P@1 5%；加权混合 0.35 综合最优（R@5 99.2%、MRR 0.888）。

## RRF 两阶段检索

实现（`agent/tools/knowledge.py`）：

1. **粗检索**：BM25 与向量余弦各自排序，各取前 `candidate_pool`（默认 50）名；
2. **RRF**：`score(d) = Σ_r weight_r / (rrf_k + rank_r(d))`，默认 `rrf_k=60`，权重取 `lexical_weight`（0.5 为等权）；
3. 按 RRF 分数截断到 top-k（**不再做 MMR 重排**）。

配置（`config.json` / `MiniConfig`）：

```json
{
  "knowledge_fusion": "rrf",
  "knowledge_candidate_pool": 50,
  "knowledge_rrf_k": 60
}
```

RRF 把**首条命中**抬高约 1pp（R@1 74.6→75.4、P@1 82.7→83.6），并显著改善 keyword（P@1 33.3→83.3%）与 proper（90→100%）；但粗检索截断 + 等权会让 R@5/MRR 略低于加权混合（99.2/0.888 → 97.5/0.881），semantic 档 R@5 也从 91.7% 掉到 75%。调参方向：`candidate_pool` 50→100、`rrf_k` 60→20、按场景调权重或路由。

## 飞书流式与故障恢复（2026-12-04）

`feishu_bench.py` 用 fake CardKit/IM（固定 10ms 延迟）模拟 20 条、每条 60 delta × 10 字符的回复：

| 场景 | CardKit 调用/条 | P50 | P95 | 说明 |
|---|---:|---:|---:|---|
| naive-normal（逐 delta） | 42.9 | 480.6ms | 501.3ms | 模拟优化前 |
| optimized-normal（5ms / 20 字符节流 + 最终帧去重） | 31.9 | 496.7ms | 499.9ms | 调用 -25.6%，P95 基本持平 |
| optimized-transient-retry（注入首次 429） | 24.9 | 606.3ms | 621.3ms | 20/20 重试成功 |
| optimized-hard-fallback（注入 400） | 2.0 | 896.2ms | 907.9ms | 20/20 只补尾部，重复字符 0.0 |
| naive-hard-fallback | 2.0 | 905.4ms | 918.4ms | 回退重发全文，重复字符 10.0 |

`recovery_bench.py` 覆盖 8 类故障 × 20 次，共 **160 次注入**：

- provider timeout / 429：100%
- 工具异常 / 工具超时 / 非法 JSON：100%
- 回合失败 / 取消（写文件后）：100%，文件恢复且侧效应上报
- checkpoint 备份失败：100%，写操作被拒绝，原文件不变

整体 **160/160 恢复，P95 最高 36.1ms**。

> 两个基准都是**编排层**数据；飞书延迟是 fake 注入，不是真实租户；恢复率的故障模式是预先设计的，不代表任意崩溃。

## 真实 BEIR 语料（2026-12-05，BM25）

`rag_beir_bench.py` 直接读取 BEIR 官方 SciFact / NFCorpus；qrels 为查询-文档级相关性，按文档去重后计算指标。

| 数据集 | 配置 | 文档 | 查询 | qrels 对 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | P@1 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SciFact | BM25 | 5,183 | 300 | 339 | 44.5% | 60.2% | 64.6% | 73.2% | 50.3% | 0.595 | 0.626 |
| SciFact | A: BM25+标题+精确 | 5,183 | 300 | 339 | 45.4% | 59.9% | 65.5% | 71.1% | 51.3% | 0.603 | 0.628 |
| NFCorpus | BM25 | 3,633 | 323 | 12,334 | 1.1% | 2.5% | 3.5% | 5.2% | 41.8% | 0.494 | 0.288 |

真实 embedding（SciFact qrels-preserving 1,000 文档子集）：

| 配置 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | P@1 | MRR@10 | nDCG@10 | P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25（同子集） | 56.6% | 71.7% | 78.2% | 83.2% | 64.0% | 0.720 | 0.745 | 7ms |
| 混合 lexical=0.35 | 61.1% | 76.1% | 80.8% | 87.6% | 69.0% | 0.761 | 0.785 | 191ms |
| RRF 二路 0.50 | 60.2% | 77.3% | 82.0% | 89.4% | 68.0% | 0.761 | 0.789 | 7ms |
| RRF 四路 0.35/0.10/0.10/0.45 | 57.5% | 77.0% | 83.2% | 89.7% | 65.0% | 0.746 | 0.779 | 193ms |

> 子集不是完整 5,183 文档 SciFact，Recall 不能与全量 BM25 直接横比。  
> 报告：`rag-beir-20261205-100113.md`（二路/加权）、`rag-beir-rrf4-20261205-104001.md`（四路 RRF）、`rag-beir-20261205-102057.md`（同子集 BM25）。

- 数据源：`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{scifact,nfcorpus}.zip`
- NFCorpus 的 Recall@10 低是因为平均 38 个相关文档/query，应同时看 P@1/MRR/nDCG。
- 本轮只跑 BM25；Hashing 向量不是语义 embedding，不能作为最终向量质量结论。

## 平衡集尝试（2026-12-05）

`rag_balanced_bench.py`：SciFact 500 query（train+test）+ ArguAna 500 query，真实 embedding，只比 BM25 / 纯向量 / RRF 二路：

| 数据集 | 配置 | R@5 | nDCG@10 | P@1 | P50 |
|---|---|---:|---:|---:|---:|
| SciFact | BM25 | 84.7% | 0.772 | 65.6% | 3.8ms |
| SciFact | 纯向量 | 88.7% | 0.830 | 74.2% | 206ms |
| SciFact | RRF 二路 | 90.0% | 0.844 | 75.0% | 16.5ms |
| ArguAna | BM25 | 77.2% | 0.588 | 29.2% | 15.6ms |
| ArguAna | 纯向量 | 88.2% | 0.689 | 40.4% | 204ms |
| ArguAna | RRF 二路 | 87.6% | 0.669 | 36.8% | 17.1ms |

**注意：SciFact 这 500 条并不是 BM25 占优，纯向量反而更高**；因此这不是真正的 50/50 平衡集。要得到 50/50，需要按 query 级别先测 BM25/向量胜负再抽样，而不是按数据集标签分。

### 500 query 选择尝试（2026-12-05）

`rag_balanced_select.py`：候选池 SciFact 500 + ArguAna 500，按 query 级 nDCG@10 差值选 250+250；两语料合并为 3,912 chunk；真实 embedding；RRF 四路。

| 配置 | R@5 | nDCG@10 | P@1 | P50 |
|---|---:|---:|---:|---:|
| BM25 | 72.7% | 0.578 | 34.0% | 8.9ms |
| 纯向量 | 82.9% | 0.708 | 50.8% | 10.5ms |
| RRF 四路 | 82.9% | 0.675 | 43.0% | 10.5ms |

**注意**：1,000 条候选池里真正 BM25 胜出的只有 152 条，所以 250 条“BM25 侧”里有 98 条只是相对差值最高、并非严格胜出。报告：`rag-balanced-500-20261205-140611.md`。

## 注意

- `HashingEmbedder` 是离线确定性实现，语义能力弱，只用于流程验证；质量结论必须用真实嵌入；
- 检索链路已移除 MMR（避免以 R@5 换多样性）；去重场景可另行在候选集上做后处理；
- 340 片段真实嵌入建索引约 33s（每篇文档一次请求），查询 P50：BM25 3.5ms、纯向量 217ms、混合/RRF 33ms；
- `.work/` 与 `reports/` 是运行产物，已在 `.gitignore` 中忽略。