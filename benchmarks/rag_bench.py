"""RAG 检索基准：基础 dev set 与 harder dev set（干扰/改写/冗余）对比。

用法：
    python mini_agent/benchmarks/rag_bench.py                     # 基础集（30 篇/24 问）
    python mini_agent/benchmarks/rag_bench.py --mode hard         # harder 集（300 篇/600+ 片段）
    python mini_agent/benchmarks/rag_bench.py --mode hard --embedder env   # 真实嵌入（简历数字用这个）

指标：Recall@1/3/5、MRR、多样性@5（去重后的来源占比）、检索 P50/P95、索引耗时。
hard 模式按 exact / paraphrase / dedupe 三类查询分别汇总。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
# 无条件前置：venv 的 .pth 已把仓库根目录加到 sys.path 末尾，旧版 mini_agent
# 会从 site-packages 抢先导入，必须把工作区提到最前面。
for _path in (str(BENCH_DIR), str(ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import common  # noqa: E402
from mini_agent.agent.tools.knowledge import (  # noqa: E402
    _build_chunks,
    configure_knowledge_base,
    reset_knowledge_base,
)
from mini_agent.config import load_config  # noqa: E402
from mini_agent.providers.embeddings import (  # noqa: E402
    HashingEmbedder,
    build_embedder,
    embedder_from_env,
)

KS = (1, 3, 5)
CHUNK_SIZE = 80
CHUNK_OVERLAP = 10


class CachedEmbedder:
    """复用同一批文本的向量：多个检索配置共享一次真实嵌入调用，省时省钱。"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.cache: dict[str, list[float]] = {}
        self.new_texts = 0
        self.model = getattr(inner, "model", type(inner).__name__)

    def fingerprint(self) -> str:
        return self.inner.fingerprint()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if missing:
            self.new_texts += len(missing)
            vectors = await self.inner.embed(missing)
            for text, vector in zip(missing, vectors):
                self.cache[text] = vector
        return [self.cache[text] for text in texts]



@dataclass(frozen=True)
class Citation:
    source: str
    contains: str = ""


@dataclass(frozen=True)
class Doc:
    source: str
    text: str


@dataclass(frozen=True)
class Query:
    id: str
    kind: str
    question: str
    expected: tuple[Citation, ...] = field(default_factory=tuple)


# ----------------------------------------------------------------------
# 基础 dev set（30 篇 / 24 问，单相关片段；用于验证流程）
# ----------------------------------------------------------------------
BASIC_TOPICS = [
    ("retention", "数据保留", "日志保留期", "天", [180, 90, 365, 30, 120], ["欧盟区", "中国区", "美国区", "日本区", "新加坡区"]),
    ("deploy", "部署规范", "发布副本数", "个", [3, 6, 2, 4, 8], ["订单服务", "支付服务", "搜索服务", "风控服务", "消息服务"]),
    ("quota", "接口限流", "每分钟配额", "次", [1200, 600, 3000, 240, 900], ["开放平台", "内部网关", "合作方接口", "移动端接口", "第三方回调"]),
    ("backup", "备份策略", "全量备份周期", "小时", [24, 12, 6, 48, 72], ["财务库", "用户库", "日志库", "指标库", "配置库"]),
    ("audit", "权限审计", "审计复核周期", "天", [7, 14, 30, 60, 90], ["生产账号", "运维账号", "外包账号", "测试账号", "只读账号"]),
    ("alert", "告警阈值", "错误率阈值", "‰", [5, 10, 2, 20, 15], ["核心链路", "边缘链路", "批处理任务", "同步任务", "异步任务"]),
]
BASIC_EXTRA = (
    "该配置经架构评审通过，并在季度演练中复核过；变更需要值班负责人和业务方共同确认，"
    "相关记录保存在配置仓库的分支历史里，口径以最新发布说明为准。"
)


def basic_dev_set() -> tuple[list[Doc], list[Query]]:
    docs: list[Doc] = []
    queries: list[Query] = []
    for topic, _title, field, unit, values, labels in BASIC_TOPICS:
        for label, value in zip(labels, values):
            source = f"docs/{topic}/{label}.md"
            docs.append(
                Doc(
                    source=source,
                    text=(
                        f"# {label}\n\n{label}的{field}为 {value} {unit}。"
                        f"本节说明 {label} 在{topic}相关流程中的要求与例外。{BASIC_EXTRA}"
                    ),
                )
            )
        for index, (label, value) in enumerate(zip(labels, values)):
            if index < 3:
                queries.append(
                    Query(
                        id=f"{topic}-direct-{index}",
                        kind="exact",
                        question=f"{label}的{field}是多少？",
                        expected=(Citation(f"docs/{topic}/{label}.md", f"{field}为 {value} {unit}"),),
                    )
                )
            elif index == 4:
                queries.append(
                    Query(
                        id=f"{topic}-reverse-{index}",
                        kind="exact",
                        question=f"哪个对象的{field}是 {value} {unit}？",
                        expected=(Citation(f"docs/{topic}/{label}.md", f"{label}的{field}为 {value} {unit}"),),
                    )
                )
    return docs, queries


# ----------------------------------------------------------------------
# harder dev set（300 篇 / 600+ 片段；改写 + 冗余副本）
# ----------------------------------------------------------------------
HARD_TOPICS = [
    ("retention", "数据保留", "保留期", "天", "欧盟区归档"),
    ("deploy", "部署规范", "副本数", "个", "订单服务发布"),
    ("quota", "接口限流", "每分钟配额", "次", "开放平台网关"),
    ("backup", "备份策略", "全量备份周期", "小时", "财务库备份"),
    ("audit", "权限审计", "复核周期", "天", "生产账号审计"),
    ("alert", "告警阈值", "错误率阈值", "‰", "核心链路告警"),
    ("routing", "流量路由", "灰度比例", "%", "搜索链路灰度"),
    ("archive", "长期归档", "归档保存年限", "年", "日志归档"),
    ("retry", "失败重试", "最大重试次数", "次", "支付回调重试"),
    ("scan", "安全扫描", "扫描间隔", "小时", "镜像扫描"),
]
HARD_BOILERPLATE = "变更需要值班负责人与业务方确认，记录保存在配置仓库，口径以最新发布说明为准。"
HARD_SUFFIXES = ["归档", "日志", "审计", "指标", "报表", "追踪", "同步", "备份", "快照", "清单", "台账", "看板", "月报", "周报", "日报", "明细", "汇总", "流水", "对账", "清算", "风控", "画像", "标签", "样本", "特征"]

LABEL_SYNONYMS = {
    "欧盟区": "欧洲站点",
    "订单服务": "下单服务",
    "开放平台": "公共开放门户",
    "财务库": "财务数据库",
    "生产账号": "线上账号",
    "核心链路": "主链路",
    "搜索链路": "检索链路",
    "支付回调": "付款回调",
    "镜像": "容器镜像",
    "网关": "访问闸道",
    "发布": "上线",
    "备份": "容灾",
    "告警": "报警",
    "灰度": "逐步放量",
    "重试": "重发",
    "扫描": "巡检",
    "归档": "存档",
    "日志": "记录",
    "审计": "稽核",
    "指标": "度量",
    "报表": "表单",
    "追踪": "跟踪",
    "明细": "细目",
    "同步": "对齐",
    "快照": "瞬时副本",
    "清单": "列表",
    "台账": "登记簿",
}
FIELD_SYNONYMS = {
    "保留期": "保存期限",
    "副本数": "实例数量",
    "每分钟配额": "每分钟请求上限",
    "全量备份周期": "全量备份间隔",
    "复核周期": "审计间隔",
    "错误率阈值": "报错比例阈值",
    "灰度比例": "灰度流量占比",
    "归档保存年限": "存档保留年数",
    "最大重试次数": "最多重试几次",
    "扫描间隔": "巡检间隔",
}


def _synonym(label: str) -> str:
    result = label
    for source, target in sorted(LABEL_SYNONYMS.items(), key=lambda item: -len(item[0])):
        result = result.replace(source, target)
    return result


def hard_dev_set() -> tuple[list[Doc], list[Query]]:
    docs: list[Doc] = []
    queries: list[Query] = []
    for topics_index, (topic, title, field, unit, prefix) in enumerate(HARD_TOPICS):
        values = [20 + index * 10 for index in range(25)]
        labels = [f"{prefix}{HARD_SUFFIXES[index]}" for index in range(25)]
        for label, value in zip(labels, values):
            code = f"{topic[:3].upper()}-{hashlib.sha1(label.encode()).hexdigest()[:3].upper()}"
            text = (
                f"# {label}\n{title}要求：{label}的{field}为 {value} {unit}，配置编号 {code}。"
                f"{HARD_BOILERPLATE}"
            )
            docs.append(Doc(source=f"docs/{topic}/{label}.md", text=text))
        # 前 5 个对象各造一份“副本”：内容相同、来源不同，用来测重复率
        for index in range(5):
            label = labels[index]
            value = values[index]
            code = f"{topic[:3].upper()}-{hashlib.sha1(label.encode()).hexdigest()[:3].upper()}"
            text = (
                f"# {label}\n{title}要求：{label}的{field}为 {value} {unit}，配置编号 {code}。"
                f"{HARD_BOILERPLATE}"
            )
            docs.append(Doc(source=f"docs/{topic}/{label}-副本.md", text=text))
        # exact：取未复制的对象，保证唯一正确答案
        label = labels[10]
        value = values[10]
        queries.append(
            Query(
                id=f"{topic}-exact",
                kind="exact",
                question=f"{label}的{field}是多少？",
                expected=(Citation(f"docs/{topic}/{label}.md", f"{field}为 {value} {unit}"),),
            )
        )
        # paraphrase：标签与字段都换成同义词，尽量不出现原文词元
        label = labels[2]
        value = values[2]
        queries.append(
            Query(
                id=f"{topic}-paraphrase",
                kind="paraphrase",
                question=f"{_synonym(label)}的{FIELD_SYNONYMS[field]}是多少？",
                expected=(Citation(f"docs/{topic}/{label}.md", f"{field}为 {value} {unit}"),),
            )
        )
        # dedupe：目标是“带副本”的对象，测 top-5 里的重复来源比例（去重收益点）
        label = labels[0]
        value = values[0]
        # 副本与原件内容一致，按“语料中的相关文档”口径，两者都计入分母
        queries.append(
            Query(
                id=f"{topic}-dedupe",
                kind="dedupe",
                question=f"{label}的{field}是多少？",
                expected=(
                    Citation(f"docs/{topic}/{label}.md", f"{field}为 {value} {unit}"),
                    Citation(f"docs/{topic}/{label}-副本.md", f"{field}为 {value} {unit}"),
                ),
            )
        )
        # stuffing：造一篇疯狂重复标签词的干扰文档（BM25 会被词频带偏，
        # 余弦相似度因为 L2 归一化更稳）——这是向量检索更擅长的场景
        label = labels[20]
        value = values[20]
        stuffed = f"docs/{topic}/{label}-堆砌.md"
        docs.append(
            Doc(
                source=stuffed,
                text=(
                    f"# {label}说明\n"
                    + (label * 30)
                    + f"（本段只是词频堆砌示例，不包含 {label} 的{field}正确数值。）"
                    + HARD_BOILERPLATE
                ),
            )
        )
        queries.append(
            Query(
                id=f"{topic}-stuffing",
                kind="stuffing",
                question=f"{label}的{field}是多少？",
                expected=(Citation(f"docs/{topic}/{label}.md", f"{field}为 {value} {unit}"),),
            )
        )
    return docs, queries


FULL_SUFFIXES = [
    "归档", "日志", "审计", "指标", "报表", "追踪", "同步", "备份", "快照",
    "清单", "台账", "看板", "月报", "周报", "日报",
]


def full_dev_set() -> tuple[list[Doc], list[Query]]:
    """340 片段综合集：exact / normal / semantic / keyword / multi / proper / code / numeric / confuser。

    语料：144 篇主题文档 × 2 片段 + 6 篇词频堆砌干扰 × 2 片段
    + 20 篇专有名词/迷惑文档 × 2 片段 = 340 片段。
    查询：原有 60 条 + 专有名词 10 + 编号 10 + 当前有效版本 10 + 数字 20 = 110 条。
    """
    docs: list[Doc] = []
    topics: list[tuple[str, str, str, str, list[str], list[int]]] = []
    for topic_index, (topic, title, field, unit, prefix) in enumerate(HARD_TOPICS):
        count = 15 if topic_index < 4 else 14
        labels: list[str] = []
        values: list[int] = []
        for index in range(count):
            label = f"{prefix}{FULL_SUFFIXES[index]}"
            value = 20 + index * 10
            code = f"{topic[:3].upper()}-{index + 1:03d}"
            text = (
                f"# {label}\n\n"
                f"{label}的{field}为 {value} {unit}，配置编号 {code}。"
                f"该配置用于{title}流程，变更前需要值班负责人复核。"
                "记录保存在配置仓库，口径以发布说明为准。"
            )
            docs.append(Doc(source=f"docs/{topic}/{label}.md", text=text))
            labels.append(label)
            values.append(value)
        topics.append((topic, title, field, unit, labels, values))

    # keyword 查询的堆砌干扰：重复目标标签 12 次，不含正确数值
    for topic_index in range(6):
        topic, _title, field, _unit, labels, _values = topics[topic_index]
        label = labels[3]
        docs.append(
            Doc(
                source=f"docs/{topic}/{label}-堆砌.md",
                text=(
                    f"# {label}说明\n"
                    + label * 12
                    + f"。本段为堆砌示例，不包含 {label} 的{field}正确数值。"
                ),
            )
        )

    queries: list[Query] = []
    for topic_index, (topic, _title, field, unit, labels, values) in enumerate(topics):
        # exact：12 条（全部主题 1 条 + 前 2 个主题再各 1 条）
        exact_indices = [1] + ([2] if topic_index < 2 else [])
        for index in exact_indices:
            queries.append(
                Query(
                    id=f"{topic}-exact-{index}",
                    kind="exact",
                    question=f"{labels[index]}的{field}是多少？",
                    expected=(Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}"),),
                )
            )
        # normal：24 条（每主题 2 条 + 前 4 个主题各 1 条）
        normal_indices = [4, 5] + ([6] if topic_index < 4 else [])
        for index in normal_indices:
            queries.append(
                Query(
                    id=f"{topic}-normal-{index}",
                    kind="normal",
                    question=f"你好，想确认一下{labels[index]}现在的{field}是多少？",
                    expected=(Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}"),),
                )
            )
        # semantic：12 条（前 6 个主题 × 2，标签与字段全部换成同义词）
        if topic_index < 6:
            for index in (9, 10):
                queries.append(
                    Query(
                        id=f"{topic}-semantic-{index}",
                        kind="semantic",
                        question=f"{_synonym(labels[index])}的{FIELD_SYNONYMS[field]}是多少？",
                        expected=(Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}"),),
                    )
                )
        # keyword：6 条，目标是带堆砌干扰的对象
        if topic_index < 6:
            index = 3
            queries.append(
                Query(
                    id=f"{topic}-keyword-{index}",
                    kind="keyword",
                    question=f"{labels[index]}的{field}是多少？",
                    expected=(Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}"),),
                )
            )
        # multi：6 条，每条 3 个相关对象，召回按逐引用统计
        if topic_index < 6:
            indices = (9, 10, 11)
            question = "、".join(labels[index] for index in indices) + f"的{field}分别是多少？"
            expected = tuple(
                Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}")
                for index in indices
            )
            queries.append(
                Query(id=f"{topic}-multi", kind="multi", question=question, expected=expected)
            )

    # ---- 专有名词 / 数字 / 迷惑文档（新增 20 篇文档 = 40 片段 + 50 条查询） ----
    entities = [
        ("Project ATLAS", "ATLAS", "alerts"),
        ("Project ORION", "ORION", "orion"),
        ("星火计划", "SPARK", "spark"),
        ("天穹系统", "SKY", "sky"),
        ("Nebula-7", "NEBULA", "nebula"),
        ("Kestrel-3", "KESTREL", "kestrel"),
        ("海燕平台", "PETREL", "petrel"),
        ("Falcon-9", "FALCON", "falcon"),
        ("极光引擎", "AURORA", "aurora"),
        ("Aurora-2", "AURORA2", "aurora2"),
    ]
    for index, (name, slug, topic) in enumerate(entities):
        value = 180 + index * 10
        code = f"{slug}-2026-{index + 1:02d}"
        docs.append(
            Doc(
                source=f"docs/entities/{slug}.md",
                text=(
                    f"# {name}\n\n"
                    f"{name}（配置编号 {code}）当前有效的保留期为 {value} 天。"
                    f"该配置是 {name} 的唯一生效版本，变更前需要负责人复核。"
                    "记录保存在发布仓库，口径以最新说明为准。"
                ),
            )
        )
        confuser_value = value + 45
        docs.append(
            Doc(
                source=f"docs/entities/{slug}-旧版.md",
                text=(
                    f"# {name}（旧版）\n\n"
                    f"{name} 旧版（配置编号 {code}9）的保留期为 {confuser_value} 天。"
                    "该配置已废弃，仅作历史参考，请勿据此执行。"
                    "旧版文档保留在归档仓库，新的执行以发布说明为准。"
                ),
            )
        )
        queries.append(
            Query(
                id=f"entity-name-{index}",
                kind="proper",
                question=f"{name}的保留期是多少？",
                expected=(Citation(f"docs/entities/{slug}.md", f"保留期为 {value} 天"),),
            )
        )
        queries.append(
            Query(
                id=f"entity-code-{index}",
                kind="code",
                question=f"配置编号 {code} 的保留期是多少？",
                expected=(Citation(f"docs/entities/{slug}.md", f"保留期为 {value} 天"),),
            )
        )
        queries.append(
            Query(
                id=f"entity-current-{index}",
                kind="confuser",
                question=f"{name} 当前有效版本的保留期是多少？",
                expected=(Citation(f"docs/entities/{slug}.md", f"保留期为 {value} 天"),),
            )
        )

    # 数字查询：每个主题取 2 个对象，按“数值 + 字段”定位唯一文档
    for topic_index, (topic, _title, field, unit, labels, values) in enumerate(topics):
        for index in (2, 8):
            queries.append(
                Query(
                    id=f"{topic}-numeric-{index}",
                    kind="numeric",
                    question=f"{field}是 {values[index]} {unit} 的对象是哪个？",
                    expected=(Citation(f"docs/{topic}/{labels[index]}.md", f"{field}为 {values[index]} {unit}"),),
                )
            )

    chunks = sum(len(_build_chunks(doc.text, CHUNK_SIZE, CHUNK_OVERLAP)) for doc in docs)
    if chunks != 340:
        raise RuntimeError(f"full dev set 期望 340 片段，实际 {chunks}")
    return docs, queries


# ----------------------------------------------------------------------
# 执行与统计
# ----------------------------------------------------------------------
def _hit_matches(citation: Citation, hit: dict) -> bool:
    """判定一条命中的片段是否覆盖某条期望引用。

    规则：来源路径一致（先比完整相对路径，退化为文件名比较，兼容不同根目录），
    且 ``contains`` 出现在片段的 ``heading + 正文`` 里（不是只看 240 字预览，
    避免长片段把事实截断后误判为未命中）。
    """
    actual = str(hit.get("source") or "").replace("\\", "/").strip("/")
    expected = citation.source.replace("\\", "/").strip("/")
    if actual != expected and Path(actual).name != Path(expected).name:
        return False
    if not citation.contains:
        return True
    haystack = f"{hit.get('heading') or ''}\n{hit.get('text') or ''}"
    return citation.contains in haystack


async def evaluate(
    docs: list[Doc],
    queries: list[Query],
    lexical: float,
    embedder,
    expected_chunks: int | None = None,
    fusion: str = "weighted",
) -> dict:
    reset_knowledge_base()
    kb = configure_knowledge_base(
        embedder,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        lexical_weight=lexical,
        fusion=fusion,
    )
    index_started = time.perf_counter()
    for doc in docs:
        await kb.ingest(doc.text, source=doc.source, replace_source=True)
    index_seconds = time.perf_counter() - index_started
    if expected_chunks is not None and len(kb) != expected_chunks:
        raise RuntimeError(f"片段数不符合预期：{len(kb)} != {expected_chunks}")

    overall = {
        "matched": {k: 0 for k in KS},
        "precision_sum": {k: 0.0 for k in KS},
        "reciprocal": [],
        "latency": [],
        "returned": 0,
        "matched_returned": 0,
        "distinct": 0,
        "duplicates": 0,
    }
    by_kind: dict[str, dict] = {}
    expected_total = 0
    for query in queries:
        started = time.perf_counter()
        hits = await kb.search_hits(query.question, top_k=max(KS))
        overall["latency"].append((time.perf_counter() - started) * 1000)
        ranked = [
            {"source": hit.source or "", "text": hit.text, "heading": hit.heading}
            for hit in hits[: max(KS)]
        ]
        flags = [any(_hit_matches(item, hit) for item in query.expected) for hit in ranked]
        expected_total += len(query.expected)
        overall["returned"] += len(ranked)
        overall["matched_returned"] += sum(1 for flag in flags if flag)
        overall["distinct"] += len({hit["source"] for hit in ranked})
        overall["duplicates"] += sum(1 for hit in ranked if "副本" in hit["source"])
        # 逐条期望引用计算最早命中排名：每条期望引用在 top-k 内出现即记 1，
        # 因此 Recall@k = Σ命中引用数 / Σ期望引用数（多引用查询也成立）。
        first_ranks: list[int] = []
        for item in query.expected:
            rank = next(
                (
                    index + 1
                    for index, hit in enumerate(ranked)
                    if _hit_matches(item, hit)
                ),
                None,
            )
            if rank is not None:
                first_ranks.append(rank)
        overall["reciprocal"].append(1.0 / min(first_ranks) if first_ranks else 0.0)

        kind_bucket = by_kind.setdefault(
            query.kind,
            {
                "matched": {k: 0 for k in KS},
                "precision_sum": {k: 0.0 for k in KS},
                "total": 0,
                "reciprocal": [],
                "distinct": 0,
                "returned": 0,
                "duplicates": 0,
            },
        )
        kind_bucket["total"] += len(query.expected)
        kind_bucket["distinct"] += len({hit["source"] for hit in ranked})
        kind_bucket["returned"] += len(ranked)
        kind_bucket["duplicates"] += sum(1 for hit in ranked if "副本" in hit["source"])
        kind_bucket["reciprocal"].append(1.0 / min(first_ranks) if first_ranks else 0.0)
        for k in KS:
            hits_k = sum(1 for rank in first_ranks if rank <= k)
            overall["matched"][k] += hits_k
            kind_bucket["matched"][k] += hits_k
            topk = flags[:k]
            precision = sum(1 for flag in topk if flag) / max(1, len(topk))
            overall["precision_sum"][k] += precision
            kind_bucket["precision_sum"][k] += precision

    def pack(
        matched: dict[int, int],
        precision_sum: dict[int, float],
        total: int,
        reciprocal: list[float],
        distinct: int,
        returned: int,
        duplicates: int,
    ) -> dict:
        queries_count = len(reciprocal)
        return {
            "recall": {k: round(matched[k] / total, 4) if total else 0.0 for k in KS},
            "precision": {
                k: round(precision_sum[k] / queries_count, 4) if queries_count else 0.0
                for k in KS
            },
            "mrr": round(statistics.mean(reciprocal), 4) if reciprocal else 0.0,
            "diversity_at_5": round(distinct / returned, 4) if returned else 0.0,
            "duplicate_rate": round(duplicates / returned, 4) if returned else 0.0,
            "queries": queries_count,
        }

    return {
        "index_seconds": round(index_seconds, 3),
        "chunks": len(kb),
        "overall": pack(
            overall["matched"],
            overall["precision_sum"],
            expected_total,
            overall["reciprocal"],
            overall["distinct"],
            overall["returned"],
            overall["duplicates"],
        ),
        "latency_ms": common.summarize_ms(overall["latency"]),
        "by_kind": {
            kind: pack(
                bucket["matched"],
                bucket["precision_sum"],
                bucket["total"],
                bucket["reciprocal"],
                bucket["distinct"],
                bucket["returned"],
                bucket["duplicates"],
            )
            for kind, bucket in by_kind.items()
        },
    }


VARIANTS = [
    ("BM25 词法", 1.0, "weighted"),
    ("纯向量", 0.0, "weighted"),
    ("混合 lexical=0.35", 0.35, "weighted"),
    ("混合 lexical=0.60", 0.60, "weighted"),
    ("RRF 0.35", 0.35, "rrf"),
    ("RRF 0.50", 0.50, "rrf"),
    ("RRF 0.65", 0.65, "rrf"),
]


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("basic", "hard", "full"), default="basic")
    parser.add_argument("--embedder", choices=("hashing", "env", "config"), default="hashing")
    args = parser.parse_args(argv)
    common.prepare_dirs()

    expected_chunks: int | None = None
    if args.mode == "full":
        docs, queries = full_dev_set()
        expected_chunks = 340
        kinds = [
            "exact", "normal", "semantic", "keyword", "multi",
            "proper", "code", "numeric", "confuser",
        ]
    elif args.mode == "hard":
        docs, queries = hard_dev_set()
        kinds = ["exact", "paraphrase", "stuffing", "dedupe"]
    else:
        docs, queries = basic_dev_set()
        kinds = ["exact"]
    print(
        f"模式：{args.mode}；dev set：{len(docs)} 篇文档、"
        f"{len(queries)} 条查询、{sum(len(q.expected) for q in queries)} 条期望引用"
    )

    if args.embedder == "hashing":
        shared_embedder = HashingEmbedder(256)
        embedder_kind = "HashingEmbedder(256) 离线（非语义，仅流程验证）"
    elif args.embedder == "env":
        shared_embedder = CachedEmbedder(embedder_from_env())
        embedder_kind = f"env 真实嵌入 {shared_embedder.fingerprint()}"
    else:
        config = load_config()
        shared_embedder = CachedEmbedder(build_embedder(config))
        embedder_kind = f"config 真实嵌入 {shared_embedder.fingerprint()}"

    print(f"嵌入：{embedder_kind}")
    print()

    results = []
    for label, lexical, fusion in VARIANTS:
        before = getattr(shared_embedder, "new_texts", None)
        result = await evaluate(
            docs,
            queries,
            lexical,
            shared_embedder,
            expected_chunks=expected_chunks,
            fusion=fusion,
        )
        if before is not None:
            result["new_embeddings"] = shared_embedder.new_texts - before
        results.append({"variant": label, **result})

    headers = [
        "配置", "Recall@1", "Recall@3", "Recall@5", "P@1", "P@5", "MRR", "P50", "P95", "索引", "片段",
    ]
    rows = []
    for item in results:
        overall = item["overall"]
        rows.append(
            [
                item["variant"],
                common.percent(overall["recall"][1]),
                common.percent(overall["recall"][3]),
                common.percent(overall["recall"][5]),
                common.percent(overall["precision"][1]),
                common.percent(overall["precision"][5]),
                f"{overall['mrr']:.3f}",
                f"{item['latency_ms']['p50']:.1f}ms",
                f"{item['latency_ms']['p95']:.1f}ms",
                f"{item['index_seconds']:.2f}s",
                str(item["chunks"]),
            ]
        )
    common.print_table(headers, rows)

    if results and "new_embeddings" in results[0]:
        print()
        print(
            "嵌入新增文本数（缓存未命中）："
            + "，".join(f"{item['variant']} {item['new_embeddings']}" for item in results)
        )
        print(
            f"（语料共 {sum(len(_build_chunks(doc.text, CHUNK_SIZE, CHUNK_OVERLAP)) for doc in docs)} 个片段、"
            f"{len(queries)} 条查询；纯向量/混合会额外嵌入查询，BM25 只嵌入文档）"
        )

    print()
    print("按查询类型（Recall@5 / P@1）：")
    kind_rows = []
    for kind in kinds:
        cells = [kind]
        for item in results:
            bucket = item["by_kind"].get(kind)
            cells.append(
                "—"
                if bucket is None
                else (
                    f"{common.percent(bucket['recall'][5])} / "
                    f"{common.percent(bucket['precision'][1])}"
                )
            )
        kind_rows.append(cells)
    common.print_table(["类型"] + [item["variant"] for item in results], kind_rows)

    markdown = [
        "# RAG 检索基准",
        "",
        f"- 模式：{args.mode}",
        f"- dev set：{len(docs)} 篇文档、{len(queries)} 条查询、"
        f"{sum(len(q.expected) for q in queries)} 条期望引用",
        f"- 嵌入：{embedder_kind}",
        "",
        "| 配置 | Recall@1 | Recall@3 | Recall@5 | P@1 | P@5 | MRR | P50 | P95 | 索引耗时 | 片段数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        overall = item["overall"]
        markdown.append(
            f"| {item['variant']} | {common.percent(overall['recall'][1])} | "
            f"{common.percent(overall['recall'][3])} | {common.percent(overall['recall'][5])} | "
            f"{common.percent(overall['precision'][1])} | {common.percent(overall['precision'][5])} | "
            f"{overall['mrr']:.3f} | {item['latency_ms']['p50']:.1f}ms | "
            f"{item['latency_ms']['p95']:.1f}ms | {item['index_seconds']:.2f}s | {item['chunks']} |"
        )
    markdown.extend(
        [
            "",
            "## 按查询类型（Recall@5 / P@1）",
            "",
            "| 类型 | " + " | ".join(item["variant"] for item in results) + " |",
            "| --- | " + " | ".join("---" for _ in results) + " |",
        ]
    )
    for row in kind_rows:
        markdown.append("| " + " | ".join(row) + " |")

    json_path, md_path = common.save_report(
        f"rag-{args.mode}",
        {
            "mode": args.mode,
            "dev_set": {
                "docs": len(docs),
                "queries": len(queries),
                "expected": sum(len(q.expected) for q in queries),
            },
            "embedder": embedder_kind,
            "results": results,
        },
        "\n".join(markdown) + "\n",
    )
    print()
    print(f"报告：{json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))


