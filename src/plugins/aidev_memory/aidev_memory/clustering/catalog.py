"""目录规划分批、主题压缩分批与子主题成员分配。"""

from collections.abc import Sequence
from datetime import datetime
from heapq import nsmallest
from itertools import groupby

from .vectors import dbscan_cosine, dot, normalize, pairwise_rows, rank_by_centroid, similarity_rows, unit_vectors
from ..config import AlgorithmConfig
from ..models import CatalogPlanBatches, MemoryItem, TopicSplitAssignment

_TOPIC_SPLIT_MIN_CLUSTER_SIZE = 10
_TOPIC_COMPACT_DETAILS_SKIP_RATIO = 0.6


def _chunks(ids: list[str], size: int) -> list[list[str]]:
    """按给定顺序切批，保留不足一批的尾部。"""
    return [ids[start : start + size] for start in range(0, len(ids), size)]


def _pack_singletons(ids: list[str], vectors: dict[str, list[float]], size: int) -> list[list[str]]:
    """每批取剩余最小 ID 为种子，贪心选取与该种子最相似的孤立项。"""
    if size == 1:
        return [[mid] for mid in ids]
    remaining = {mid: index for index, mid in enumerate(ids)}
    rows = pairwise_rows(ids, vectors)
    batches = []
    for seed in ids:
        if not remaining:
            break
        scores = next(rows) if rows is not None else None
        if seed not in remaining:
            continue
        del remaining[seed]

        def distance(mid: str) -> tuple[float, str]:
            score = float(scores[remaining[mid]]) if scores is not None else dot(vectors[seed], vectors[mid])
            return -round(score, 12), mid

        nearest = nsmallest(size - 1, remaining, key=distance)
        for mid in nearest:
            del remaining[mid]
        batches.append([seed, *nearest])
    return batches


def _plan_batches(ids: list[str], vectors: dict[str, list[float]], config: AlgorithmConfig) -> list[list[str]]:
    """同池先按大簇优先、质心相似度降序切批，再处理孤立项与缺向量项。"""
    size = config.catalog_plan_batch_size
    if len(ids) <= size:
        return [ids] if ids else []
    valid = unit_vectors(vectors, ids)
    clusters, singletons = dbscan_cosine(valid, config.catalog_plan_cluster_sim_threshold)
    batches = []
    for cluster in sorted(clusters, key=lambda group: (-len(group), group[0])):
        batches.extend(_chunks(rank_by_centroid(cluster, valid, set()), size))
    batches.extend(_pack_singletons(singletons, valid, size))
    batches.extend(_chunks(sorted(set(ids) - valid.keys()), size))
    return batches


def cluster_memories_for_catalog(
    pending_records: Sequence[MemoryItem], vectors: dict[str, list[float]], config: AlgorithmConfig
) -> CatalogPlanBatches:
    """将待归类记忆分入普通池和画像池，分别无损分批。"""
    ordinary: list[str] = []
    profile: list[str] = []
    for record in pending_records:
        if record.type is None:
            raise ValueError("目录分池需要记忆类型 type")
        pool = profile if record.type == "user_profile" else ordinary
        pool.append(record.memory_id)
    return CatalogPlanBatches(
        ordinary_batches=_plan_batches(ordinary, vectors, config),
        profile_batches=_plan_batches(profile, vectors, config),
    )


def _balance_tail(batches: list[list[str]]) -> list[list[str]]:
    """尾批单条时从前批借一条，过滤无法合并的单条批次。"""
    if len(batches) >= 2 and len(batches[-1]) == 1 and len(batches[-2]) >= 3:
        batches[-1].insert(0, batches[-2].pop())
    return [batch for batch in batches if len(batch) >= 2]


def _chunk_by_week(ids: list[str], created: dict[str, datetime], size: int) -> list[list[str]]:
    """簇内按时间升序打包，优先保持同一 ISO 自然周的成员连续。"""
    ordered = sorted(ids, key=lambda mid: (created[mid], mid))
    batches: list[list[str]] = []
    current: list[str] = []
    for _, members in groupby(ordered, key=lambda mid: created[mid].isocalendar()[:2]):
        week = list(members)
        if current and len(current) + len(week) > size:
            batches.append(current)
            current = []
        if len(week) > size:
            batches.extend(_balance_tail(_chunks(week, size)))
        else:
            current.extend(week)
    if current:
        batches.append(current)
    return _balance_tail(batches)


def cluster_topic_memories_for_merge(
    topic_records: Sequence[MemoryItem], vectors: dict[str, list[float]], config: AlgorithmConfig
) -> list[list[str]]:
    """过滤超长明细项和无效向量，对同主题高相似成员按自然周分批合并。"""
    limit = int(config.fact_details_max_chars * _TOPIC_COMPACT_DETAILS_SKIP_RATIO)
    created: dict[str, datetime] = {}
    for record in topic_records:
        if record.body and len(record.body.details or "") > limit:
            continue
        if record.created_at is None:
            raise ValueError("主题合并分批需要创建时间 created_at")
        created[record.memory_id] = record.created_at
    valid = unit_vectors(vectors, created)
    clusters, _ = dbscan_cosine(valid, config.catalog_topic_merge_sim)
    batches = []
    for cluster in sorted(clusters, key=lambda group: (-len(group), group[0])):
        batches.extend(_chunk_by_week(cluster, created, config.catalog_topic_merge_batch_size))
    return batches


def assign_split_topic_members(
    member_ids: Sequence[str],
    member_vectors: dict[str, list[float]],
    prototype_a: Sequence[float],
    prototype_b: Sequence[float],
) -> TopicSplitAssignment:
    """按原型余弦相似度分配全员，平分或缺向量时归 A，两个子主题均达下限才接受。"""
    vec_a, vec_b = normalize(prototype_a), normalize(prototype_b)
    if vec_a is None or vec_b is None:
        return TopicSplitAssignment(accepted=False, group_a=[], group_b=[])
    vectors = unit_vectors(member_vectors, member_ids)
    scores = similarity_rows(list(vectors), vectors, [vec_a, vec_b])
    assigned_b = {mid for mid, (a, b) in zip(vectors, scores, strict=True) if b > a}
    group_a: list[str] = []
    group_b: list[str] = []
    for mid in member_ids:
        (group_b if mid in assigned_b else group_a).append(mid)
    accepted = min(len(group_a), len(group_b)) >= _TOPIC_SPLIT_MIN_CLUSTER_SIZE
    return TopicSplitAssignment(accepted=accepted, group_a=group_a, group_b=group_b)
