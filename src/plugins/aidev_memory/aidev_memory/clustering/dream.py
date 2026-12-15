"""使用平台召回的活跃源和向量构建同域、跨域证据组。"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations

from .vectors import centroid, dbscan_cosine, deduplicate, dot, rank_by_centroid, similarity_rows, unit_vectors
from ..config import AlgorithmConfig
from ..models import DreamSourceGroup


def _refine_cluster(cluster: list[str], vectors: dict[str, list[float]], config: AlgorithmConfig) -> list[list[str]]:
    """细分大簇，按细分时的固定质心将噪声归入满足粗聚阈值的最近子簇。"""
    if len(cluster) <= config.dream_in_domain_refine_min_size:
        return [cluster]
    subclusters, noise = dbscan_cosine(
        vectors, config.dream_in_domain_refine_sim_threshold, config.dream_in_domain_min_samples, ids=cluster
    )
    if not subclusters:
        return [cluster]
    if not noise:
        return subclusters
    centers = {
        index: center for index, group in enumerate(subclusters) if (center := centroid(group, vectors)) is not None
    }
    if not centers:
        return subclusters
    rows = similarity_rows(noise, vectors, list(centers.values()))
    for mid, scores in zip(noise, rows, strict=True):
        best_index = None
        best_score = config.dream_in_domain_sim_threshold
        for index, score in zip(centers, scores, strict=True):
            # 并列时沿用原算法的最后一个达标子簇。
            if score >= best_score:
                best_index, best_score = index, score
        if best_index is not None:
            subclusters[best_index].append(mid)
    return subclusters


def _dedup_and_cap(
    cluster: list[str], seeds: set[str], vectors: dict[str, list[float]], config: AlgorithmConfig
) -> list[str]:
    """优先保留种子并折叠近重复项，超限时按去重后的质心重新排序截断。"""
    ranked = rank_by_centroid(cluster, vectors, seeds)
    kept = deduplicate(ranked, vectors, config.dream_in_domain_dedup_sim_threshold)
    limit = config.dream_in_domain_max_group_size
    if len(kept) > limit:
        kept = rank_by_centroid(kept, vectors, seeds)[:limit]
    return kept


def cluster_in_domain_sources(
    seed_memory_ids: Sequence[str], pool_vectors: dict[str, list[float]], config: AlgorithmConfig
) -> list[DreamSourceGroup]:
    """对全类型活跃源正文向量做两阶段聚类，输出含本轮种子的同域证据组。"""
    vectors = unit_vectors(pool_vectors)
    seeds = set(seed_memory_ids) & vectors.keys()
    if not seeds or len(vectors) < config.dream_min_sources:
        return []
    clusters, _ = dbscan_cosine(vectors, config.dream_in_domain_sim_threshold, config.dream_in_domain_min_samples)
    groups = []
    for coarse in clusters:
        for cluster in _refine_cluster(coarse, vectors, config):
            if seeds.isdisjoint(cluster):
                continue
            kept = _dedup_and_cap(cluster, seeds, vectors, config)
            if len(kept) >= config.dream_min_sources:
                groups.append(
                    DreamSourceGroup(
                        derive_mode="in_domain", target_types=["user_profile", "experience"], sources=sorted(kept)
                    )
                )
    return groups


def _cross_pair(
    left: str,
    right: str,
    behavior: dict[str, list[float]],
    content: dict[str, list[float]],
    config: AlgorithmConfig,
) -> bool:
    """判断两条不同经验的单位向量是否同时满足跨域严格阈值。"""
    return (
        left != right
        and dot(behavior[left], behavior[right]) > config.dream_cross_behavior_min_sim
        and dot(content[left], content[right]) < config.dream_cross_content_max_sim
    )


def has_cross_pair(
    ids: Sequence[str],
    behavior_vectors: dict[str, list[float]] | None,
    content_vectors: dict[str, list[float]] | None,
    config: AlgorithmConfig,
) -> bool:
    """检查指定经验支撑源中是否存在任意一对有效跨域证据，忽略缺失或无效向量。"""
    if not behavior_vectors or not content_vectors:
        return False
    behavior = unit_vectors(behavior_vectors, dict.fromkeys(ids))
    content = unit_vectors(content_vectors, behavior)
    return any(_cross_pair(left, right, behavior, content, config) for left, right in combinations(content, 2))


def cluster_cross_domain_experiences(
    seed_memory_ids: Sequence[str],
    seed_neighbors: Mapping[str, Sequence[str]],
    behavior_vectors: dict[str, list[float]],
    content_vectors: dict[str, list[float]],
    config: AlgorithmConfig,
) -> list[DreamSourceGroup]:
    """对经验种子及其行为近邻构建跨域碰撞图，按连通分量首个种子的行为相似度截断。"""
    seeds = set(seed_memory_ids)
    ids = seeds.union(mid for seed in seeds for mid in seed_neighbors.get(seed, ()))
    behavior = unit_vectors(behavior_vectors, ids)
    content = unit_vectors(content_vectors, behavior)
    edges: dict[str, set[str]] = defaultdict(set)
    for seed in sorted(seeds & content.keys()):
        for mid in seed_neighbors.get(seed, ()):
            if mid in content and _cross_pair(seed, mid, behavior, content, config):
                edges[seed].add(mid)
                edges[mid].add(seed)

    groups = []
    visited: set[str] = set()
    for seed in sorted(seeds & edges.keys()):
        if seed in visited:
            continue
        component: set[str] = set()
        stack = [seed]
        while stack:
            mid = stack.pop()
            if mid not in component:
                component.add(mid)
                stack.extend(edges[mid] - component)
        visited.update(component)
        neighbors = sorted(component - {seed}, key=lambda mid: (-dot(behavior[seed], behavior[mid]), mid))
        sources = [seed, *neighbors[: config.dream_cross_domain_max_group_size - 1]]
        if len(sources) >= config.dream_min_sources:
            groups.append(DreamSourceGroup(derive_mode="cross_domain", target_types=["experience"], sources=sources))
    return groups
