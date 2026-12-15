"""纯计算聚类与分配的阈值、排序和分批回归测试。"""

from datetime import UTC, datetime, timedelta

import pytest
from aidev_memory.clustering import (
    assign_split_topic_members,
    cluster_cross_domain_experiences,
    cluster_in_domain_sources,
    cluster_memories_for_catalog,
    cluster_topic_memories_for_merge,
)
from aidev_memory.clustering.dream import has_cross_pair
from aidev_memory.clustering.vectors import cosine
from aidev_memory.config import AlgorithmConfig
from aidev_memory.models import MemoryBody, MemoryItem


def test_cosine_normalization_and_invalid_vectors() -> None:
    assert cosine([3, 4], [-2, 0]) == pytest.approx(-0.6)
    for invalid in ([], [0, 0], [float("nan"), 1], [1, float("inf")]):
        assert cosine(invalid, [1, 0]) == 0.0
    with pytest.raises(ValueError, match="维度"):
        cosine([1], [1, 0])


def test_in_domain_seed_priority_and_centroid_cap() -> None:
    vectors = {
        "a": [2, 0],
        "b": [4, 3],
        "c": [0, 1],
        "d": [-1, 0],
        "e": [-4, -3],
        "z": [1, 0],
        "zero": [0, 0],
    }
    config = AlgorithmConfig(dream_in_domain_max_group_size=2)
    (group,) = cluster_in_domain_sources(["z", "z", "zero"], vectors, config)
    assert group.derive_mode == "in_domain"
    assert group.target_types == ["user_profile", "experience"]
    assert group.sources == ["b", "z"]
    assert not cluster_in_domain_sources(["zero", "missing"], vectors, config)
    assert not cluster_in_domain_sources(["z"], {"z": [2, 0], "a": [1, 0]}, config)


def test_in_domain_refinement_threshold_and_equidistant_noise() -> None:
    # 两个镜像子簇通过 n 连成粗簇；细分时 n 为噪声，与两个质心等距。
    vectors = {
        "a": [60, 72, 35],
        "b": [60, 72, -35],
        "c": [60, -72, 35],
        "d": [60, -72, -35],
        "n": [1, 0, 0],
    }
    coarse = AlgorithmConfig(dream_in_domain_refine_min_size=5)
    refined = AlgorithmConfig(dream_in_domain_refine_min_size=4)
    (group,) = cluster_in_domain_sources(["c", "a"], vectors, coarse)
    assert group.sources == ["a", "b", "c", "d", "n"]
    groups = cluster_in_domain_sources(["c", "a"], vectors, refined)
    assert [group.sources for group in groups] == [["a", "b"], ["c", "d", "n"]]


def test_in_domain_empty_refinement_keeps_coarse_cluster() -> None:
    vectors = {"a": [1, 0], "b": [3, 4]}
    config = AlgorithmConfig(dream_in_domain_refine_min_size=1, dream_in_domain_sim_threshold=0.6)
    (group,) = cluster_in_domain_sources(["a"], vectors, config)
    assert group.sources == ["a", "b"]
    assert not cluster_in_domain_sources(["a"], vectors, AlgorithmConfig(dream_in_domain_min_samples=3))


def test_cross_domain_strict_thresholds_and_valid_pairs() -> None:
    config = AlgorithmConfig(dream_cross_behavior_min_sim=0.8)
    behavior = {"a": [2, 0], "b": [4, 3], "c": [1, 0], "d": [5, 0], "e": [1, 0]}
    content = {"a": [1, 0], "b": [0, 1], "c": [3, 4], "d": [0, 2], "e": [0, 0]}
    assert not has_cross_pair(["a", "b"], behavior, content, config)
    assert not has_cross_pair(["a", "c"], behavior, content, config)
    assert not has_cross_pair(["a", "a", "e", "missing"], behavior, content, config)
    assert has_cross_pair(["a", "c", "d"], behavior, content, config)
    assert not cluster_cross_domain_experiences(["a"], {"a": ["b", "c", "e"]}, behavior, content, config)


def test_cross_domain_component_order_and_cap() -> None:
    neighbors = {"a": ["a", "c", "x"], "c": ["d"]}
    behavior = {"a": [1, 0], "c": [4, 3], "d": [3, 4], "x": [3, 0]}
    content = {"a": [1, 0], "c": [0, 1], "d": [1, 0], "x": [0, 1]}
    (group,) = cluster_cross_domain_experiences(["c", "a"], neighbors, behavior, content, AlgorithmConfig())
    assert group.derive_mode == "cross_domain"
    assert group.target_types == ["experience"]
    assert group.sources == ["a", "x", "c", "d"]
    config = AlgorithmConfig(dream_cross_domain_max_group_size=2)
    (capped,) = cluster_cross_domain_experiences(["c", "a"], neighbors, behavior, content, config)
    assert capped.sources == ["a", "x"]


def test_catalog_batches_keep_clusters_noise_and_missing_vectors_separate() -> None:
    records = [MemoryItem(memory_id=mid, type="fact") for mid in "jacfhgdi"]
    records.extend([MemoryItem(memory_id="b", type="experience"), MemoryItem(memory_id="p", type="user_profile")])
    vectors = {
        "a": [4, 3, 0, 0, 0],
        "b": [4, -3, 0, 0, 0],
        "c": [1, 0, 0, 0, 0],
        "d": [0, 0, 1, 0, 0],
        "f": [0, 0, 0, 1, 0],
        "g": [0, 0, 1, 0, 3],
        "h": [0, 0, 0, 0, 0],
        "p": [1, 0],
        "other": [1],
    }
    result = cluster_memories_for_catalog(records, vectors, AlgorithmConfig(catalog_plan_batch_size=2))
    assert result.ordinary_batches == [["c", "a"], ["b"], ["d", "g"], ["f"], ["h", "i"], ["j"]]
    assert result.profile_batches == [["p"]]


def test_catalog_small_pool_preserves_order() -> None:
    records = [MemoryItem(memory_id=mid, type="user_profile") for mid in ("z", "a")]
    result = cluster_memories_for_catalog(records, {}, AlgorithmConfig())
    assert result.profile_batches == [["z", "a"]]
    assert not result.ordinary_batches


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        ([0, 2, 7, 8, 9, 14], [["0", "1"], ["2", "3", "4", "5"]]),
        ([0, 1, 2, 3, 4], [["0", "1", "2"], ["3", "4"]]),
        ([0, 1, 2, 3, 7], [["0", "1", "2"], ["3", "4"]]),
    ],
)
def test_merge_by_week_and_rebalance_tail(days: list[int], expected: list[list[str]]) -> None:
    monday = datetime(2024, 12, 30, tzinfo=UTC)
    records = [
        MemoryItem(memory_id=str(index), created_at=monday + timedelta(days=day)) for index, day in enumerate(days)
    ]
    vectors = {record.memory_id: [1, 0] for record in records}
    config = AlgorithmConfig(catalog_topic_merge_batch_size=4)
    assert cluster_topic_memories_for_merge(records[::-1], vectors, config) == expected


def test_merge_skips_only_overlong_details_and_unclustered_items() -> None:
    created = datetime(2026, 1, 1, tzinfo=UTC)
    records = [
        MemoryItem(memory_id=mid, created_at=created, type="fact", body=MemoryBody(content=mid, details="字" * size))
        for mid, size in zip("abcde", [6, 5, 7, 3, 1], strict=True)
    ]
    vectors = {"a": [1, 0], "b": [4, 3], "c": [1, 0], "d": [0, 1]}
    assert cluster_topic_memories_for_merge(records, vectors, AlgorithmConfig(fact_details_max_chars=10)) == [
        ["a", "b"]
    ]


def test_split_requires_ten_per_group_and_assigns_ties_and_missing_to_a() -> None:
    group_a = ["tie", "missing", "zero", *(f"a{i}" for i in range(7))]
    group_b = [f"b{i}" for i in range(10)]
    vectors = {mid: [1, 0] for mid in group_a[3:]}
    vectors.update({mid: [0, 1] for mid in group_b})
    vectors.update({"tie": [1, 1], "zero": [0, 0]})
    ids = group_b + group_a
    result = assign_split_topic_members(ids, vectors, [2, 0], [0, 5])
    assert result.accepted
    assert result.group_a == group_a
    assert result.group_b == group_b
    assert not assign_split_topic_members(ids[:-1], vectors, [2, 0], [0, 5]).accepted
    assert not assign_split_topic_members(ids, vectors, [0, 0], [0, 5]).accepted
