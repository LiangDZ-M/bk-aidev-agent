"""聚类向量运算：优先使用 NumPy float64，未安装时使用纯 Python。"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations_with_replacement

try:
    import numpy as _np
except ImportError:
    _np = None

# 单块稠密相似度得分约 8 MiB，列数超过预算时至少计算一行。
_BLOCK_ELEMENTS = 1024 * 1024


def _matrix(rows: Sequence[Sequence[float]]) -> _np.ndarray:
    """按输入顺序构造连续矩阵，拒绝不等维的向量。"""
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("向量维度不一致")
    matrix = _np.asarray(rows, dtype=_np.float64)
    if matrix.ndim != 2:
        raise ValueError("向量必须为一维")
    return matrix


def _score_blocks(matrix: _np.ndarray, targets: _np.ndarray) -> Iterator[_np.ndarray]:
    """将左矩阵按行切块，避免大候选池一次生成完整的两两相似度矩阵。"""
    if matrix.shape[1] != targets.shape[1]:
        raise ValueError("向量维度不一致")
    step = max(1, _BLOCK_ELEMENTS // len(targets))
    for start in range(0, len(matrix), step):
        yield matrix[start : start + step] @ targets.T


def similarity_rows(
    ids: Sequence[str], vectors: dict[str, list[float]], targets: Sequence[Sequence[float]]
) -> Iterator[Sequence[float]]:
    """按指定顺序生成成员与各原型的余弦得分，输入均已单位化。"""
    if not ids or not targets:
        return
    if _np is not None:
        matrix = _matrix([vectors[mid] for mid in ids])
        for block in _score_blocks(matrix, _matrix(targets)):
            yield from block
    else:
        for mid in ids:
            yield [dot(vectors[mid], target) for target in targets]


def pairwise_rows(ids: Sequence[str], vectors: dict[str, list[float]]) -> Iterator[Sequence[float]] | None:
    """为孤立点分批提供矩阵行迭代器，纯 Python 路径只对仍待分配的点计算点积。"""
    if _np is None or not ids:
        return None
    matrix = _matrix([vectors[mid] for mid in ids])
    return (row for block in _score_blocks(matrix, matrix) for row in block)


def _numpy_unit(row: _np.ndarray) -> _np.ndarray | None:
    """按原算法的单向量二范数归一化，跳过无效行。"""
    if row.ndim != 1 or not _np.isfinite(row).all():
        return None
    norm = float(_np.linalg.norm(row))
    return row / norm if norm > 0 and math.isfinite(norm) else None


def normalize(vector: Sequence[float], *, use_numpy: bool = True) -> list[float] | None:
    """将向量单位化，空向量、零向量和非有限向量返回空值。"""
    if len(vector) == 0:
        return None
    if use_numpy and _np is not None:
        unit = _numpy_unit(_np.asarray(vector, dtype=_np.float64))
        return None if unit is None else unit.tolist()
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        return None
    return [float(value) / norm for value in vector]


def unit_vectors(vectors: dict[str, list[float]], ids: Iterable[str] | None = None) -> dict[str, list[float]]:
    """仅保留指定记忆中可单位化的向量。"""
    selected = vectors if ids is None else ids
    return {mid: unit for mid in selected if (unit := normalize(vectors.get(mid, ()))) is not None}


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """计算等维向量点积，单位向量的点积即余弦相似度。"""
    if len(a) != len(b):
        raise ValueError("向量维度不一致")
    if _np is not None:
        return float(_np.dot(_np.asarray(a, dtype=_np.float64), _np.asarray(b, dtype=_np.float64)))
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """计算原始向量的余弦相似度，任一向量无法单位化时返回零。"""
    left, right = normalize(a), normalize(b)
    if left is None or right is None:
        return 0.0
    return dot(left, right)


def centroid(ids: Sequence[str], vectors: dict[str, list[float]]) -> list[float] | None:
    """按给定顺序累加单位向量并归一化，空簇或相互抵消时返回空值。"""
    if not ids:
        return None
    if _np is not None:
        center = _numpy_unit(_matrix([vectors[mid] for mid in ids]).sum(axis=0))
        return None if center is None else center.tolist()
    totals = [0.0] * len(vectors[ids[0]])
    for mid in ids:
        vector = vectors[mid]
        if len(vector) != len(totals):
            raise ValueError("向量维度不一致")
        for index, value in enumerate(vector):
            totals[index] += value
    return normalize(totals)


def rank_by_centroid(ids: Sequence[str], vectors: dict[str, list[float]], seeds: set[str]) -> list[str]:
    """种子优先，再按质心相似度降序、记忆 ID 升序排列。"""
    if len(ids) <= 1:
        return list(ids)
    if _np is not None:
        matrix = _matrix([vectors[mid] for mid in ids])
        center = _numpy_unit(matrix.sum(axis=0))
        scores = (matrix @ center).tolist() if center is not None else [0.0] * len(ids)
    else:
        center = centroid(ids, vectors)
        scores = [dot(vectors[mid], center) if center is not None else 0.0 for mid in ids]
    by_id = dict(zip(ids, scores, strict=True))
    return sorted(ids, key=lambda mid: (mid not in seeds, -round(by_id[mid], 12), mid))


def deduplicate(ranked: list[str], vectors: dict[str, list[float]], threshold: float) -> list[str]:
    """按优先级贪心去重，只有保留的向量可以排除后续相似项。"""
    if len(ranked) <= 1:
        return ranked
    kept: list[str] = []
    if _np is None:
        for mid in ranked:
            if all(dot(vectors[mid], vectors[other]) < threshold for other in kept):
                kept.append(mid)
        return kept

    matrix = _matrix([vectors[mid] for mid in ranked])
    selected = _np.zeros(len(ranked), dtype=bool)
    offset = 0
    for block in _score_blocks(matrix, matrix):
        for index, row in enumerate(block, offset):
            if not _np.any((row[:index] >= threshold) & selected[:index]):
                selected[index] = True
                kept.append(ranked[index])
        offset += len(block)
    return kept


def _core_neighbors(
    ordered: list[str], vectors: dict[str, list[float]], threshold: float, min_samples: int
) -> dict[str, list[str] | bytes]:
    """只保存核心点的邻域；矩阵后端使用位图，按需展开，避免保存稠密 Python 对象图。"""
    if _np is not None and ordered:
        matrix = _matrix([vectors[mid] for mid in ordered])
        packed = {}
        offset = 0
        for block in _score_blocks(matrix, matrix):
            mask = block >= threshold
            for index in _np.flatnonzero(mask.sum(axis=1) >= min_samples):
                packed[ordered[offset + index]] = _np.packbits(mask[index]).tobytes()
            offset += len(block)
        return packed

    neighbors: dict[str, list[str]] = {mid: [] for mid in ordered}
    for left, right in combinations_with_replacement(ordered, 2):
        if dot(vectors[left], vectors[right]) >= threshold:
            neighbors[left].append(right)
            if left != right:
                neighbors[right].append(left)
    return {mid: group for mid, group in neighbors.items() if len(group) >= min_samples}


def dbscan_cosine(
    vectors: dict[str, list[float]], sim_threshold: float, min_samples: int = 2, *, ids: Sequence[str] | None = None
) -> tuple[list[list[str]], list[str]]:
    """按 ID 顺序对单位向量执行余弦 DBSCAN，返回各簇和未归属的噪声点。"""
    ordered = sorted(vectors if ids is None else ids)
    core = _core_neighbors(ordered, vectors, sim_threshold, min_samples)
    assigned: set[str] = set()
    clusters: list[list[str]] = []
    for mid in ordered:
        if mid in assigned or mid not in core:
            continue
        queue = deque([mid])
        assigned.add(mid)
        cluster = []
        while queue:
            current = queue.popleft()
            cluster.append(current)
            if current not in core:
                continue
            neighbors = core[current]
            if isinstance(neighbors, bytes):
                bits = _np.unpackbits(_np.frombuffer(neighbors, dtype=_np.uint8))
                neighbors = [ordered[i] for i in _np.flatnonzero(bits).tolist()]
            for neighbor in neighbors:
                if neighbor not in assigned:
                    assigned.add(neighbor)
                    queue.append(neighbor)
        clusters.append(sorted(cluster))
    return clusters, [mid for mid in ordered if mid not in assigned]
