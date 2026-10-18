# crit1 accuracy, convergence detector (0.85 bar = mollard 2026)
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

from ..common.config import DEFAULT

Coord = Tuple[int, int]


def wilson_interval(k: int, n: int, z: float = DEFAULT.metric.wilson_z) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom
    return (center - half, center + half)


def curve_tracing_accuracy(
    selected_endpoints: Sequence[Coord],
    target_endpoints: Sequence[Coord],
    *,
    return_ci: bool = False,
    z: float = DEFAULT.metric.wilson_z,
):
    # return_ci -> (acc, (lo, hi), n)
    sel = [tuple(x) for x in selected_endpoints]
    tgt = [tuple(x) for x in target_endpoints]
    if len(sel) != len(tgt):
        raise ValueError(f"length mismatch: {len(sel)} selected vs {len(tgt)} targets")
    n = len(tgt)
    if n == 0:
        raise ValueError("no trials to score")
    k = sum(1 for s, t in zip(sel, tgt) if s == t)
    acc = k / n
    if return_ci:
        return acc, wilson_interval(k, n, z), n
    return acc


def convergence_detector(
    block_accuracies: Sequence[float],
    threshold: float = DEFAULT.metric.accuracy_threshold,
    trials_per_block: Optional[int] = None,
) -> Dict[str, object]:
    # first block >= threshold
    block = None
    for i, acc in enumerate(block_accuracies):
        if acc >= threshold:
            block = i
            break
    converged = block is not None
    trials = None
    if converged and trials_per_block is not None:
        trials = (block + 1) * trials_per_block
    return {"converged": converged, "block": block, "trials_to_converge": trials}
