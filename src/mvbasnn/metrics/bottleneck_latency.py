# crit2: before-bottleneck units enhance first, narrower gap delays only the after units
# lat90 primary, lat33 cross-check only, don't mix
# steps aren't ms, direction only
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats

from ..common.config import DEFAULT


def latency_fraction(timecourse: Sequence[float], frac: float) -> float:
    # first step at frac of its own max; nan if it never rises above 0
    tc = np.asarray(timecourse, dtype=float)
    if tc.size == 0:
        return float("nan")
    peak = float(tc.max())
    if peak <= 0.0:
        return float("nan")
    hits = np.nonzero(tc >= frac * peak)[0]
    return float(hits[0]) if hits.size else float("nan")


def lat90(timecourse: Sequence[float]) -> float:
    return latency_fraction(timecourse, DEFAULT.metric.lat_frac_primary)


def lat33(timecourse: Sequence[float]) -> float:
    return latency_fraction(timecourse, DEFAULT.metric.lat_frac_crosscheck)


def bottleneck_signature(
    lat_before_by_gap: Sequence[float],
    lat_after_by_gap: Sequence[float],
    gap_series: Sequence[float],
    flat_tol: float = 0.5,
) -> Dict[str, object]:
    # one mean lat90 per gap, any order; slopes in steps per px
    gaps = np.asarray(gap_series, dtype=float)
    lb = np.asarray(lat_before_by_gap, dtype=float)
    la = np.asarray(lat_after_by_gap, dtype=float)
    if not (gaps.shape == lb.shape == la.shape):
        raise ValueError("gap_series, lat_before_by_gap, lat_after_by_gap must align")
    if gaps.size < 2:
        raise ValueError("need >=2 gap conditions to estimate slopes")

    before_slope = float(stats.linregress(gaps, lb).slope)
    after_slope = float(stats.linregress(gaps, la).slope)

    widest = int(np.argmax(gaps))  # widest gap is the baseline
    ordering_holds = bool(la[widest] > lb[widest])
    selectivity_holds = bool(
        (abs(before_slope) <= flat_tol)
        and (after_slope < 0.0)
        and (after_slope < before_slope - flat_tol)
    )
    return {
        "before_slope": before_slope,
        "after_slope": after_slope,
        "ordering_holds": ordering_holds,
        "selectivity_holds": selectivity_holds,
        "passes": bool(ordering_holds and selectivity_holds),
    }
