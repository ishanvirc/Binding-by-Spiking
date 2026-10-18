"""frozen copy of the scoring code so dev and held-out runs are scored the same way. don't edit."""
from __future__ import annotations

from .frozen_crit2 import (  # noqa: F401
    GO_BAR,
    LAT_FRAC_PRIMARY,
    FLAT_TOL,
    DENSE_GAPS,
    BOTTLENECK_CURVE_LEN,
    GRID,
    latency_fraction,
    lat90,
    bottleneck_signature,
    _unit_timecourse,
    make_bottleneck_set,
    crit2_latency_2b,
    _per_unit_lats,
    crit2_emergence_delta,
)
from .aggregate import (  # noqa: F401
    N_MIN_SEEDS,
    PLATEAU_K,
    DEAD_FRAC_CEILING,
    DELTA_SLOPE,
    DELTA_ORD,
    MAX_ID_CONV2,
    K_CONV2,
    CONV2_FLOOR,
    TASK_SUPPORT_MARGIN,
    PARITY_FRAC,
    CONTROL_REF,
    COSMETIC_MARGIN,
    crit1_aggregate,
    crit2_aggregate,
    real_win_verdict,
)

FROZEN_BASELINE_SHA = "5b641ee9a7751cf069cff8dea6580c004fccfaff"

__all__ = [
    "GO_BAR", "LAT_FRAC_PRIMARY", "FLAT_TOL", "DENSE_GAPS", "BOTTLENECK_CURVE_LEN", "GRID",
    "N_MIN_SEEDS", "PLATEAU_K", "DEAD_FRAC_CEILING", "FROZEN_BASELINE_SHA",
    "latency_fraction", "lat90", "bottleneck_signature", "_unit_timecourse",
    "make_bottleneck_set", "crit2_latency_2b", "_per_unit_lats", "crit2_emergence_delta",
    "crit1_aggregate", "crit2_aggregate", "real_win_verdict",
    "DELTA_SLOPE", "DELTA_ORD", "MAX_ID_CONV2", "K_CONV2", "CONV2_FLOOR",
    "TASK_SUPPORT_MARGIN", "PARITY_FRAC", "CONTROL_REF", "COSMETIC_MARGIN",
]
