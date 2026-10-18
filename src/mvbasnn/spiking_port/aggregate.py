# seed aggregation + win check on top of frozen_crit2, numpy only
# crit1 = per-seed min (not mean) + plateau; crit2 = majority of clean seeds
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

GO_BAR = 0.85
N_MIN_SEEDS = 5
PLATEAU_K = 4  # last K dev evals all >= GO_BAR, no peak-then-collapse
DEAD_FRAC_CEILING = 0.2  # per population, at every gap

# DELTA_* above gamma2=0 identity spread (after_slope 1.6448, ordering_margin 0.6951)
DELTA_SLOPE = 2.0
DELTA_ORD = 1.0
MAX_ID_CONV2 = 0.237  # max identity-init conv2_max over seeds 0-2 (0.18695, 0.22086, 0.23706)
K_CONV2 = 2
CONV2_FLOOR = MAX_ID_CONV2 * K_CONV2  # 0.474, necessary not sufficient
TASK_SUPPORT_MARGIN = 0.333  # mean |substrate_rate - identity_rate| over before+after units, > 1/T_sub = 0.167
PARITY_FRAC = 0.10  # discrete-action divergence on trials the substrate gets right
# (3d) 90th pct of above-floor random-conv controls, not max
CONTROL_REF = 0.11
COSMETIC_MARGIN = 0.20


def _stable_plateau(block_accs: Sequence[float], k: int = PLATEAU_K, bar: float = GO_BAR) -> bool:
    accs = list(block_accs)
    if len(accs) < k:
        return False
    return bool(min(accs[-k:]) >= bar)


def crit1_aggregate(seed_results: List[Dict], *, go_bar: float = GO_BAR,
                    n_min_seeds: int = N_MIN_SEEDS, plateau_k: int = PLATEAU_K) -> Dict:
    # seed_results: final_acc, block_accs (dev evals) per seed
    finals = [float(r["final_acc"]) for r in seed_results]
    plateaus = [_stable_plateau(r.get("block_accs", []), plateau_k, go_bar) for r in seed_results]
    per_seed_crit1_pass = [bool(f >= go_bar and pl) for f, pl in zip(finals, plateaus)]  # real_win_verdict needs the vector
    enough = len(seed_results) >= n_min_seeds
    per_seed_min = float(min(finals)) if finals else float("nan")
    crit1_pass = bool(enough and finals and per_seed_min >= go_bar and all(plateaus))
    reasons = []
    if not enough:
        reasons.append(f"<{n_min_seeds} seeds")
    if not (finals and per_seed_min >= go_bar):
        reasons.append("per-seed min < GO_BAR")
    if not all(plateaus):
        reasons.append("a seed has no stable plateau")
    return {"crit1_pass": crit1_pass, "n_seeds": len(seed_results), "enough_seeds": enough,
            "per_seed_min_final": per_seed_min,
            "per_seed_mean_final": float(np.mean(finals)) if finals else float("nan"),
            "plateau_ok_by_seed": plateaus, "per_seed_crit1_pass": per_seed_crit1_pass,
            "reason": "pass" if crit1_pass else "fail: " + "; ".join(reasons)}


def crit2_aggregate(per_seed_crit2: List[Dict], *, dead_ceiling: float = DEAD_FRAC_CEILING) -> Dict:
    # one crit2_latency_2b dict per seed
    def _clean(c: Dict) -> bool:
        if not c.get("evaluable"):
            return False
        if float(c.get("nonconvergent_frac", 1.0)) != 0.0:
            return False
        dead = list(c.get("dead_before_frac", [1.0])) + list(c.get("dead_after_frac", [1.0]))
        if dead and max(dead) >= dead_ceiling:
            return False
        return bool(c.get("passes"))

    flags = [_clean(c) for c in per_seed_crit2]
    n = len(per_seed_crit2)
    majority = (n // 2) + 1
    n_clean = int(sum(flags))
    return {"crit2_emerges": bool(n >= 1 and n_clean >= majority),
            "n_seeds": n, "n_clean": n_clean, "majority_threshold": majority,
            "clean_by_seed": flags}


def real_win_verdict(crit1_agg: Dict, per_seed_crit2_emerge: List[bool], feature_divergence: Dict,
                     *, effective_comparisons: int = 0, held_out_confirmed: bool = False) -> Dict:
    # every seed, not a majority. no ablation clause, gamma2=0 identity already solves the task
    n = int(crit1_agg.get("n_seeds", 0))
    enough = n >= N_MIN_SEEDS
    c1_vec = list(crit1_agg.get("per_seed_crit1_pass", []))
    c2_vec = list(per_seed_crit2_emerge or [])
    per_seed_ok = bool(len(c1_vec) == n and len(c2_vec) == n and n >= 1
                       and all(c1_vec) and all(c2_vec))
    clause12 = bool(enough and per_seed_ok)
    conv2 = feature_divergence.get("conv2_max")
    tsd = feature_divergence.get("task_support_mean_div")
    parity = feature_divergence.get("parity_div_frac")
    cosm = feature_divergence.get("cosmetic_control_margin")
    clause3a = bool(conv2 is not None and float(conv2) >= CONV2_FLOOR)
    clause3b = bool(tsd is not None and float(tsd) >= TASK_SUPPORT_MARGIN)
    clause3c = bool(parity is not None and float(parity) >= PARITY_FRAC)
    cosmetic_evaluable = (COSMETIC_MARGIN is not None and CONTROL_REF is not None)
    clause3d = bool(cosmetic_evaluable and cosm is not None
                    and float(cosm) >= CONTROL_REF + float(COSMETIC_MARGIN))
    clauses = {"crit1_and_crit2_per_seed": clause12, "conv2_floor_3a": clause3a,
               "task_support_3b": clause3b, "parity_3c": clause3c, "cosmetic_control_3d": clause3d}
    n_pass = int(sum(clauses.values()))
    all_clauses = all(clauses.values())
    is_win = bool(all_clauses and held_out_confirmed)
    if not cosmetic_evaluable:
        label = "not scorable: (3d) control margin not frozen yet"
    elif is_win:
        label = f"win [held-out confirmed, effective_comparisons={effective_comparisons}]"
    elif all_clauses and not held_out_confirmed:
        label = "provisional win [dev eval only, held-out pending]"
    else:
        label = f"partial ({n_pass}/5 clauses)"
    return {"real_win": is_win, "clauses": clauses, "n_clauses_passed": n_pass,
            "effective_comparisons": int(effective_comparisons),
            "held_out_confirmed": bool(held_out_confirmed),
            "feature_divergence": {"conv2_max": (None if conv2 is None else float(conv2)),
                                   "task_support_mean_div": (None if tsd is None else float(tsd)),
                                   "parity_div_frac": (None if parity is None else float(parity)),
                                   "cosmetic_control_margin": (None if cosm is None else float(cosm))},
            "label": label}
