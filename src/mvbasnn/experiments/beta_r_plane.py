# -*- coding: utf-8 -*-
"""beta x drive/floor ratio plane: is r* the same in every beta row?
V_th(beta, r) = V_th*(beta) / r so floor = I_cal / r. A plane, B refines each row, C gain axis. 2-3 h a phase.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import time
import argparse
import subprocess
import dataclasses as dc
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))
_REPO = _HERE.parents[2]

from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig  # noqa: E402
from mvbasnn.spiking_port.spiking_unit import agc_setpoint_from_fI  # noqa: E402
from mvbasnn.experiments.carrier_exchange import measure_warm_currents  # noqa: E402
# same scorer and pooling as the rheobase run
from mvbasnn.experiments.floor_and_repairs import (  # noqa: E402
    measure_arm, floor_analytic, floor_measured, _pool as pool_seed_rows)

PREREG_PATH = "prereg/phase-diagram-prereg-v2.md"  # not in the repo
PREREG_COMMIT = "0e6e3767872a7d99ec694664b30987a738fd0c27"

# control gain and I_cal come from here
RHEOBASE_ARTIFACT = _HERE.parents[2] / "results" / "floor_and_repairs.json"

# on the pooled strict-win fraction
PASS_FRACTION = 0.60
FAIL_FRACTION = 0.40
SCORED_QUANTITY = "endpoint_restricted_strict_wins"
PASS, FAIL, INDETERMINATE = "PASS", "FAIL", "INDETERMINATE"

PHASE_A_BETAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00]
# one ratio list, each beta row derives its own V_th list from it
PHASE_A_RATIOS = [1.0, 2.0, 2.8, 3.4, 3.8, 4.2, 5.0, 6.0, 8.0]
# "CONTROL" -> control gain from the artifact
PHASE_C_GAINS_SPEC = [0.15, 0.25, "CONTROL", 0.40, 0.60, 0.80, 1.00]
PHASE_B_N_INSERTS = 3
REGISTERED_SEEDS = [0, 1, 2]
REGISTERED_N_PER_SEED = 200

# rheobase V_th/gain arm bracket at beta 0.25, rechecked from the artifact
COMMITTED_ARMS_RATIO_BRACKET = (3.47, 4.17)

# list points whose achieved ratio is off nominal by more than this
ACHIEVED_RATIO_REPORT_TOL = 0.01


# verdict per point, strict wins and n only
def verdict_from_counts(strict_wins_total, n_total,
                        pass_fraction: float = PASS_FRACTION,
                        fail_fraction: float = FAIL_FRACTION) -> str:
    n = int(n_total)
    w = float(strict_wins_total)
    if n <= 0:
        raise ValueError("n_total must be positive, got %r"
                         % (n_total,))
    if not (0.0 <= float(fail_fraction) < float(pass_fraction) <= 1.0):
        raise ValueError("need 0 <= fail < pass <= 1, got fail=%r pass=%r"
                         % (fail_fraction, pass_fraction))
    if w >= float(pass_fraction) * n:
        return PASS
    if w <= float(fail_fraction) * n:
        return FAIL
    return INDETERMINATE


def verdict_self_test() -> Dict:
    cases: List[Dict] = []

    def chk(w, n, expect, pf=PASS_FRACTION, ff=FAIL_FRACTION, why=""):
        got = verdict_from_counts(w, n, pf, ff)
        cases.append({"strict_wins_total": w, "n_total": n, "pass_fraction": pf,
                      "fail_fraction": ff, "expected": expect, "got": got,
                      "ok": got == expect, "why": why})
        if got != expect:
            raise AssertionError("verdict_from_counts(%r, %r, %r, %r) = %s, expected %s"
                                 % (w, n, pf, ff, got, expect))

    # n = 3 x 200
    chk(360, 600, PASS, why="on the pass threshold")
    chk(359, 600, INDETERMINATE, why="one below pass")
    chk(241, 600, INDETERMINATE, why="one above fail")
    chk(240, 600, FAIL, why="on the fail threshold")
    chk(600, 600, PASS, why="all wins")
    chk(0, 600, FAIL, why="control arm shape")
    # 0.6*n not representable
    chk(2, 3, PASS, why="0.6*3 = 1.7999999999999998")
    chk(1, 3, FAIL, why="0.4*3 = 1.2000000000000002")
    chk(0, 3, FAIL)
    chk(6, 10, PASS)
    chk(5, 10, INDETERMINATE)
    chk(4, 10, FAIL)
    chk(300, 600, INDETERMINATE, why="registered pair")
    chk(300, 600, PASS, pf=0.50, ff=0.10, why="other pair")

    refusals = []
    for bad_n in (0, -1):
        try:
            verdict_from_counts(0, bad_n)
            raise AssertionError("n_total=%r not refused" % (bad_n,))
        except ValueError as exc:
            refusals.append({"n_total": bad_n, "raised": "ValueError"})
    for pf, ff in ((0.40, 0.60), (0.60, 0.60)):
        try:
            verdict_from_counts(1, 10, pf, ff)
            raise AssertionError("thresholds (%r, %r) not refused" % (pf, ff))
        except ValueError as exc:
            refusals.append({"pass_fraction": pf, "fail_fraction": ff, "raised": "ValueError"})

    return {"refusals": refusals,
            "n_cases": len(cases), "all_ok": all(c["ok"] for c in cases),
            "verdict": "PASS" if all(c["ok"] for c in cases) else "FAIL"}


# beta = 1: (1 - beta) is 0 in both the floor and V_th*, own branch
def branch_of(beta: float) -> str:
    # same test as floor_analytic
    return "degenerate_beta_ge_1" if float(beta) >= 1.0 else "general"


def v_th_star(drive: float, beta: float, t_sub: int) -> float:
    """V_th at which floor == drive: I (1 - beta**T) / (1 - beta), I*T at beta = 1"""
    ii, b, t = float(drive), float(beta), int(t_sub)
    if b >= 1.0:
        return ii * t
    return ii * (1.0 - b ** t) / (1.0 - b)


def v_th_for_ratio(beta: float, ratio: float, drive: float, t_sub: int) -> float:
    r = float(ratio)
    if not r > 0.0:
        raise ValueError("ratio must be positive; got %r" % (ratio,))
    return v_th_star(drive, beta, t_sub) / r


def degenerate_branch_limit_check(cfg0: SpikingLoopConfig, drive: float = 1.0,
                                  epsilons: Sequence[float] = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
                                  slack: float = 3.0) -> Dict:
    # general vs beta = 1 forms as beta -> 1. rel gap ~ eps*(T-1)/2, so slack 3 is tight;
    # eps >= 1e-6, below that 1 - beta**T eats the mantissa
    t = int(cfg0.lif_n_steps)
    vth = float(cfg0.lif_v_threshold)
    deg_floor = floor_analytic(dc.replace(cfg0, lif_tau_mem=1.0))
    deg_pred = v_th_star(drive, 1.0, t)
    exact = {"beta": 1.0, "branch": branch_of(1.0),
             "floor_degenerate_form": deg_floor, "floor_v_th_over_t_sub": vth / t,
             "floor_forms_identical": deg_floor == vth / t,
             "prediction_degenerate_form": deg_pred, "prediction_drive_x_t_sub": drive * t,
             "prediction_forms_identical": deg_pred == drive * t}
    if not exact["floor_forms_identical"]:
        raise AssertionError("floor at beta=1 is %r, expected V_th/T_sub = %r" % (deg_floor, vth / t))
    if not exact["prediction_forms_identical"]:
        raise AssertionError("prediction at beta=1 is %r, expected I*T_sub = %r" % (deg_pred, drive * t))

    rows: List[Dict] = []
    for eps in epsilons:
        beta = 1.0 - float(eps)
        gen_floor = floor_analytic(dc.replace(cfg0, lif_tau_mem=beta))
        gen_pred = v_th_star(drive, beta, t)
        rf = abs(gen_floor - deg_floor) / abs(deg_floor)
        rp = abs(gen_pred - deg_pred) / abs(deg_pred)
        tol = float(slack) * float(eps)
        rows.append({"eps": eps, "beta": beta, "branch": branch_of(beta),
                     "floor_general_form": gen_floor, "floor_rel_gap": rf,
                     "prediction_general_form": gen_pred, "prediction_rel_gap": rp,
                     "tolerance": tol, "within_tolerance": bool(rf <= tol and rp <= tol)})
        if not (rf <= tol and rp <= tol):
            raise AssertionError("beta=1-%g: floor gap %.3e / prediction gap %.3e exceed %.3e"
                                 % (eps, rf, rp, tol))
    for a, b in zip(rows, rows[1:]):
        if not (b["floor_rel_gap"] < a["floor_rel_gap"] and
                b["prediction_rel_gap"] < a["prediction_rel_gap"]):
            raise AssertionError("gap is not decreasing between eps=%g and eps=%g"
                                 % (a["eps"], b["eps"]))
    return {"exact_at_beta_1": exact, "limit_rows": rows, "slack": float(slack),
            "drive_used": float(drive), "t_sub": t,
            "verdict": "PASS"}


def grid_step_position(ratio: float, grid: Sequence[float] = PHASE_A_RATIOS) -> float:
    """fractional index on the (non-uniform) ratio grid; past the ends the end slope is extended"""
    g = sorted(float(x) for x in grid)
    if len(g) < 2:
        raise ValueError("need two grid points, got %r" % (grid,))
    r = float(ratio)
    if r <= g[0]:
        return (r - g[0]) / (g[1] - g[0])
    if r >= g[-1]:
        return float(len(g) - 1) + (r - g[-1]) / (g[-1] - g[-2])
    for i in range(len(g) - 1):
        if g[i] <= r <= g[i + 1]:
            return float(i) + (r - g[i]) / (g[i + 1] - g[i])
    raise ValueError("unreachable: %r" % (ratio,))


# reference V_th rows for 4 of the 9 betas, compared as strings
PREREG_V_TH_TABLE = {
    0.05: ("0.6579", ["0.658", "0.329", "0.235", "0.193", "0.173", "0.157", "0.132", "0.110", "0.082"]),
    0.25: ("0.8331", ["0.833", "0.417", "0.298", "0.245", "0.219", "0.198", "0.167", "0.139", "0.104"]),
    0.50: ("1.2305", ["1.230", "0.615", "0.439", "0.362", "0.324", "0.293", "0.246", "0.205", "0.154"]),
    1.00: ("3.7500", ["3.750", "1.875", "1.339", "1.103", "0.987", "0.893", "0.750", "0.625", "0.469"]),
}


def ratio_grid_self_test(i_cal: Optional[float] = None, t_sub: int = 6) -> Dict:
    if i_cal is None:
        try:
            ii = float(registered_calibration_drive())
        except (OSError, KeyError, ValueError, TypeError) as exc:
            # no I_cal, no grid
            raise SystemExit("cannot read I_cal from %s (%s)" % (RHEOBASE_ARTIFACT, exc))
    else:
        ii = float(i_cal)
    cfg0 = SpikingLoopConfig()
    rows: List[Dict] = []
    worst = 0.0
    for beta in PHASE_A_BETAS:
        for r in PHASE_A_RATIOS:
            vth = v_th_for_ratio(beta, r, ii, t_sub)
            fl = floor_analytic(dc.replace(cfg0, lif_tau_mem=float(beta), lif_v_threshold=vth,
                                           lif_n_steps=int(t_sub)))
            recovered = ii / fl
            rel = abs(recovered - r) / r
            worst = max(worst, rel)
            rows.append({"beta": beta, "ratio_nominal": r, "v_th": vth, "floor_analytic": fl,
                         "floor_expected_i_cal_over_r": ii / r,
                         "ratio_recovered_from_calibration_drive": recovered,
                         "rel_error": rel, "branch": branch_of(beta)})
    if worst > 1e-9:
        raise AssertionError("grid round trip off, worst rel error %.3e" % worst)

    table_cases: List[Dict] = []
    for beta, (vs_str, col_strs) in sorted(PREREG_V_TH_TABLE.items()):
        got_vs = "%.4f" % v_th_star(ii, beta, t_sub)
        got_cols = ["%.3f" % v_th_for_ratio(beta, r, ii, t_sub) for r in PHASE_A_RATIOS]
        ok = (got_vs == vs_str and got_cols == col_strs)
        table_cases.append({"beta": beta, "prereg_v_th_star": vs_str, "derived_v_th_star": got_vs,
                            "prereg_v_ths": col_strs, "derived_v_ths": got_cols, "ok": ok})
        if not ok:
            raise AssertionError("beta=%r: V_th* %s vs %s, row %r vs %r"
                                 % (beta, got_vs, vs_str, got_cols, col_strs))

    pos_cases = []
    for i, r in enumerate(PHASE_A_RATIOS):
        p = grid_step_position(r)
        pos_cases.append({"ratio": r, "position": p, "expected": float(i),
                          "ok": abs(p - i) < 1e-12})
        if abs(p - i) >= 1e-12:
            raise AssertionError("grid point %r sits at position %r, expected %r" % (r, p, i))
    mid = 0.5 * (PHASE_A_RATIOS[3] + PHASE_A_RATIOS[4])
    p_mid = grid_step_position(mid)
    pos_cases.append({"ratio": mid, "position": p_mid, "expected": 3.5,
                      "ok": abs(p_mid - 3.5) < 1e-12})
    if abs(p_mid - 3.5) >= 1e-12:
        raise AssertionError("midpoint at position %r, expected 3.5" % p_mid)

    return {"calibration_drive_used": ii, "t_sub": int(t_sub),
            "n_grid_points_checked": len(rows),
            "worst_relative_ratio_error": worst,
            "round_trip_rows": rows,
            "verdict": "PASS"}


# phase B rule and boundary intervals, ratio units
def bracket_for_row(ratios: Sequence[float], verdicts: Sequence[str]) -> Optional[Dict]:
    """lowest adjacent PASS/FAIL pair in ascending ratio (FAIL below, PASS above, either order).
    no decided pair: first differing pair, the INDETERMINATE point and its neighbours. None if flat."""
    v = [float(x) for x in ratios]
    d = list(verdicts)
    if len(v) != len(d):
        raise ValueError("ratios and verdicts must be the same length")
    order = sorted(range(len(v)), key=lambda i: v[i])
    v = [v[i] for i in order]
    d = [d[i] for i in order]

    decided = [i for i in range(len(d) - 1)
               if {d[i], d[i + 1]} == {FAIL, PASS}]
    changes = [i for i in range(len(d) - 1) if d[i] != d[i + 1]]
    if decided:
        i = decided[0]
        return {"kind": "lowest_decided_pair", "lo": v[i], "hi": v[i + 1],
                "lo_verdict": d[i], "hi_verdict": d[i + 1],
                "spans": "%s_to_%s" % (d[i].lower(), d[i + 1].lower()),
                "edge_clamped": False,
                "n_decided_pairs_in_row": len(decided), "all_decided_indices": decided,
                "n_changes_in_row": len(changes), "all_change_indices": changes}
    if not changes:
        return None
    i = changes[0]
    j = i if d[i] == INDETERMINATE else i + 1
    lo_i, hi_i = j - 1, j + 1
    clamped = False
    if lo_i < 0:
        lo_i, clamped = 0, True
    if hi_i > len(v) - 1:
        hi_i, clamped = len(v) - 1, True
    return {"kind": "fallback_indeterminate_point_and_neighbours", "lo": v[lo_i], "hi": v[hi_i],
            "indeterminate_at": v[j], "lo_verdict": d[lo_i], "hi_verdict": d[hi_i],
            "edge_clamped": clamped,
            "n_decided_pairs_in_row": 0, "all_decided_indices": [],
            "n_changes_in_row": len(changes), "all_change_indices": changes}


def inserts_between(lo: float, hi: float, k: int = PHASE_B_N_INSERTS) -> List[float]:
    # k = 3 gives the quarter points
    lo, hi, k = float(lo), float(hi), int(k)
    if not hi > lo:
        raise ValueError("bracket must be increasing; got lo=%r hi=%r" % (lo, hi))
    step = (hi - lo) / (k + 1)
    return [lo + step * (i + 1) for i in range(k)]


def duplicate_inserts(inserts: Sequence[float], existing: Sequence[float],
                      rel_tol: float = 1e-9) -> List[Dict]:
    # an insert can land on a ratio the row already has ((3.4, 4.2) puts one on 3.8), fallback only
    out: List[Dict] = []
    for x in inserts:
        xf = float(x)
        for e in existing:
            ef = float(e)
            scale = max(abs(xf), abs(ef), 1.0)
            if abs(xf - ef) <= rel_tol * scale:
                out.append({"insert_ratio": xf, "duplicates_existing_ratio": ef,
                            "abs_difference": abs(xf - ef)})
                break
    return out


def boundary_interval(ratios: Sequence[float], verdicts: Sequence[str]) -> Dict:
    """[highest FAIL below the lowest PASS, lowest PASS]; open rows come back bounded=False with a category"""
    v = [float(x) for x in ratios]
    d = list(verdicts)
    if len(v) != len(d):
        raise ValueError("ratios and verdicts must be the same length")
    order = sorted(range(len(v)), key=lambda i: v[i])
    v = [v[i] for i in order]
    d = [d[i] for i in order]
    n_p, n_f, n_i = d.count(PASS), d.count(FAIL), d.count(INDETERMINATE)
    counts = {"n_pass": n_p, "n_fail": n_f, "n_indeterminate": n_i}

    if not n_p and not n_f:
        out = {"lo": None, "hi": None, "bounded": False,
               "kind": "no_decided_verdict_in_row",
               "unbracketed_category": ("all_indeterminate" if n_i == len(d)
                                        else "no_decided_verdict_in_row")}
        out.update(counts)
        return out
    if not n_p:
        out = {"lo": (v[-1] if v else None), "hi": None, "bounded": False,
               "kind": "open_above_no_pass_in_row",
               "unbracketed_category": ("all_fail" if n_f == len(d) else "no_pass_in_row")}
        out.update(counts)
        return out
    hi_i = min(i for i, x in enumerate(d) if x == PASS)
    below = [i for i, x in enumerate(d) if x == FAIL and i < hi_i]
    if not below:
        out = {"lo": None, "hi": v[hi_i], "bounded": False,
               "kind": ("open_below_no_fail_beneath_lowest_pass" if n_f
                        else "open_below_no_fail_in_row"),
               "unbracketed_category": ("all_pass" if n_p == len(d) else
                                        "non_monotone_no_fail_beneath_lowest_pass" if n_f
                                        else "no_fail_in_row"),
               "non_monotone": bool(n_f)}
        out.update(counts)
        return out
    lo_i = max(below)
    out = {"lo": v[lo_i], "hi": v[hi_i], "bounded": True, "kind": "bracketed",
           "unbracketed_category": None,
           "n_indeterminate_inside": sum(1 for i in range(lo_i + 1, hi_i)
                                         if d[i] == INDETERMINATE)}
    out.update(counts)
    return out


def interval_contains(interval: Dict, value: float) -> Optional[bool]:
    if value is None:
        return None
    lo, hi = interval.get("lo"), interval.get("hi")
    if lo is None and hi is None:
        return None
    if lo is None:
        return bool(value <= hi)
    if hi is None:
        return bool(value >= lo)
    return bool(lo <= value <= hi)


def intervals_overlap(a: Dict, b: Sequence[float]) -> Optional[bool]:
    lo, hi = a.get("lo"), a.get("hi")
    blo, bhi = float(b[0]), float(b[1])
    if lo is None and hi is None:
        return None
    lo_v = float("-inf") if lo is None else float(lo)
    hi_v = float("inf") if hi is None else float(hi)
    return bool(lo_v <= bhi and blo <= hi_v)


def indeterminate_runs(ratios: Sequence[float], verdicts: Sequence[str]) -> List[Dict]:
    v = [float(x) for x in ratios]
    d = list(verdicts)
    order = sorted(range(len(v)), key=lambda i: v[i])
    v = [v[i] for i in order]
    d = [d[i] for i in order]
    runs: List[Dict] = []
    i = 0
    while i < len(d):
        if d[i] != INDETERMINATE:
            i += 1
            continue
        j = i
        while j + 1 < len(d) and d[j + 1] == INDETERMINATE:
            j += 1
        runs.append({"ratio_lo": v[i], "ratio_hi": v[j], "n_points": j - i + 1,
                     "width": v[j] - v[i],
                     "width_grid_steps": grid_step_position(v[j]) - grid_step_position(v[i])})
        i = j + 1
    return runs


def bracket_self_test() -> Dict:
    cases: List[Dict] = []

    def chk(name, v, d, expect, kind=None):
        got = bracket_for_row(v, d)
        got_pair = None if got is None else (got["lo"], got["hi"])
        cases.append({"case": name, "ratios": list(v), "verdicts": list(d),
                      "expected_bracket": expect, "got_bracket": got_pair,
                      "kind": None if got is None else got["kind"],
                      "ok": got_pair == expect and (kind is None or
                                                    (got is not None and got["kind"] == kind))})
        if not cases[-1]["ok"]:
            raise AssertionError("bracket_for_row(%s) = %r kind=%r, expected %r kind=%r"
                                 % (name, got_pair, None if got is None else got["kind"],
                                    expect, kind))

    g = [1.0, 2.0, 3.0, 4.0, 5.0]
    P, F, I = PASS, FAIL, INDETERMINATE
    # FAIL below, PASS above
    chk("direct transition", g, [F, F, P, P, P], (2.0, 3.0), "lowest_decided_pair")
    chk("indeterminate at the transition", g, [F, F, I, P, P], (2.0, 4.0),
        "fallback_indeterminate_point_and_neighbours")
    chk("no transition, all pass", g, [P, P, P, P, P], None)
    chk("no transition, all fail", g, [F, F, F, F, F], None)
    chk("no transition, all indeterminate", g, [I, I, I, I, I], None)
    chk("two decided pairs, lowest wins", g, [F, P, F, P, P], (1.0, 2.0),
        "lowest_decided_pair")
    chk("stray indeterminate below the boundary",
        g, [F, I, F, P, P], (3.0, 4.0), "lowest_decided_pair")
    chk("two stray indeterminates below", g, [I, I, F, F, P], (4.0, 5.0),
        "lowest_decided_pair")
    chk("fallback, no decided pair", g, [F, F, I, I, I], (2.0, 4.0),
        "fallback_indeterminate_point_and_neighbours")
    chk("fallback, high edge", g, [F, F, F, F, I], (4.0, 5.0),
        "fallback_indeterminate_point_and_neighbours")
    chk("fallback, low edge", g, [I, F, F, F, F], (1.0, 2.0),
        "fallback_indeterminate_point_and_neighbours")
    chk("unsorted input", [5.0, 1.0, 3.0, 2.0, 4.0], [P, F, P, F, P], (2.0, 3.0),
        "lowest_decided_pair")

    ins = inserts_between(3.4, 4.2)
    if len(ins) != PHASE_B_N_INSERTS:
        raise AssertionError("expected %d inserts, got %d" % (PHASE_B_N_INSERTS, len(ins)))
    gaps = [b - a for a, b in zip([3.4] + ins, ins + [4.2])]
    if max(gaps) - min(gaps) > 1e-12:
        raise AssertionError("inserts not equally spaced: %r" % (gaps,))
    if not all(3.4 < x < 4.2 for x in ins):
        raise AssertionError("inserts outside the bracket: %r" % (ins,))

    # (3.4, 4.2) puts an insert on 3.8
    dups = duplicate_inserts(ins, PHASE_A_RATIOS)
    dup_case = {"case": "insert on a grid ratio",
                "bracket": [3.4, 4.2], "inserts": ins, "duplicates": dups,
                "ok": len(dups) == 1 and abs(dups[0]["duplicates_existing_ratio"] - 3.8) < 1e-12}
    if not dup_case["ok"]:
        raise AssertionError("duplicate detection: %r" % (dups,))
    no_dups = duplicate_inserts(inserts_between(2.8, 3.4), PHASE_A_RATIOS)
    dup_case_2 = {"case": "no duplicates",
                  "bracket": [2.8, 3.4], "duplicates": no_dups, "ok": no_dups == []}
    if not dup_case_2["ok"]:
        raise AssertionError("duplicate false positive: %r" % (no_dups,))

    iv_cases = []
    for name, d, exp_lo, exp_hi, exp_bounded, exp_cat in (
            ("bracketed", [F, F, P, P, P], 2.0, 3.0, True, None),
            ("indeterminate inside", [F, I, P, P, P], 1.0, 3.0, True, None),
            ("all fail -> open above", [F, F, F, F, F], 5.0, None, False, "all_fail"),
            ("all pass -> open below", [P, P, P, P, P], None, 1.0, False, "all_pass"),
            ("all indeterminate -> no decided verdict", [I, I, I, I, I], None, None, False,
             "all_indeterminate"),
            ("non-monotone row", [P, F, F, P, P], None, 1.0, False,
             "non_monotone_no_fail_beneath_lowest_pass")):
        iv = boundary_interval(g, d)
        ok = (iv["lo"] == exp_lo and iv["hi"] == exp_hi and iv["bounded"] is exp_bounded
              and iv["unbracketed_category"] == exp_cat)
        iv_cases.append({"case": name, "verdicts": d, "interval": iv, "ok": ok})
        if not ok:
            raise AssertionError("boundary_interval(%s) = %r" % (name, iv))
    if interval_contains({"lo": 3.4, "hi": 4.2, "bounded": True}, 3.8) is not True:
        raise AssertionError("interior value")
    if interval_contains({"lo": 3.4, "hi": 4.2, "bounded": True}, 1.0) is not False:
        raise AssertionError("exterior value")
    if interval_contains({"lo": None, "hi": None}, 1.0) is not None:
        raise AssertionError("empty interval")

    ov_cases = []
    for name, iv, expect in (
            ("overlapping the arms", {"lo": 3.4, "hi": 3.8}, True),
            ("touching at an endpoint", {"lo": 4.17, "hi": 5.0}, True),
            ("entirely below", {"lo": 1.0, "hi": 2.0}, False),
            ("entirely above", {"lo": 5.0, "hi": 6.0}, False),
            ("empty interval", {"lo": None, "hi": None}, None)):
        got = intervals_overlap(iv, COMMITTED_ARMS_RATIO_BRACKET)
        ov_cases.append({"case": name, "interval": iv, "expected": expect, "got": got,
                         "ok": got is expect})
        if got is not expect:
            raise AssertionError("intervals_overlap(%s) = %r, expected %r" % (name, got, expect))

    runs = indeterminate_runs(g, [F, I, I, P, I])
    if [r["n_points"] for r in runs] != [2, 1] or abs(runs[0]["width"] - 1.0) > 1e-12:
        raise AssertionError("indeterminate_runs: %r" % (runs,))

    ok = (all(c["ok"] for c in cases) and all(c["ok"] for c in iv_cases)
          and all(c["ok"] for c in ov_cases) and dup_case["ok"] and dup_case_2["ok"])
    return {"inserts_between_3.4_and_4.2": ins,
            "indeterminate_run_case": runs,
            "all_ok": ok, "verdict": "PASS" if ok else "FAIL"}


# two pooler fields that mean nothing here, no control masks are passed
CONTROL_MASK_FIELDS = ("frac_of_control_sub_floor_now_firing", "control_sub_floor_n_mean")


def strip_control_mask_fields(pooled: Dict) -> Dict:
    # with sub_masks=None the reference mask is the arm's own, so control_sub_floor_n_mean repeats
    # n_below_own_floor_mean and the firing fraction is 0 by construction. scorer left alone
    out = dict(pooled)
    removed = {k: out.pop(k, None) for k in CONTROL_MASK_FIELDS}
    own = out.get("n_below_own_floor_mean")
    return_block = {
        "removed_fields": removed,
        "n_below_own_floor_mean_at_this_point": own,
        "control_sub_floor_n_mean_equals_own_floor_field":
            (None if removed["control_sub_floor_n_mean"] is None and own is None
             else bool(removed["control_sub_floor_n_mean"] == own)),
        "frac_of_control_sub_floor_now_firing_is_zero_or_null":
            bool(removed["frac_of_control_sub_floor_now_firing"] in (0.0, 0, None)),
    }
    out["_control_mask_fields_removed_on_emit"] = return_block
    return out


def control_mask_field_self_test() -> Dict:
    consistent = {"n_total": 600, "endpoint_restricted_strict_wins_total": 0,
                  "n_below_own_floor_mean": 5.089, "n_pre_positive_mean": 14.115,
                  "control_sub_floor_n_mean": 5.089,
                  "frac_of_control_sub_floor_now_firing": 0.0}
    inconsistent = dict(consistent, control_sub_floor_n_mean=4.0,
                        frac_of_control_sub_floor_now_firing=0.31)
    nulls = dict(consistent, control_sub_floor_n_mean=None,
                 frac_of_control_sub_floor_now_firing=None, n_below_own_floor_mean=None)

    cases = []
    for name, src, exp_ident, exp_zero in (
            ("both fields redundant", consistent, True, True),
            ("masks were passed", inconsistent, False, False),
            ("both null", nulls, None, True)):
        got = strip_control_mask_fields(src)
        blk = got["_control_mask_fields_removed_on_emit"]
        ok = (all(k not in got for k in CONTROL_MASK_FIELDS)
              and blk["removed_fields"]["control_sub_floor_n_mean"] == src["control_sub_floor_n_mean"]
              and blk["removed_fields"]["frac_of_control_sub_floor_now_firing"]
              == src["frac_of_control_sub_floor_now_firing"]
              and blk["control_sub_floor_n_mean_equals_own_floor_field"] is exp_ident
              and blk["frac_of_control_sub_floor_now_firing_is_zero_or_null"] is exp_zero
              and got["n_total"] == src["n_total"]
              and src.get("control_sub_floor_n_mean", "gone") != "gone")
        cases.append({"case": name, "expected_identity_flag": exp_ident,
                      "got_identity_flag": blk["control_sub_floor_n_mean_equals_own_floor_field"],
                      "expected_zero_flag": exp_zero,
                      "got_zero_flag": blk["frac_of_control_sub_floor_now_firing_is_zero_or_null"],
                      "fields_absent_from_emit": all(k not in got for k in CONTROL_MASK_FIELDS),
                      "source_dict_not_mutated": src.get("control_sub_floor_n_mean", "gone") != "gone",
                      "ok": ok})
        if not ok:
            raise AssertionError("fixture %r: %r" % (name, blk))
    return {"removed_field_names": list(CONTROL_MASK_FIELDS),
            "all_ok": all(c["ok"] for c in cases), "verdict": "PASS"}


def _git(args: List[str]) -> Optional[str]:
    try:
        r = subprocess.run(["git"] + args, cwd=str(_REPO), capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def prereg_provenance() -> Dict:
    last = _git(["log", "-1", "--format=%H", "--", PREREG_PATH])
    return {
        "implemented_against_commit": PREREG_COMMIT,
        "blob_sha_at_run": _git(["rev-parse", "HEAD:" + PREREG_PATH]),
        "last_commit_touching_it_at_run": last,
        "unchanged_since_implemented": (None if last is None else last == PREREG_COMMIT),
    }


def _rheobase_doc() -> Dict:
    with open(RHEOBASE_ARTIFACT, encoding="utf-8") as fh:
        return json.load(fh)


def registered_control_gain() -> float:
    return float(_rheobase_doc()["per_arm"]["control_spk"]["cfg"]["gain"])


def registered_calibration_drive() -> float:
    # I_cal; per-seed drives differ a little (float32 median), hence ratio_achieved
    return float(_rheobase_doc()["target_current"])


def committed_control_rows() -> Dict[int, Dict]:
    return {int(r["seed"]): r
            for r in _rheobase_doc().get("per_arm_rows", {}).get("control_spk", [])}


def committed_arms_ratio_brackets() -> Dict:
    # A2 (V_th) and A3 (gain) arm brackets, about [3.47, 4.17] and [3.40, 4.34]
    d = _rheobase_doc()
    per_arm = d["per_arm"]
    warm = {int(k): float(v["warm_y1_median"]) for k, v in d.get("per_seed", {}).items()}
    warm_mean = (sum(warm.values()) / len(warm)) if warm else None
    i_cal = float(d["target_current"])

    rows: List[Dict] = []
    for name, arm in per_arm.items():
        n_tot = arm.get("n_total")
        if not n_tot:
            continue
        vd = verdict_from_counts(arm["endpoint_restricted_strict_wins_total"], n_tot)
        gain = float(arm["cfg"]["gain"])
        fl = float(arm["floor"])
        drive = gain * warm_mean if warm_mean else None
        rows.append({"arm": name, "gain": gain, "floor": fl,
                     "drive_gain_x_warm_y1_median": drive,
                     "ratio_drive_over_floor": (drive / fl) if (drive and fl) else None,
                     "ratio_at_calibration_drive": (i_cal / fl) if fl else None,
                     "strict_wins_total": arm["endpoint_restricted_strict_wins_total"],
                     "n_total": n_tot, "verdict": vd})

    def bracket(prefix: str, ratio_key: str) -> Dict:
        sel = sorted((r for r in rows if r["arm"].startswith(prefix) and r[ratio_key] is not None),
                     key=lambda r: r[ratio_key])
        iv = boundary_interval([r[ratio_key] for r in sel], [r["verdict"] for r in sel])
        return {"arms": [r["arm"] for r in sel],
                "ratios": [r[ratio_key] for r in sel],
                "verdicts": [r["verdict"] for r in sel],
                "interval": iv,
                "rounded_2dp": (None if not iv["bounded"]
                                else ["%.2f" % iv["lo"], "%.2f" % iv["hi"]])}

    a2 = bracket("A2_", "ratio_at_calibration_drive")
    a3 = bracket("A3_", "ratio_drive_over_floor")
    overlap = None
    if a2["interval"]["bounded"] and a3["interval"]["bounded"]:
        lo = max(a2["interval"]["lo"], a3["interval"]["lo"])
        hi = min(a2["interval"]["hi"], a3["interval"]["hi"])
        overlap = [lo, hi] if lo <= hi else None
    return {
        "source": str(RHEOBASE_ARTIFACT.relative_to(_REPO)).replace(os.sep, "/"),
        "calibration_drive": i_cal,
        "warm_y1_median_mean_over_committed_seeds": warm_mean,
        "arm_rows": rows,
        "v_th_axis_A2": a2,
        "gain_axis_A3": a3,
        "overlap_of_the_two_axes": overlap,
        "registered_bracket_used_by_falsifier_3": list(COMMITTED_ARMS_RATIO_BRACKET),
        "registered_bracket_matches_recomputed_overlap_to_2dp":
            (None if overlap is None
             else ["%.2f" % overlap[0], "%.2f" % overlap[1]]
             == ["%.2f" % COMMITTED_ARMS_RATIO_BRACKET[0],
                 "%.2f" % COMMITTED_ARMS_RATIO_BRACKET[1]]),
    }


def committed_arms_self_test() -> Dict:
    try:
        rec = committed_arms_ratio_brackets()
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        return {"applicable": False, "verdict": "N/A",
                "reason": "artifact unreadable: %s" % (exc,)}
    ok = rec["registered_bracket_matches_recomputed_overlap_to_2dp"]
    if ok is not True:
        raise AssertionError("registered bracket %r vs recomputed overlap %r"
                             % (list(COMMITTED_ARMS_RATIO_BRACKET), rec["overlap_of_the_two_axes"]))
    return {"applicable": True, "recomputed": rec,
            "registered": list(COMMITTED_ARMS_RATIO_BRACKET), "verdict": "PASS"}


def _committed_arms_block() -> Dict:
    # read failure reported, not raised, so a long run still writes its points
    try:
        return committed_arms_ratio_brackets()
    except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        return {"applicable": False,
                "reason": "artifact unreadable at emit: %s" % (exc,),
                "registered_bracket_used_by_falsifier_3": list(COMMITTED_ARMS_RATIO_BRACKET)}


def phase_c_gains(control_gain: float) -> List[float]:
    return [float(control_gain) if g == "CONTROL" else float(g) for g in PHASE_C_GAINS_SPEC]


@torch.no_grad()
def run_point(beta: float, v_th: float, gain: float, seeds: List[int], n: int, device: str,
              cfg0: SpikingLoopConfig, warm_y1: Dict[int, float], label: str,
              ratio_nominal: float, i_cal: float, control_gain: float) -> Dict:
    # ratio_nominal labels the column, ratio_achieved is per seed
    cfg = dc.replace(cfg0, lif_tau_mem=float(beta), lif_v_threshold=float(v_th))
    fl = floor_analytic(cfg)
    # recheck the floor formula against bisection, cheap
    fm = floor_measured(cfg, device)
    fm_ok = (fm == fm)  # NaN when the bisection bracket never fired
    floor_delta = abs(fl - fm) if fm_ok else None

    # I_cal scaled by gain so the same ratio definition covers C
    i_cal_at_gain = float(i_cal) * (float(gain) / float(control_gain))
    ratio_recomputed = i_cal_at_gain / fl if fl > 0 else None

    rows: List[Dict] = []
    per_seed: List[Dict] = []
    for sd in seeds:
        t0 = time.time()
        row = measure_arm(sd, n, device, label, cfg=cfg, gain=float(gain))
        row.pop("_built_masks", None)  # tensors
        dt = time.time() - t0
        rows.append(row)
        # else the scorer ran a different cfg
        if abs(float(row["floor"]) - fl) > 1e-6:
            raise AssertionError("floor disagreement at beta=%r V_th=%r: scorer %r, analytic %r"
                                 % (beta, v_th, row["floor"], fl))
        sf = row["sub_floor_units"]
        npos, nbel = sf.get("n_pre_positive_mean"), sf.get("n_below_own_floor_mean")
        drive_sd = float(gain) * float(warm_y1[sd])
        achieved = (drive_sd / fl) if fl > 0 else None
        per_seed.append({
            "seed": sd, "n": row["n"], "seconds": round(dt, 2),
            "strict_wins": row["endpoint_restricted_strict_wins"],
            "ties": row["endpoint_restricted_ties"],
            "endpoint_restricted_acc": row["endpoint_restricted_acc"],
            "global_argmax_acc": row["global_argmax_acc"],
            "gain": float(gain), "warm_y1_median": float(warm_y1[sd]), "drive": drive_sd,
            "ratio_nominal": float(ratio_nominal),
            "ratio_achieved": achieved,
            "ratio_achieved_over_nominal": (None if achieved is None
                                            else achieved / float(ratio_nominal)),
            "ratio_abs_rel_deviation": (None if achieved is None
                                        else abs(achieved / float(ratio_nominal) - 1.0)),
            "v_th_star_at_this_seeds_drive": v_th_star(drive_sd, beta, cfg0.lif_n_steps),
            "n_pre_positive_mean": npos, "n_below_own_floor_mean": nbel,
            "frac_positive_units_below_floor": (round(nbel / npos, 6)
                                                if (npos and nbel is not None and npos > 0) else None),
            "cue_block_active_px_mean": row["cue_block"]["active_px_mean"],
            "cue_ring_active_px_mean": row["cue_ring"]["active_px_mean"],
            "frac_trials_both_endpoints_zero":
                row["y1_at_decision_cells"]["frac_trials_both_endpoints_zero"],
        })

    pooled = pool_seed_rows(rows)
    pooled = strip_control_mask_fields(pooled)
    strict_total = pooled["endpoint_restricted_strict_wins_total"]
    ties_total = pooled["endpoint_restricted_ties_total"]
    n_total = pooled["n_total"]
    vd = verdict_from_counts(strict_total, n_total)
    drive = sum(p["drive"] for p in per_seed) / len(per_seed)
    achieved_vals = [p["ratio_achieved"] for p in per_seed if p["ratio_achieved"] is not None]
    devs = [p["ratio_abs_rel_deviation"] for p in per_seed
            if p["ratio_abs_rel_deviation"] is not None]
    max_dev = max(devs) if devs else None

    return {
        "label": label,
        "beta": float(beta), "v_th": float(v_th), "gain": float(gain),
        "ratio_nominal": float(ratio_nominal),
        "ratio_nominal_recomputed_from_floor": ratio_recomputed,
        "ratio_nominal_recompute_rel_error": (None if ratio_recomputed is None else
                                              abs(ratio_recomputed / float(ratio_nominal) - 1.0)),
        "calibration_drive_i_cal": float(i_cal),
        "calibration_drive_at_this_gain": i_cal_at_gain,
        "ratio_achieved_mean": (sum(achieved_vals) / len(achieved_vals)) if achieved_vals else None,
        "ratio_achieved_min": (min(achieved_vals) if achieved_vals else None),
        "ratio_achieved_max": (max(achieved_vals) if achieved_vals else None),
        "max_abs_rel_deviation_achieved_vs_nominal_ratio": max_dev,
        "achieved_ratio_deviates_from_nominal_above_tol":
            (None if max_dev is None else bool(max_dev > ACHIEVED_RATIO_REPORT_TOL)),
        "achieved_ratio_report_tol": ACHIEVED_RATIO_REPORT_TOL,
        "t_sub": int(cfg0.lif_n_steps), "reset": str(cfg0.lif_reset),
        "branch": branch_of(beta),
        "floor_analytic": fl,
        "floor_measured_bisection": (fm if fm_ok else None),
        "floor_abs_delta_analytic_vs_measured": floor_delta,
        "floor_forms_agree_within_1e-6": (None if floor_delta is None else bool(floor_delta <= 1e-6)),
        "drive": drive,
        "drive_minus_floor": drive - fl,
        "drive_below_floor": bool(drive < fl),
        "v_th_star_at_calibration_drive": v_th_star(i_cal, beta, cfg0.lif_n_steps),
        "strict_wins_total": strict_total,
        "ties_total": ties_total,
        "n_total": n_total,
        "verdict": vd,
        "verdict_inputs": {"strict_wins_total": strict_total, "n_total": n_total,
                           "pass_fraction": PASS_FRACTION, "fail_fraction": FAIL_FRACTION,
                           "pass_threshold_count": PASS_FRACTION * n_total,
                           "fail_threshold_count": FAIL_FRACTION * n_total,
                           "scored_quantity": SCORED_QUANTITY},
        # diagnostic only
        "diagnostic_pass_with_drive_below_own_floor": bool(vd == PASS and drive < fl),
        "per_seed": per_seed,
        "pooled": pooled,
    }


def _print_point(pt: Dict) -> None:
    print("    beta=%-5g r=%-7.4g V_th=%-8.5f gain=%-8.5f floor=%-9.6f drive=%-8.5f "
          "r_ach=%-7.4f strict=%-5d/%-5d ties=%-5d  %s"
          % (pt["beta"], pt["ratio_nominal"], pt["v_th"], pt["gain"], pt["floor_analytic"],
             pt["drive"], (pt["ratio_achieved_mean"] if pt["ratio_achieved_mean"] is not None
                           else float("nan")),
             pt["strict_wins_total"], pt["n_total"], pt["ties_total"], pt["verdict"]), flush=True)


# row analysis shared by A and B, ratio units
def _rows_by_beta(points: List[Dict]) -> Dict[float, List[Dict]]:
    out: Dict[float, List[Dict]] = {}
    for p in points:
        out.setdefault(round(float(p["beta"]), 12), []).append(p)
    for k in out:
        out[k].sort(key=lambda p: float(p["ratio_nominal"]))
    return out


def analyse_rows(points: List[Dict], phase_b_step_by_beta: Optional[Dict[float, float]] = None
                 ) -> Dict:
    # headline = union width of the bounded intervals in grid steps; unbracketed rows counted, not voting
    by_beta = _rows_by_beta(points)
    rows: List[Dict] = []
    for beta in sorted(by_beta):
        pts = by_beta[beta]
        r = [p["ratio_nominal"] for p in pts]
        vth = [p["v_th"] for p in pts]
        d = [p["verdict"] for p in pts]
        iv = boundary_interval(r, d)
        runs = indeterminate_runs(r, d)
        step = None if phase_b_step_by_beta is None else phase_b_step_by_beta.get(beta)
        widest = max([rn["width"] for rn in runs], default=0.0)
        vth_by_ratio = {round(float(p["ratio_nominal"]), 12): p["v_th"] for p in pts}
        rows.append({
            "beta": beta, "n_points_in_row": len(pts),
            "ratios": r, "v_ths": vth, "verdicts": d,
            "boundary_interval": iv,
            "boundary_interval_grid_steps": {
                "lo": (None if iv["lo"] is None else grid_step_position(iv["lo"])),
                "hi": (None if iv["hi"] is None else grid_step_position(iv["hi"])),
                "width": (None if not iv["bounded"] else
                          grid_step_position(iv["hi"]) - grid_step_position(iv["lo"])),
            },
            "boundary_interval_v_th": {
                "lo": (None if iv["lo"] is None else vth_by_ratio.get(round(float(iv["lo"]), 12))),
                "hi": (None if iv["hi"] is None else vth_by_ratio.get(round(float(iv["hi"]), 12))),
            },
            "v_th_star_at_calibration_drive": pts[0]["v_th_star_at_calibration_drive"],
            "v1_prediction_ratio": 1.0,
            "v1_prediction_inside_interval": interval_contains(iv, 1.0),
            "overlaps_committed_arms_bracket": intervals_overlap(
                iv, COMMITTED_ARMS_RATIO_BRACKET),
            "indeterminate_runs": runs,
            "widest_indeterminate_run_width": widest,
            "phase_b_step": step,
            "indeterminate_band_wider_than_one_phase_b_step": (
                None if not step else bool(widest > step * (1.0 + 1e-9))),
        })

    bounded = [r for r in rows if r["boundary_interval"]["bounded"]]
    unbracketed = [r for r in rows if not r["boundary_interval"]["bounded"]]
    by_category: Dict[str, List[float]] = {}
    for r in unbracketed:
        by_category.setdefault(r["boundary_interval"]["unbracketed_category"] or "unnamed",
                               []).append(r["beta"])

    union: Dict = {"evaluable": False, "reason": "no bounded row"}
    if bounded:
        los = [r["boundary_interval"]["lo"] for r in bounded]
        his = [r["boundary_interval"]["hi"] for r in bounded]
        pos_lo = [grid_step_position(x) for x in los]
        pos_hi = [grid_step_position(x) for x in his]
        inter_lo, inter_hi = max(los), min(his)
        union = {
            "evaluable": True,
            "n_bounded_rows": len(bounded),
            "betas": [r["beta"] for r in bounded],
            "per_row_intervals": [[r["boundary_interval"]["lo"], r["boundary_interval"]["hi"]]
                                  for r in bounded],
            "union_interval_ratio": [min(los), max(his)],
            "union_width_grid_steps": max(pos_hi) - min(pos_lo),
            "lo_endpoint_spread_grid_steps": max(pos_lo) - min(pos_lo),
            "hi_endpoint_spread_grid_steps": max(pos_hi) - min(pos_hi),
            "common_intersection_ratio": ([inter_lo, inter_hi] if inter_lo <= inter_hi else None),
            "all_bounded_intervals_share_a_common_ratio": bool(inter_lo <= inter_hi),
        }
    return {
        "rows": rows,
        "n_rows": len(rows),
        "n_rows_with_bounded_interval": len(bounded),
        "n_rows_unbracketed": len(unbracketed),
        "unbracketed_rows_by_category": by_category,
        "constancy": union,
        "k_rows_where_v1_prediction_r_eq_1_is_inside_interval":
            len([r for r in rows if r["v1_prediction_inside_interval"] is True]),
    }


def falsifier_report(points: List[Dict], row_analysis: Optional[Dict], phase: str,
                     phase_c: Optional[Dict] = None,
                     phase_a_constancy: Optional[Dict] = None) -> Dict:
    out: Dict = {}

    # 1: r* constant across beta rows. spread of the lower endpoints; adjacent brackets give 1, no fire
    f1: Dict = {"threshold_grid_steps": 1}
    if row_analysis is None or not row_analysis["constancy"].get("evaluable"):
        f1.update({"evaluable_here": False,
                   "reason": "no bounded row"})
    elif row_analysis["constancy"]["n_bounded_rows"] < 2:
        f1.update({"evaluable_here": False,
                   "reason": "one bounded row",
                   "n_bounded_rows": row_analysis["constancy"]["n_bounded_rows"],
                   "unbracketed_rows_by_category": row_analysis["unbracketed_rows_by_category"]})
    else:
        c = row_analysis["constancy"]
        spread = c["lo_endpoint_spread_grid_steps"]
        f1.update({
            "evaluable_here": True,
            "n_bounded_rows": c["n_bounded_rows"],
            "betas_voting": c["betas"],
            "unbracketed_rows_by_category": row_analysis["unbracketed_rows_by_category"],
            "per_row_intervals": c["per_row_intervals"],
            "union_interval_ratio": c["union_interval_ratio"],
            "union_width_grid_steps": c["union_width_grid_steps"],
            "lo_endpoint_spread_grid_steps": spread,
            "hi_endpoint_spread_grid_steps": c["hi_endpoint_spread_grid_steps"],
            "all_bounded_intervals_share_a_common_ratio":
                c["all_bounded_intervals_share_a_common_ratio"],
            "common_intersection_ratio": c["common_intersection_ratio"],
            "fires": bool(spread > 1.0 + 1e-9),
        })
    out["1_r_star_varies_across_beta_rows"] = f1

    # 2: graded transition, an INDETERMINATE run wider than one phase B step in 3+ rows
    f2: Dict = {"threshold": 3}
    if phase != "B" or row_analysis is None:
        f2.update({"evaluable_here": False,
                   "reason": "needs phase B"})
    else:
        wide = [r["beta"] for r in row_analysis["rows"]
                if r["indeterminate_band_wider_than_one_phase_b_step"] is True]
        no_step = [r["beta"] for r in row_analysis["rows"] if not r["phase_b_step"]]
        f2.update({"evaluable_here": True,
                   "betas_with_wide_indeterminate_band": wide, "n_wide": len(wide),
                   "betas_with_no_phase_b_step": no_step,
                   "fires": bool(len(wide) >= 3)})
    out["2_transition_graded_not_sharp"] = f2

    # 3: a row's interval disjoint from the rheobase arms' bracket (disjoint, not "fails to contain")
    f3: Dict = {"registered_bracket": list(COMMITTED_ARMS_RATIO_BRACKET)}
    if row_analysis is None:
        f3.update({"evaluable_here": False, "reason": "needs row intervals"})
    else:
        bounded_rows = [r for r in row_analysis["rows"] if r["boundary_interval"]["bounded"]]
        disjoint = [{"beta": r["beta"], "interval": [r["boundary_interval"]["lo"],
                                                     r["boundary_interval"]["hi"]]}
                    for r in bounded_rows if r["overlaps_committed_arms_bracket"] is False]
        # open rows don't vote, disjoint ones listed anyway
        open_disjoint = [{"beta": r["beta"], "interval": [r["boundary_interval"]["lo"],
                                                          r["boundary_interval"]["hi"]],
                          "category": r["boundary_interval"]["unbracketed_category"]}
                         for r in row_analysis["rows"]
                         if not r["boundary_interval"]["bounded"]
                         and r["overlaps_committed_arms_bracket"] is False]
        f3.update({
            "evaluable_here": bool(bounded_rows),
            "reason": (None if bounded_rows
                       else "no bounded row"),
            "n_bounded_rows_checked": len(bounded_rows),
            "betas_voting": [r["beta"] for r in bounded_rows],
            "unbracketed_rows_by_category": row_analysis["unbracketed_rows_by_category"],
            "betas_whose_interval_is_disjoint_from_the_committed_bracket": disjoint,
            "n_disjoint": len(disjoint),
            "non_voting_unbracketed_rows_provably_disjoint": open_disjoint,
            "fires": bool(disjoint),
        })
    out["3_a_row_interval_excludes_the_committed_arms_bracket"] = f3

    # 4: phase C gain boundary vs phase A ratio boundary, both in ratio units, fires when disjoint
    f4: Dict = {}
    if phase != "C" or phase_c is None:
        f4.update({"evaluable_here": False, "reason": "needs phase C"})
    else:
        f4.update(phase_c.get("falsifier_4_inputs", {}))
        if phase_a_constancy is not None:
            pass
        out_iv = phase_c.get("measured_ratio_boundary_interval")
        comparand = phase_c.get("comparand_interval")
        if not out_iv or not out_iv.get("bounded") or comparand is None:
            f4.update({"evaluable_here": False,
                       "reason": ("phase C boundary not bracketed"
                                  if not (out_iv and out_iv.get("bounded"))
                                  else "no phase A comparand"),
                       "measured_ratio_boundary_interval": out_iv,
                       "comparand_interval": comparand})
        else:
            ov = intervals_overlap(out_iv, comparand)
            f4.update({"evaluable_here": True,
                       "measured_ratio_boundary_interval": out_iv,
                       "comparand_interval": comparand,
                       "intervals_overlap": ov,
                       "fires": bool(ov is False)})
    out["4_phase_c_gain_boundary_at_a_different_ratio"] = f4

    # v1's old falsifier 3, kept as a diagnostic: a PASS with drive below its own floor
    hits = [{"beta": p["beta"], "ratio_nominal": p["ratio_nominal"], "v_th": p["v_th"],
             "gain": p["gain"], "drive": p["drive"], "floor_analytic": p["floor_analytic"],
             "strict_wins_total": p["strict_wins_total"], "n_total": p["n_total"]}
            for p in points if p.get("diagnostic_pass_with_drive_below_own_floor")]
    out["diagnostic_pass_with_drive_below_own_floor"] = {
        "is_a_registered_falsifier": False,
        "evaluable_here": True,
        "n_points_checked": len(points),
        "hits": hits,
        "fires": bool(hits),
    }
    return out


def calibrate(seeds: List[int], device: str, control_gain_override: Optional[float]) -> Dict:
    cfg0 = SpikingLoopConfig()
    setpoint = agc_setpoint_from_fI(cfg0)
    tgt_i = float(setpoint["target_current"])
    try:
        registered = registered_control_gain()
        i_cal = registered_calibration_drive()
        gain_source = str(RHEOBASE_ARTIFACT.relative_to(_REPO)).replace(os.sep, "/")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit("cannot read control gain / I_cal from %s (%s); --control-gain overrides the gain"
                         % (RHEOBASE_ARTIFACT, exc))
    # artifact I_cal must equal the live AGC set-point or every column label is off
    if abs(i_cal - tgt_i) > 1e-12:
        raise SystemExit("artifact I_cal %r != live set-point %r" % (i_cal, tgt_i))
    if control_gain_override is not None:
        registered = float(control_gain_override)
        gain_source = "--control-gain override"

    warm_y1: Dict[int, float] = {}
    recomputed: Dict[str, float] = {}
    for sd in seeds:
        warm = measure_warm_currents(sd, device)
        warm_y1[sd] = float(warm["y1"])
        recomputed[str(sd)] = (tgt_i / warm_y1[sd]) if warm_y1[sd] > 0 else 1.0
    # recomputed gain is a float32 median, off the committed value at 1e-8; the registered one is used
    deltas = {k: abs(v - registered) for k, v in recomputed.items()}
    drive_at_control = {str(k): registered * v for k, v in warm_y1.items()}
    return {
        "cfg": {"beta": cfg0.lif_tau_mem, "v_th": cfg0.lif_v_threshold,
                "t_sub": cfg0.lif_n_steps, "reset": cfg0.lif_reset},
        "target_current": tgt_i,
        "calibration_drive_i_cal": i_cal,
        "calibration_drive_source": str(RHEOBASE_ARTIFACT.relative_to(_REPO)).replace(os.sep, "/"),
        "f_I_graded_band": setpoint["graded_current_band"],
        "control_gain_used": registered,
        "control_gain_source": gain_source,
        "warm_y1_median_per_seed": {str(k): v for k, v in warm_y1.items()},
        "control_gain_recomputed_per_seed": recomputed,
        "max_abs_delta_recomputed_vs_used": (max(deltas.values()) if deltas else None),
        "per_seed_drive_at_control_gain": drive_at_control,
        "per_seed_drive_over_calibration_drive": {k: (v / i_cal) for k, v in drive_at_control.items()},
        "floor_control_analytic": floor_analytic(cfg0),
        "_warm_y1": warm_y1,
    }


def control_point_reproduction(points: List[Dict], seeds: List[int], n: int,
                               control_gain: float) -> Dict:
    # positive control: the control point must match the rheobase control arm seed for seed.
    # only on the C grid, and only at n = 200
    cfg0 = SpikingLoopConfig()
    match = [p for p in points
             if abs(p["beta"] - cfg0.lif_tau_mem) < 1e-12
             and abs(p["v_th"] - cfg0.lif_v_threshold) < 1e-12
             and abs(p["gain"] - control_gain) < 1e-12]
    if not match:
        return {"applicable": False, "verdict": "N/A",
                "reason": "control point not in this grid"}
    if int(n) != REGISTERED_N_PER_SEED:
        return {"applicable": False, "verdict": "N/A",
                "reason": ("n_per_seed %d, committed arm used %d" % (n, REGISTERED_N_PER_SEED))}
    try:
        committed = committed_control_rows()
    except (OSError, KeyError, ValueError) as exc:
        return {"applicable": False, "verdict": "N/A",
                "reason": "control rows unreadable: %s" % (exc,)}
    rows = []
    for ps in match[0]["per_seed"]:
        c = committed.get(int(ps["seed"]))
        if c is None:
            rows.append({"seed": ps["seed"], "comparable": False,
                         "reason": "seed not in artifact"})
            continue
        rows.append({
            "seed": ps["seed"], "comparable": True,
            "here_strict_wins": ps["strict_wins"], "committed_strict_wins":
                c["endpoint_restricted_strict_wins"],
            "here_ties": ps["ties"], "committed_ties": c["endpoint_restricted_ties"],
            "here_n": ps["n"], "committed_n": c["n"],
            "agrees": bool(ps["strict_wins"] == c["endpoint_restricted_strict_wins"]
                           and ps["ties"] == c["endpoint_restricted_ties"]
                           and ps["n"] == c["n"]),
        })
    comparable = [r for r in rows if r.get("comparable")]
    if not comparable:
        return {"applicable": False, "verdict": "N/A", "rows": rows,
                "reason": "no shared seed"}
    ok = all(r["agrees"] for r in comparable)
    return {"applicable": True, "rows": rows, "n_comparable_seeds": len(comparable),
            "source": str(RHEOBASE_ARTIFACT.relative_to(_REPO)).replace(os.sep, "/"),
            "verdict": "PASS" if ok else "FAIL"}


def control_point_reproduction_self_test() -> Dict:
    cfg0 = SpikingLoopConfig()
    try:
        gain = registered_control_gain()
        committed = committed_control_rows()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        return {"applicable": False, "verdict": "N/A",
                "reason": "committed control rows unreadable: %s" % (exc,)}
    seeds = sorted(committed)[:len(REGISTERED_SEEDS)]
    if not seeds:
        return {"applicable": False, "verdict": "N/A",
                "reason": "no control rows"}

    def fixture(bump: int) -> List[Dict]:
        per_seed = []
        for i, sd in enumerate(seeds):
            c = committed[sd]
            per_seed.append({"seed": sd, "n": c["n"],
                             "strict_wins": c["endpoint_restricted_strict_wins"] + (bump if i == 0 else 0),
                             "ties": c["endpoint_restricted_ties"]})
        return [{"beta": cfg0.lif_tau_mem, "v_th": cfg0.lif_v_threshold, "gain": gain,
                 "per_seed": per_seed}]

    agree = control_point_reproduction(fixture(0), seeds, REGISTERED_N_PER_SEED, gain)
    differ = control_point_reproduction(fixture(1), seeds, REGISTERED_N_PER_SEED, gain)
    wrong_n = control_point_reproduction(fixture(0), seeds, 3, gain)
    off_grid = control_point_reproduction([], seeds, REGISTERED_N_PER_SEED, gain)
    cases = [{"case": "counts match", "expected": "PASS",
              "got": agree["verdict"]},
             {"case": "one win moved", "expected": "FAIL",
              "got": differ["verdict"]},
             {"case": "wrong n", "expected": "N/A", "got": wrong_n["verdict"]},
             {"case": "off grid", "expected": "N/A",
              "got": off_grid["verdict"]}]
    for c in cases:
        c["ok"] = c["got"] == c["expected"]
        if not c["ok"]:
            raise AssertionError("fixture %r gave %s, expected %s"
                                 % (c["case"], c["got"], c["expected"]))
    return {"seeds_used": seeds, "all_ok": True,
            "source": str(RHEOBASE_ARTIFACT.relative_to(_REPO)).replace(os.sep, "/"),
            "verdict": "PASS"}


# partial flush and resume
def partial_path_for(out: str) -> str:
    return str(out) + ".partial.json"


def _write_partial(path: str, run_key: Dict, points: List[Dict], progress: Dict) -> None:
    # temp file + rename, a crash mid-write keeps the last flush
    tmp = path + ".tmp"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"run_key": run_key, "progress": progress,
               "n_points": len(points), "points": points,
               "flushed_at_head": _git(["rev-parse", "--short", "HEAD"])}
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _load_partial(path: str, run_key: Dict) -> Tuple[Dict[str, Dict], Optional[str]]:
    if not os.path.exists(path):
        return {}, "no partial file at %s" % path
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        return {}, "partial unreadable (%s), starting from zero" % (exc,)
    old = d.get("run_key")
    if old != run_key:
        diff = sorted(k for k in set(list(old or {}) + list(run_key))
                      if (old or {}).get(k) != run_key.get(k))
        raise SystemExit("--resume refused: %s is from a different run (differs in %s)"
                         % (path, ", ".join(diff) or "unknown"))
    return {p["label"]: p for p in d.get("points", [])}, None


def run_phase_a(betas: List[float], ratios: List[float], seeds: List[int], n: int, device: str,
                cal: Dict, out: str, run_key: Dict, resume_from: Dict[str, Dict]) -> Dict:
    cfg0 = SpikingLoopConfig()
    gain = cal["control_gain_used"]
    i_cal = cal["calibration_drive_i_cal"]
    t_sub = int(cfg0.lif_n_steps)
    ppath = partial_path_for(out)
    points: List[Dict] = []
    print("  phase A: %d beta x %d ratio = %d points, seeds %s, n=%d, gain=%r, I_cal=%r"
          % (len(betas), len(ratios), len(betas) * len(ratios), seeds, n, gain, i_cal), flush=True)
    n_reused = 0
    for b in betas:
        vs = v_th_star(i_cal, b, t_sub)
        print("  beta=%g  V_th*=%.4f  V_th: %s"
              % (b, vs, " ".join("%.3f" % v_th_for_ratio(b, r, i_cal, t_sub) for r in ratios)),
              flush=True)
        for r in ratios:
            v = v_th_for_ratio(b, r, i_cal, t_sub)
            label = "A_beta%g_r%g" % (b, r)
            if label in resume_from:
                pt = resume_from[label]
                n_reused += 1
                print("    [resumed] %s" % label, flush=True)
            else:
                pt = run_point(b, v, gain, seeds, n, device, cfg0, cal["_warm_y1"], label,
                               ratio_nominal=r, i_cal=i_cal, control_gain=gain)
                _print_point(pt)
            points.append(pt)
        _write_partial(ppath, run_key, points,
                       {"phase": "A", "last_completed_beta": b,
                        "betas_done": [x for x in betas if x <= b],
                        "n_points_written": len(points)})
    ra = analyse_rows(points)
    return {"points": points, "row_analysis": ra,
            "falsifiers": falsifier_report(points, ra, "A"),
            "summary": _verdict_counts(points),
            "resume": {"partial_path": ppath, "n_points_reused_from_partial": n_reused}}


def load_phase_a(phase_a_path: str, required: bool = True) -> Optional[Dict]:
    try:
        with open(phase_a_path, encoding="utf-8") as fh:
            a = json.load(fh)
    except OSError as exc:
        if not required:
            return None
        raise SystemExit("cannot read the phase A artifact %s (%s)"
                         % (phase_a_path, exc))
    if a.get("phase") != "A":
        if not required:
            return None
        raise SystemExit("%s is not a phase A artifact (phase=%r)"
                         % (phase_a_path, a.get("phase")))
    return a


def run_phase_b(a: Dict, phase_a_path: str, device: str, cal: Dict, seeds: List[int],
                n: int, out: str, run_key: Dict, resume_from: Dict[str, Dict]) -> Dict:
    a_points = a["points"]
    gain = float(a["calibration"]["control_gain_used"])
    i_cal = float(a["calibration"]["calibration_drive_i_cal"])
    cfg0 = SpikingLoopConfig()
    t_sub = int(cfg0.lif_n_steps)
    ppath = partial_path_for(out)

    by_beta = _rows_by_beta(a_points)
    derivation: List[Dict] = []
    to_run: List[Tuple[float, float]] = []
    for beta in sorted(by_beta):
        pts = by_beta[beta]
        r = [p["ratio_nominal"] for p in pts]
        d = [p["verdict"] for p in pts]
        br = bracket_for_row(r, d)
        entry: Dict = {"beta": beta, "phase_a_ratios": r, "phase_a_verdicts": d, "bracket": br}
        if br is None:
            entry["inserted_ratios"] = []
            entry["duplicate_inserts"] = []
            entry["reason"] = "no transition in row"
        else:
            ins = inserts_between(br["lo"], br["hi"], PHASE_B_N_INSERTS)
            # inserts that hit an existing ratio are recorded, not re-run
            dups = duplicate_inserts(ins, r)
            dup_ratios = {d0["insert_ratio"] for d0 in dups}
            fresh = [x for x in ins if x not in dup_ratios]
            entry["inserted_ratios_before_duplicate_check"] = ins
            entry["duplicate_inserts"] = [
                dict(d0)
                for d0 in dups]
            entry["inserted_ratios"] = fresh
            entry["n_inserts_dropped_as_duplicates"] = len(dups)
            entry["phase_b_step"] = (br["hi"] - br["lo"]) / (PHASE_B_N_INSERTS + 1)
            entry["phase_b_step_grid_steps"] = (grid_step_position(br["hi"])
                                                - grid_step_position(br["lo"])) / (PHASE_B_N_INSERTS + 1)
            to_run.extend((beta, x) for x in fresh)
        derivation.append(entry)

    n_dup = sum(e.get("n_inserts_dropped_as_duplicates", 0) for e in derivation)
    print("  phase B: %d rows -> %d new points (%d duplicate inserts), seeds %s, n=%d, gain=%r"
          % (len(derivation), len(to_run), n_dup, seeds, n, gain), flush=True)
    points: List[Dict] = []
    n_reused = 0
    last_beta = None
    for b, r in to_run:
        if last_beta is not None and b != last_beta:
            _write_partial(ppath, run_key, points,
                           {"phase": "B", "last_completed_beta": last_beta,
                            "n_points_written": len(points)})
        v = v_th_for_ratio(b, r, i_cal, t_sub)
        label = "B_beta%g_r%.6g" % (b, r)
        if label in resume_from:
            pt = resume_from[label]
            n_reused += 1
            print("    [resumed] %s" % label, flush=True)
        else:
            pt = run_point(b, v, gain, seeds, n, device, cfg0, cal["_warm_y1"], label,
                           ratio_nominal=r, i_cal=i_cal, control_gain=gain)
            _print_point(pt)
        points.append(pt)
        last_beta = b
    _write_partial(ppath, run_key, points,
                   {"phase": "B", "last_completed_beta": last_beta,
                    "n_points_written": len(points)})

    merged = a_points + points
    steps = {e["beta"]: e.get("phase_b_step") for e in derivation}
    ra = analyse_rows(merged, steps)
    return {"points": points,
            "phase_b_derivation": derivation,
            "n_inserts_recorded_as_duplicates": n_dup,
            "phase_a_source": {"path": phase_a_path,
                               "measured_at_head": a.get("measured_at_head"),
                               "n_points": len(a_points),
                               "seeds": a.get("seeds"), "n_per_seed": a.get("n_per_seed"),
                               "control_gain_used": gain,
                               "calibration_drive_i_cal": i_cal,
                               "is_registered_run": a.get("is_registered_run")},
            "merged_row_analysis": ra,
            "row_analysis": ra,
            "falsifiers": falsifier_report(merged, ra, "B"),
            "summary": _verdict_counts(points),
            "summary_merged": _verdict_counts(merged),
            "seeds_used": seeds, "n_per_seed_used": n,
            "resume": {"partial_path": ppath, "n_points_reused_from_partial": n_reused}}


def run_phase_c(gains: List[float], seeds: List[int], n: int, device: str, cal: Dict,
                out: str, run_key: Dict, resume_from: Dict[str, Dict],
                phase_a_constancy: Optional[Dict]) -> Dict:
    cfg0 = SpikingLoopConfig()
    beta, v_th = float(cfg0.lif_tau_mem), float(cfg0.lif_v_threshold)
    fl = floor_analytic(cfg0)
    i_cal = cal["calibration_drive_i_cal"]
    control_gain = cal["control_gain_used"]
    warm_mean = sum(cal["_warm_y1"][s] for s in seeds) / len(seeds)
    ppath = partial_path_for(out)

    def ratio_of_gain(g: float) -> float:
        return (i_cal * (float(g) / float(control_gain))) / fl

    print("  phase C: %d gains at beta=%g V_th=%g (floor fixed at %.6f), seeds %s, n=%d"
          % (len(gains), beta, v_th, fl, seeds, n), flush=True)
    points: List[Dict] = []
    n_reused = 0
    for g in gains:
        label = "C_gain%.6g" % g
        if label in resume_from:
            pt = resume_from[label]
            n_reused += 1
            print("    [resumed] %s" % label, flush=True)
        else:
            pt = run_point(beta, v_th, g, seeds, n, device, cfg0, cal["_warm_y1"], label,
                           ratio_nominal=ratio_of_gain(g), i_cal=i_cal, control_gain=control_gain)
            _print_point(pt)
        points.append(pt)
        _write_partial(ppath, run_key, points,
                       {"phase": "C", "last_completed_gain": g, "n_points_written": len(points)})

    order = sorted(points, key=lambda p: p["gain"])
    gvals = [p["gain"] for p in order]
    gverd = [p["verdict"] for p in order]
    gratios = [p["ratio_nominal"] for p in order]
    # gain and ratio run the same way, so boundary_interval on the ratios, gain ends off the same indices
    riv = boundary_interval(gratios, gverd)
    giv: Dict = {"lo": None, "hi": None, "bounded": bool(riv["bounded"]),
                 "kind": riv["kind"]}
    ratio_to_gain = {round(float(r), 12): gv for r, gv in zip(gratios, gvals)}
    for end in ("lo", "hi"):
        if riv[end] is not None:
            giv[end] = ratio_to_gain.get(round(float(riv[end]), 12))

    gain_star_v1 = fl / warm_mean if warm_mean > 0 else None  # v1: drive crosses the fixed floor, ratio 1
    comparand, comparand_name = None, None
    if phase_a_constancy is not None and phase_a_constancy.get("evaluable"):
        comparand = phase_a_constancy["union_interval_ratio"]
        comparand_name = "phase A union"
    else:
        comparand = list(COMMITTED_ARMS_RATIO_BRACKET)
        comparand_name = "committed arms bracket (no --phase-a)"
    pc = {
        "gains": gvals, "verdicts": gverd, "ratios_nominal": gratios,
        "comparand_name": comparand_name,
        "measured_gain_boundary_interval": giv,
        "measured_ratio_boundary_interval": riv,
        "comparand_interval": comparand,
        "floor_held_fixed": fl,
        "warm_y1_median_mean_over_seeds": warm_mean,
        "v1_gain_star_predicted": gain_star_v1,
        "v1_prediction_inside_measured_gain_interval": interval_contains(giv, gain_star_v1),
        "v1_prediction_ratio_inside_measured_ratio_interval": interval_contains(riv, 1.0),
        "boundary_moved_with_gain": bool(len(set(gverd)) > 1),
        "falsifier_4_inputs": {"gains": gvals, "verdicts": gverd,
                               "boundary_moved_with_gain": bool(len(set(gverd)) > 1)},
    }
    return {"points": points, "phase_c_analysis": pc,
            "falsifiers": falsifier_report(points, None, "C", pc, phase_a_constancy),
            "summary": _verdict_counts(points),
            "resume": {"partial_path": ppath, "n_points_reused_from_partial": n_reused}}


def _verdict_counts(points: List[Dict]) -> Dict:
    c = {PASS: 0, FAIL: 0, INDETERMINATE: 0}
    for p in points:
        c[p["verdict"]] += 1
    disagree = [{"beta": p["beta"], "ratio_nominal": p["ratio_nominal"], "v_th": p["v_th"],
                 "floor_analytic": p["floor_analytic"],
                 "floor_measured_bisection": p.get("floor_measured_bisection"),
                 "delta": p.get("floor_abs_delta_analytic_vs_measured")}
                for p in points if p.get("floor_forms_agree_within_1e-6") is False]
    unmeasured = [{"beta": p["beta"], "ratio_nominal": p["ratio_nominal"], "v_th": p["v_th"]}
                  for p in points if p.get("floor_forms_agree_within_1e-6") is None]
    deltas = [p["floor_abs_delta_analytic_vs_measured"] for p in points
              if p.get("floor_abs_delta_analytic_vs_measured") is not None]
    # drifted past tol
    ratio_devs = [p["max_abs_rel_deviation_achieved_vs_nominal_ratio"] for p in points
                  if p.get("max_abs_rel_deviation_achieved_vs_nominal_ratio") is not None]
    drifted = [{"beta": p["beta"], "ratio_nominal": p["ratio_nominal"], "gain": p["gain"],
                "ratio_achieved_min": p["ratio_achieved_min"],
                "ratio_achieved_max": p["ratio_achieved_max"],
                "max_abs_rel_deviation": p["max_abs_rel_deviation_achieved_vs_nominal_ratio"]}
               for p in points if p.get("achieved_ratio_deviates_from_nominal_above_tol") is True]
    recompute_errs = [p["ratio_nominal_recompute_rel_error"] for p in points
                      if p.get("ratio_nominal_recompute_rel_error") is not None]
    return {"n_points": len(points), "n_pass": c[PASS], "n_fail": c[FAIL],
            "n_indeterminate": c[INDETERMINATE],
            "max_floor_abs_delta_analytic_vs_measured": (max(deltas) if deltas else None),
            "points_where_floor_forms_disagree": disagree,
            "points_where_the_bisection_returned_nothing": unmeasured,
            "achieved_ratio_report_tol": ACHIEVED_RATIO_REPORT_TOL,
            "max_abs_rel_deviation_achieved_vs_nominal_ratio_over_points":
                (max(ratio_devs) if ratio_devs else None),
            "n_points_where_achieved_ratio_deviates_above_tol": len(drifted),
            "points_where_achieved_ratio_deviates_above_tol": drifted,
            "max_ratio_nominal_recompute_rel_error":
                (max(recompute_errs) if recompute_errs else None)}


def _floats(s: str) -> List[float]:
    return [float(x) for x in str(s).split(",") if x.strip() != ""]


def _ints(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def default_out_for(phase: str) -> str:
    return str(_HERE.parents[2] / "results" / ("beta_r_plane_%s.json" % str(phase).upper()))


def main(argv: Optional[List[str]] = None) -> int:
    # --phase first, since the default --out depends on it
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--phase", default=None, choices=["A", "B", "C"],
                     help="A plane, B refine A's rows, C gain axis")
    known, _ = pre.parse_known_args(argv)

    ap = argparse.ArgumentParser(parents=[pre], description=__doc__.splitlines()[0])
    # None so phase B can inherit from phase A
    ap.add_argument("--seeds", default=None,
                    help="comma separated, default %s (phase B: as phase A)"
                         % (REGISTERED_SEEDS,))
    ap.add_argument("--n", type=int, default=None,
                    help="per seed, default %d (phase B: as phase A)"
                         % REGISTERED_N_PER_SEED)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=default_out_for(known.phase or "A"),
                    help="default: results/beta_r_plane_<PHASE>.json")
    ap.add_argument("--betas", default="", help="phase A, comma separated")
    ap.add_argument("--ratios", default="",
                    help="phase A, comma separated; V_th follows per row")
    ap.add_argument("--gains", default="", help="phase C, comma separated")
    ap.add_argument("--phase-a", dest="phase_a", default=default_out_for("A"),
                    help="phase B: required. phase C: optional comparand for check 4")
    ap.add_argument("--control-gain", dest="control_gain", type=float, default=None,
                    help="override instead of reading the artifact")
    ap.add_argument("--resume", 
                    help="reuse points in <out>.partial.json; refuses one from a different run")
    ap.add_argument("--self-test", 
                    help="pure-function checks only, no forward passes")
    a = ap.parse_args(argv)
    if a.phase is None:
        ap.error("--phase is required: A, B or C")

    # don't clobber a tracked artifact via the default --out
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)

    cfg0 = SpikingLoopConfig()
    self_tests = {"verdict_function": verdict_self_test(),
                  "phase_b_rule_and_ratio_intervals": bracket_self_test(),
                  "ratio_grid_construction": ratio_grid_self_test(),
                  "degenerate_branch_limit": degenerate_branch_limit_check(cfg0),
                  "committed_arms_bracket": committed_arms_self_test(),
                  "control_mask_field_removal": control_mask_field_self_test(),
                  "control_point_reproduction_gate": control_point_reproduction_self_test()}
    if a.self_test:
        print(json.dumps({k: v.get("verdict") for k, v in self_tests.items()}, indent=2), flush=True)
        print(json.dumps(self_tests["degenerate_branch_limit"]["exact_at_beta_1"], indent=2),
              flush=True)
        i_cal_st = self_tests["ratio_grid_construction"]["calibration_drive_used"]
        print("  I_cal = %r; V_th rows:" % i_cal_st, flush=True)
        return 0

    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but not available -> cpu", flush=True)
        device = "cpu"
    seeds_cli = _ints(a.seeds) if a.seeds else None
    n_cli = int(a.n) if a.n is not None else None
    betas = _floats(a.betas) if a.betas else list(PHASE_A_BETAS)
    ratios = _floats(a.ratios) if a.ratios else list(PHASE_A_RATIOS)

    a_doc = load_phase_a(a.phase_a) if a.phase == "B" else None
    if a.phase == "C":
        # optional for C, only used as check 4's comparand
        a_doc_c = load_phase_a(a.phase_a, required=False)
    else:
        a_doc_c = None
    if a_doc is not None:
        seeds = seeds_cli if seeds_cli is not None else [int(s) for s in a_doc["seeds"]]
        n = n_cli if n_cli is not None else int(a_doc["n_per_seed"])
    else:
        seeds = seeds_cli if seeds_cli is not None else list(REGISTERED_SEEDS)
        n = n_cli if n_cli is not None else REGISTERED_N_PER_SEED

    print("=== beta x r plane, phase %s (device=%s) ===" % (a.phase, device),
          flush=True)
    cal = calibrate(seeds, device, a.control_gain)
    gains = _floats(a.gains) if a.gains else phase_c_gains(cal["control_gain_used"])
    i_cal = cal["calibration_drive_i_cal"]
    t_sub = int(cfg0.lif_n_steps)

    if a.phase == "A":
        grid_run = {"betas": betas, "ratios": ratios,
                    "v_th_by_beta": {("%g" % b): [v_th_for_ratio(b, r, i_cal, t_sub)
                                                  for r in ratios] for b in betas}}
        grid_is_registered = betas == list(PHASE_A_BETAS) and ratios == list(PHASE_A_RATIOS)
    elif a.phase == "C":
        grid_run = {"beta": cfg0.lif_tau_mem, "v_th": cfg0.lif_v_threshold, "gains": gains}
        grid_is_registered = gains == phase_c_gains(cal["control_gain_used"])
    else:
        grid_run = {"derived_from_phase_a": a.phase_a, "n_inserts_per_row": PHASE_B_N_INSERTS}
        # B's grid comes from A's
        grid_is_registered = bool(a_doc.get("is_registered_run"))
    seeds_and_n_registered = (seeds == REGISTERED_SEEDS and n == REGISTERED_N_PER_SEED)
    is_registered_run = bool(grid_is_registered and seeds_and_n_registered
                             and a.control_gain is None)
    if not is_registered_run:
        print("  *** not the registered run, grid/seeds/n differ ***", flush=True)
    print("  floor(control) analytic=%.6f  I_cal=%.6f  control_gain=%r"
          % (cal["floor_control_analytic"], i_cal, cal["control_gain_used"]), flush=True)

    # anything that changes what a point means; --resume needs an exact match
    run_key = {
        "phase": a.phase, "prereg_commit": PREREG_COMMIT,
        "betas": (betas if a.phase == "A" else None),
        "ratios": (ratios if a.phase == "A" else None),
        "gains": (gains if a.phase == "C" else None),
        "phase_a_source": (a.phase_a if a.phase == "B" else None),
        "phase_a_head": (a_doc.get("measured_at_head") if a_doc is not None else None),
        "seeds": seeds, "n_per_seed": n, "device": device,
        "control_gain": cal["control_gain_used"], "calibration_drive": i_cal,
    }
    ppath = partial_path_for(a.out)
    resume_from: Dict[str, Dict] = {}
    resume_note = "not requested"
    if a.resume:
        resume_from, why = _load_partial(ppath, run_key)
        resume_note = why or ("reused %d points from %s" % (len(resume_from), ppath))
        print("  resume: %s" % resume_note, flush=True)
    elif os.path.exists(ppath):
        try:
            _prior = json.load(open(ppath))
            _pk = _prior.get("run_key") or {}
            _desc = ("%d points, betas_done=%s, seeds=%s, n=%s"
                     % (len(_prior.get("points") or []),
                        (_prior.get("progress") or {}).get("betas_done"),
                        _pk.get("seeds"), _pk.get("n_per_seed")))
        except Exception as exc:
            _desc = "unreadable (%s)" % exc
        resume_note = "overwriting existing partial"
        print("  *** partial exists at %s: %s" % (ppath, _desc), flush=True)
        print("  *** no --resume, so it gets overwritten; pass --resume or move it aside", flush=True)

    t0 = time.time()
    if a.phase == "A":
        body = run_phase_a(betas, ratios, seeds, n, device, cal, a.out, run_key, resume_from)
    elif a.phase == "B":
        body = run_phase_b(a_doc, a.phase_a, device, cal, seeds, n, a.out, run_key, resume_from)
    else:
        pa_const = None
        if a_doc_c is not None:
            pa_const = (a_doc_c.get("row_analysis") or {}).get("constancy")
        body = run_phase_c(gains, seeds, n, device, cal, a.out, run_key, resume_from, pa_const)
    elapsed = time.time() - t0

    cal_public = {k: v for k, v in cal.items() if not k.startswith("_")}
    doc: Dict = {
        "prereg": prereg_provenance(),
        "registered_thresholds": {
            "pass_fraction": PASS_FRACTION,
            "fail_fraction": FAIL_FRACTION,
            "scored_quantity": SCORED_QUANTITY,
            "unchanged_from_v1": True,
        },
        "registered_grid": {
            "phase_a_betas": list(PHASE_A_BETAS), "phase_a_ratios": list(PHASE_A_RATIOS),
            "phase_a_v_th_by_beta": {("%g" % b): [v_th_for_ratio(b, r, i_cal, t_sub)
                                                  for r in PHASE_A_RATIOS]
                                     for b in PHASE_A_BETAS},
            "calibration_drive_i_cal": i_cal,
            "phase_c_gains_spec": list(PHASE_C_GAINS_SPEC),
            "phase_c_gains_resolved": phase_c_gains(cal["control_gain_used"]),
            "seeds": list(REGISTERED_SEEDS), "n_per_seed": REGISTERED_N_PER_SEED,
            "committed_arms_ratio_bracket": list(COMMITTED_ARMS_RATIO_BRACKET),
        },
        "phase": a.phase,
        "grid_run": grid_run,
        "grid_is_registered": bool(grid_is_registered),
        "seeds_and_n_are_registered": bool(seeds_and_n_registered),
        "control_gain_overridden": a.control_gain is not None,
        "is_registered_run": is_registered_run,
        "seeds": seeds, "n_per_seed": n,
        "seeds_supplied_on_command_line": seeds_cli is not None,
        "n_supplied_on_command_line": n_cli is not None,
        "device": device, "torch_version": torch.__version__,
        "measured_at_head": _git(["rev-parse", "--short", "HEAD"]),
        "elapsed_seconds": round(elapsed, 1),
        "run_key": run_key,
        "resume_requested": bool(a.resume),
        "self_tests": self_tests,
        "committed_arms_ratio_brackets": _committed_arms_block(),
        "calibration": cal_public,
        "control_point_reproduction": control_point_reproduction(
            body["points"], seeds, n, cal["control_gain_used"]),
    }
    doc.update(body)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)

    # drop the partial if it is ours
    partial_removed, partial_note = False, "no partial file to remove"
    if os.path.exists(ppath):
        try:
            with open(ppath, encoding="utf-8") as fh:
                same_run = json.load(fh).get("run_key") == run_key
        except (OSError, ValueError) as exc:
            same_run, partial_note = False, "partial left in place; unreadable at cleanup: %s" % (exc,)
        if same_run:
            try:
                os.remove(ppath)
                partial_removed, partial_note = True, "partial removed"
            except OSError as exc:
                partial_note = "partial left in place; could not be removed: %s" % (exc,)
        elif partial_note == "no partial file to remove":
            partial_note = "partial left in place; it belongs to a different run"

    print("\n  === phase %s summary ===" % a.phase, flush=True)
    print("  %s" % json.dumps({k: v for k, v in doc["summary"].items()
                               if not isinstance(v, list)}), flush=True)
    if a.phase in ("A", "B"):
        ra = body["row_analysis"]
        c = ra["constancy"]
        print("  rows: %d, with a bounded interval: %d, unbracketed: %s"
              % (ra["n_rows"], ra["n_rows_with_bounded_interval"],
                 json.dumps(ra["unbracketed_rows_by_category"])), flush=True)
        for r in ra["rows"]:
            iv = r["boundary_interval"]
            print("    beta=%-5g r* in [%s, %s]  %s"
                  % (r["beta"], iv["lo"], iv["hi"],
                     "bracketed" if iv["bounded"] else ("unbracketed: %s"
                                                        % iv["unbracketed_category"])), flush=True)
        if c.get("evaluable"):
            print("  union of %d bounded intervals = [%.4f, %.4f], width %.3f steps (lo spread %.3f)"
                  % (c["n_bounded_rows"], c["union_interval_ratio"][0], c["union_interval_ratio"][1],
                     c["union_width_grid_steps"], c["lo_endpoint_spread_grid_steps"]), flush=True)
        else:
            print("  union not evaluable: %s" % c.get("reason"), flush=True)
        print("  rows with r = 1 inside the interval: %d of %d"
              % (ra["k_rows_where_v1_prediction_r_eq_1_is_inside_interval"], ra["n_rows"]),
              flush=True)
    if a.phase == "C":
        pc = body["phase_c_analysis"]
        print("  gain boundary %s -> ratio boundary %s (comparand %s: %s)"
              % ([pc["measured_gain_boundary_interval"]["lo"],
                  pc["measured_gain_boundary_interval"]["hi"]],
                 [pc["measured_ratio_boundary_interval"]["lo"],
                  pc["measured_ratio_boundary_interval"]["hi"]],
                 pc["comparand_name"], pc["comparand_interval"]), flush=True)
    for k, v in doc["falsifiers"].items():
        print("  %-52s %s" % (k, ("fires" if v.get("fires") else "does not fire")
                              if v.get("evaluable_here") else "not evaluable here"),
              flush=True)
    print("  achieved-vs-nominal ratio: max |rel dev| = %r over %d points, above tol at %d"
          % (doc["summary"]["max_abs_rel_deviation_achieved_vs_nominal_ratio_over_points"],
             doc["summary"]["n_points"],
             doc["summary"]["n_points_where_achieved_ratio_deviates_above_tol"]), flush=True)
    # A and B have no control point on the grid
    _cpr = doc["control_point_reproduction"]
    _cpr_reason = _cpr.get("reason")
    print("  control-point reproduction: %s%s"
          % (_cpr["verdict"], (" (%s)" % _cpr_reason) if _cpr_reason else ""), flush=True)
    if _cpr["verdict"] in ("N/A", None):
        print("  (control point only on C)", flush=True)
    print("  self-tests: %s" % json.dumps({k: v.get("verdict") for k, v in self_tests.items()}),
          flush=True)
    print("  wrote %s  [%s]" % (a.out, partial_note), flush=True)
    if not partial_removed and os.path.exists(ppath):
        print("  [warn] %s -> %s" % (partial_note, ppath), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
