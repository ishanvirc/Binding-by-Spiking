# frozen crit-2 (bottleneck latency) + stimulus gen. don't edit.
# lat90 as in Mollard 2026
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch  # noqa: F401  before scipy, or the two openmp runtimes clash (libiomp5md)
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.tasks.curve_tracing import (Stimulus, Coord, render_rgb, render,
                                         cell_to_block_center, active_elem_px)
from mvbasnn.common.seeding import make_rng
from mvbasnn.rate_loop.model import rgb_to_input

GO_BAR = 0.85
LAT_FRAC_PRIMARY = 0.90  # lat90, not lat33
FLAT_TOL = 0.5
DENSE_GAPS = (5, 4, 3, 2, 1)
BOTTLENECK_CURVE_LEN = 24
GRID = 36


def latency_fraction(timecourse: Sequence[float], frac: float) -> float:
    # first step at which the timecourse reaches frac of its own max; nan if it never rises above 0
    tc = np.asarray(timecourse, dtype=float)
    if tc.size == 0:
        return float("nan")
    peak = float(tc.max())
    if peak <= 0.0:
        return float("nan")
    hits = np.nonzero(tc >= frac * peak)[0]
    return float(hits[0]) if hits.size else float("nan")


def lat90(timecourse: Sequence[float]) -> float:
    return latency_fraction(timecourse, LAT_FRAC_PRIMARY)


def bottleneck_signature(lat_before_by_gap: Sequence[float], lat_after_by_gap: Sequence[float],
                         gap_series: Sequence[float], flat_tol: float = FLAT_TOL) -> Dict[str, object]:
    gaps = np.asarray(gap_series, dtype=float)
    lb = np.asarray(lat_before_by_gap, dtype=float)
    la = np.asarray(lat_after_by_gap, dtype=float)
    if not (gaps.shape == lb.shape == la.shape):
        raise ValueError("gap_series, lat_before_by_gap, lat_after_by_gap must align")
    if gaps.size < 2:
        raise ValueError("need >=2 gap conditions to estimate slopes")
    before_slope = float(stats.linregress(gaps, lb).slope)
    after_slope = float(stats.linregress(gaps, la).slope)
    widest = int(np.argmax(gaps))
    ordering_holds = bool(la[widest] > lb[widest])
    ordering_margin = float(la[widest] - lb[widest])
    selectivity_holds = bool(
        (abs(before_slope) <= flat_tol)
        and (after_slope < 0.0)
        and (after_slope < before_slope - flat_tol)
    )
    return {
        "before_slope": before_slope,
        "after_slope": after_slope,
        "ordering_margin": ordering_margin,
        "ordering_holds": ordering_holds,
        "selectivity_holds": selectivity_holds,
        "passes": bool(ordering_holds and selectivity_holds),
    }


def _unit_timecourse(traj: List, unit, grid: int) -> List[float]:
    r, c = cell_to_block_center(unit, active_elem_px())  # luminance: identity; oriented: cell -> block centre
    return [float(y1[0, :, r, c].sum().item()) for (_y0, y1, _y2) in traj]


def make_bottleneck_set(gaps: Sequence[int] = DENSE_GAPS, curve_len: int = BOTTLENECK_CURVE_LEN,
                        grid: int = GRID, seed: int = 2,
                        placement_seed: Optional[int] = None) -> List[Stimulus]:
    # frozen copy of curve_tracing.make_bottleneck_set, no angle option. seed is unused
    if placement_seed is None:
        c0 = (grid - curve_len) // 2  # canonical
        cb_idx = curve_len // 2
        r_t = grid // 2
    else:
        prng = make_rng(int(placement_seed))  # separate from seed
        c0 = int(prng.integers(0, (grid - curve_len) + 1))
        lo = max(2, curve_len // 4)
        hi = min(curve_len - 3, (3 * curve_len) // 4)
        cb_idx = int(prng.integers(lo, hi + 1))  # both populations non-empty
        max_sep = int(max(gaps)) + max(cb_idx, curve_len - 1 - cb_idx)
        r_hi = grid - 1 - max_sep  # room for the widest distractor excursion
        r_lo = max(1, r_hi - 6)
        r_t = int(prng.integers(r_lo, r_hi + 1)) if r_hi >= r_lo else max(1, r_hi)
    cols = list(range(c0, c0 + curve_len))
    c_b = cols[cb_idx]
    out: List[Stimulus] = []
    for gap in gaps:
        # distractor sep(c) = gap + |c - c_b|, clipped to the grid
        target = [(r_t, c) for c in cols]
        distractor: List[Coord] = []
        for c in cols:
            sep = int(gap) + abs(c - c_b)
            r_d = min(r_t + sep, grid - 1)
            distractor.append((r_d, c))
        before = [(r_t, c) for c in cols if c < c_b]
        after = [(r_t, c) for c in cols if c > c_b]
        out.append(
            Stimulus(
                grid=grid,
                target_path=target,
                distractor_path=distractor,
                cue=target[0],
                target_end=target[-1],
                distractor_end=distractor[-1],
                length=curve_len,
                kind="bottleneck",
                gap_px=int(gap),
                bottleneck_loc=(r_t, c_b),
                before_units=before,
                after_units=after,
            )
        )
    return out


def crit2_latency_2b(net, grid: Optional[int] = None, placement_seed: Optional[int] = None) -> Dict:
    # nanmean over live units; all dead at a gap -> not evaluable
    grid = grid or GRID
    dev = next(net.parameters()).device
    stims = make_bottleneck_set(gaps=DENSE_GAPS, curve_len=BOTTLENECK_CURVE_LEN, grid=grid,
                                placement_seed=placement_seed)
    gaps, lat_before, lat_after = [], [], []
    dead_b, dead_a, nonconv, y1peak = [], [], [], []
    for s in stims:
        _, info = net(rgb_to_input(render(s)).to(dev), record=True)
        traj = info["traj"]
        lb = [lat90(_unit_timecourse(traj, u, grid)) for u in s.before_units]
        la = [lat90(_unit_timecourse(traj, u, grid)) for u in s.after_units]
        dead_b.append(float(np.mean([1.0 if np.isnan(x) else 0.0 for x in lb])) if lb else 1.0)
        dead_a.append(float(np.mean([1.0 if np.isnan(x) else 0.0 for x in la])) if la else 1.0)
        gaps.append(float(s.gap_px))
        lat_before.append(float(np.nanmean(lb)) if (lb and not all(np.isnan(lb))) else float("nan"))
        lat_after.append(float(np.nanmean(la)) if (la and not all(np.isnan(la))) else float("nan"))
        nonconv.append(0.0 if info.get("converged") else 1.0)
        y1peak.append(max((float(y1.max()) for (_a, y1, _b) in traj), default=0.0))
    evaluable = not (any(np.isnan(lat_before)) or any(np.isnan(lat_after)))
    out = {"gaps": gaps, "lat_before": lat_before, "lat_after": lat_after,
           "dead_before_frac": dead_b, "dead_after_frac": dead_a,
           "nonconvergent_frac": float(np.mean(nonconv)),
           "y1_peak_mean": float(np.mean(y1peak)), "evaluable": evaluable,
           "placement_seed": placement_seed}
    if evaluable:
        out.update(bottleneck_signature(lat_before, lat_after, gaps))
    else:
        out.update({"passes": False, "ordering_holds": None, "selectivity_holds": None})
    return out


def _per_unit_lats(net, grid: int = GRID, placement_seed: Optional[int] = None) -> List[Dict]:
    dev = next(net.parameters()).device
    stims = make_bottleneck_set(gaps=DENSE_GAPS, curve_len=BOTTLENECK_CURVE_LEN, grid=grid,
                                placement_seed=placement_seed)
    out = []
    for s in stims:
        _, info = net(rgb_to_input(render(s)).to(dev), record=True)
        traj = info["traj"]
        bd = {tuple(u): lat90(_unit_timecourse(traj, u, grid)) for u in s.before_units}
        ad = {tuple(u): lat90(_unit_timecourse(traj, u, grid)) for u in s.after_units}
        out.append({"gap": float(s.gap_px), "before": bd, "after": ad})
    return out


def crit2_emergence_delta(net, identity_net, delta_slope: float, delta_ord: float,
                          baseline=None, placement_seed: Optional[int] = None) -> Dict:
    # vs identity net, common live units only.
    # baseline = frozen (after_slope, margin); None -> recompute from identity_net (not the same thing)
    su = _per_unit_lats(net, grid=GRID, placement_seed=placement_seed)
    iu = _per_unit_lats(identity_net, grid=GRID, placement_seed=placement_seed)
    gaps, sub_lb, sub_la, id_lb, id_la, n_cb, n_ca = [], [], [], [], [], [], []
    for sg, ig in zip(su, iu):
        gaps.append(sg["gap"])
        cb = [u for u in sg["before"] if (not np.isnan(sg["before"][u])) and (u in ig["before"])
              and (not np.isnan(ig["before"][u]))]
        ca = [u for u in sg["after"] if (not np.isnan(sg["after"][u])) and (u in ig["after"])
              and (not np.isnan(ig["after"][u]))]
        n_cb.append(len(cb)); n_ca.append(len(ca))
        sub_lb.append(float(np.mean([sg["before"][u] for u in cb])) if cb else float("nan"))
        sub_la.append(float(np.mean([sg["after"][u] for u in ca])) if ca else float("nan"))
        id_lb.append(float(np.mean([ig["before"][u] for u in cb])) if cb else float("nan"))
        id_la.append(float(np.mean([ig["after"][u] for u in ca])) if ca else float("nan"))
    g = np.asarray(gaps, dtype=float)
    evaluable = not (any(np.isnan(sub_la)) or any(np.isnan(sub_lb)))
    if not evaluable:
        return {"emerges": False, "evaluable": False, "n_common_before": n_cb,
                "n_common_after": n_ca}
    widest = int(np.argmax(g))
    sub_after_slope = float(stats.linregress(g, np.asarray(sub_la)).slope)
    sub_ordering_margin = float(sub_la[widest] - sub_lb[widest])
    if baseline is not None:
        base_after_slope, base_ordering_margin = float(baseline[0]), float(baseline[1])
    else:
        base_after_slope = float(stats.linregress(g, np.asarray(id_la)).slope)
        base_ordering_margin = float(id_la[widest] - id_lb[widest])
    sharper_slope = bool(sub_after_slope <= base_after_slope - float(delta_slope))
    larger_margin = bool(sub_ordering_margin >= base_ordering_margin + float(delta_ord))
    return {"emerges": bool(sharper_slope or larger_margin), "evaluable": True,
            "sub_after_slope": sub_after_slope, "sub_ordering_margin": sub_ordering_margin,
            "base_after_slope": base_after_slope, "base_ordering_margin": base_ordering_margin,
            "sharper_slope": sharper_slope, "larger_margin": larger_margin,
            "delta_slope": float(delta_slope), "delta_ord": float(delta_ord),
            "n_common_before": n_cb, "n_common_after": n_ca,
            "baseline_source": "frozen_tuple" if baseline is not None else "identity_net_common_set"}
