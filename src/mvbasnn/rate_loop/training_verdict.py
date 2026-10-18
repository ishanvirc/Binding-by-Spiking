# go/no-go on the relearnn rate nets: crit1 acc >= GO_BAR every seed,
# crit2 lat90 before vs after as the gap narrows, >= 2 seeds
from __future__ import annotations
# repo-relative inputs, MVBA_REPO_ROOT overrides
def _repo(rel):
    import os as _os, pathlib as _pl
    root = _os.environ.get("MVBA_REPO_ROOT")
    if not root:
        for parent in _pl.Path(__file__).resolve().parents:
            if (parent / "pyproject.toml").is_file():
                root = parent
                break
    if root is None:
        raise RuntimeError("repo root not found; set MVBA_REPO_ROOT")
    return str(_pl.Path(root) / rel)

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import Stage1RateRNN, FFScaleSelect, rgb_to_input
from mvbasnn.tasks.curve_tracing import (make_accuracy_set, make_bottleneck_set, render_rgb,
                                         render, argmax_to_geometry, cell_to_block_center,
                                         active_elem_px)
from mvbasnn.metrics.accuracy import curve_tracing_accuracy
from mvbasnn.metrics.bottleneck_latency import lat90, bottleneck_signature
from mvbasnn.common.config import DEFAULT
from mvbasnn.common.seeding import make_rng

GO_BAR = 0.85
# = make_bottleneck_set default. len 7 puts before/after ~3 px apart, ordering is noise
BOTTLENECK_CURVE_LEN = 24
DENSE_GAPS = [5, 4, 3, 2, 1]  # denser than the default [5,3,1], the effect sits at the narrow gaps


def load_net(path: str) -> Stage1RateRNN:
    net = Stage1RateRNN(FFScaleSelect())
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


@torch.no_grad()
def crit1_accuracy(net: Stage1RateRNN, n: int = 500, grid: int = DEFAULT.task.grid, seed: int = 4242) -> Dict:
    stims, n_excluded = make_accuracy_set(n=n, two_tier_solvable=True, seed=seed)
    sel, tgt = [], []
    for s in stims:
        q, _ = net(rgb_to_input(render(s)))
        flat = int(q.reshape(-1).argmax().item())
        sel.append(argmax_to_geometry(flat, q.shape[-1], active_elem_px()))
        tgt.append(s.target_end)
    acc, ci, n_eval = curve_tracing_accuracy(sel, tgt, return_ci=True)
    return {"acc": float(acc), "ci": [float(ci[0]), float(ci[1])], "n": n_eval,
            "n_excluded_by_oq11_filter": int(n_excluded), "passes": bool(acc >= GO_BAR)}


@torch.no_grad()
def _unit_timecourse(traj: List, unit, grid: int) -> List[float]:
    r, c = cell_to_block_center(unit, active_elem_px())  # luminance: identity; oriented: cell -> block centre
    return [float(y1[0, :, r, c].sum().item()) for (_y0, y1, _y2) in traj]


@torch.no_grad()
def crit2_latency(net: Stage1RateRNN, grid: int = DEFAULT.task.grid) -> Dict:
    stims = make_bottleneck_set(gaps=DENSE_GAPS, curve_len=BOTTLENECK_CURVE_LEN, grid=grid)
    gaps, lat_before, lat_after, y2_norms = [], [], [], []
    for s in stims:
        _, info = net(rgb_to_input(render(s)), record=True)
        traj = info["traj"]
        lb = [lat90(_unit_timecourse(traj, u, grid)) for u in s.before_units]
        la = [lat90(_unit_timecourse(traj, u, grid)) for u in s.after_units]
        gaps.append(float(s.gap_px))
        lat_before.append(float(np.mean(lb)) if lb else float("nan"))
        lat_after.append(float(np.mean(la)) if la else float("nan"))
        # is hidden2 active during the spread
        y2_norms.append(float(np.mean([float(y2.norm().item()) for (_a, _b, y2) in traj])))
    sig = bottleneck_signature(lat_before, lat_after, gaps)
    return {"gaps": gaps, "lat_before": lat_before, "lat_after": lat_after,
            "l2_y2_norm_mean": float(np.mean(y2_norms)), **sig}


def run_verdict(seeds=(0, 1, 2), arm: str = "relearnn", net_dir: str = _repo("results"),
                write_json: str = _repo("results/go_nogo_verdict.json")) -> Dict:
    import json

    per_seed = {}
    for sd in seeds:
        net = load_net(f"{net_dir}/curric_{arm}_seed{sd}.pt")
        c1 = crit1_accuracy(net, seed=4242 + sd)
        c2 = crit2_latency(net)
        per_seed[f"{arm}_seed{sd}"] = {"crit1": c1, "crit2": c2}
    accs = [per_seed[k]["crit1"]["acc"] for k in per_seed]
    crit1_pass = bool(len(accs) >= 1 and min(accs) >= GO_BAR)  # min not mean, a mean hides one seed collapsing
    crit2_pass = bool(sum(per_seed[k]["crit2"]["passes"] for k in per_seed) >= 2)
    verdict = "GO" if (crit1_pass and crit2_pass) else "NO-GO"
    out = {
        "verdict": verdict, "arm": arm,
        "crit1_pass": crit1_pass,
        "crit1_min_acc": float(min(accs)) if accs else float("nan"),
        "crit1_mean_acc": float(np.mean(accs)),
        "crit2_pass": crit2_pass,
        "per_seed": per_seed,
    }
    if write_json:
        with open(write_json, "w") as f:
            json.dump(out, f, indent=2)
    return out


def _smoke() -> None:
    p = _repo("results/checkpoints/loop_relearnn.pt")
    if not Path(p).exists():
        print("skip, no %s" % p)
        return
    net = load_net(p)
    c1 = crit1_accuracy(net, n=200, seed=4242)
    print("crit1 seed0 n=200: acc %.3f ci %s excluded %d passes %s" % (
        c1['acc'], c1['ci'], c1['n_excluded_by_oq11_filter'], c1['passes']))
    c2 = crit2_latency(net)
    print("crit2 seed0: gaps", c2['gaps'])
    print("  lat_before", [round(x, 1) for x in c2['lat_before']], " lat_after", [round(x, 1) for x in c2['lat_after']])
    print("  before_slope %.3f after_slope %.3f ordering %s selectivity %s passes %s" % (
        c2['before_slope'], c2['after_slope'], c2['ordering_holds'], c2['selectivity_holds'], c2['passes']))
    print("  y2_norm_mean %.3f" % c2['l2_y2_norm_mean'])
    print("ok")


if __name__ == "__main__":
    _smoke()
