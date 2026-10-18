# -*- coding: utf-8 -*-
# does the frozen loop keep tracing on curves 3x+ longer than its training length.
# A: far-end field vs budget, B: crit-1 on mislead pairs
from __future__ import annotations
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # src/ on path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import numpy as np
import torch

from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render, active_elem_px, argmax_to_geometry
from mvbasnn.common.seeding import make_rng
from mvbasnn.rate_loop.model import rgb_to_input
from mvbasnn.spiking_port.front_end_training import build_2b_net

_HERE = os.path.dirname(os.path.abspath(__file__))
ELEM = 5
GAMMA2, HIDDEN, NBLOCKS = 0.5, 64, 3


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def geodesic_cap(grid):
    # t_max = 2 x geodesic diameter of the compute grid = 4*(compute-1), one cap for every length
    compute = grid * ELEM
    return 4 * (compute - 1)


def build_n3(seed, grid, t_max, ff_path, stage1, ckpt_dir, device):
    net = build_2b_net(stage1, ff_path=ff_path, gamma2=GAMMA2, freeze_loop=True, hidden=HIDDEN, n_blocks=NBLOCKS)
    net.sidecar.grid = grid * ELEM
    net.sidecar.t_max = t_max
    ck = os.path.join(ckpt_dir, f"checkpoints/front_end_seed{seed}.pt")
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def forward_record(net, s, device, grid, budget=None):
    # budget overrides t_max for this call
    if budget is not None:
        old = net.sidecar.t_max
        net.sidecar.t_max = int(budget)
    with active_render("oriented", ELEM):
        x = rgb_to_input(render(s)).to(device)
        q, info = net(x)
    if budget is not None:
        net.sidecar.t_max = old
    y1 = info["Y"][1].detach()[0].float().cpu().numpy()  # (c1, H, W)
    fmap = np.abs(y1).max(axis=0)
    field = fmap.reshape(grid, ELEM, grid, ELEM).max(axis=(1, 3))  # (grid,grid) block max
    # ELEM explicit: active_elem_px() is the wrong default out here, outside the render context
    sel = argmax_to_geometry(int(q.reshape(-1).argmax().item()), q.shape[-1], ELEM)
    cn = [float(v) for v in info["conv_norms"]]
    y1norm = float(np.linalg.norm(y1))
    return field, sel, cn, int(info["steps"]), y1norm


# stimuli: proximity-misleading pairs + per-pair checks

def _is_mislead(s):
    # distractor end strictly nearer the cue than the target end, so nearest-blue guesses wrong
    cue = np.asarray(s.cue, float)
    dt = float(np.linalg.norm(np.asarray(s.target_end, float) - cue))
    dd = float(np.linalg.norm(np.asarray(s.distractor_end, float) - cue))
    return dd < dt


def _chain_ok(path, grid):
    if len(set(map(tuple, path))) != len(path):
        return False
    for (a, b) in zip(path[:-1], path[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False
    for (r, c) in path:
        if not (0 <= r < grid and 0 <= c < grid):
            return False
    return True


def validate_pair(s, L, grid, min_sep):
    # min_sep: a gap of 2 leaks between curves
    tp, dp = list(map(tuple, s.target_path)), list(map(tuple, s.distractor_path))
    if len(tp) != L or len(dp) != L:
        return False
    if not (_chain_ok(tp, grid) and _chain_ok(dp, grid)):
        return False
    tset, dset = set(tp), set(dp)
    if tset & dset:
        return False
    ta = np.asarray(tp); da = np.asarray(dp)
    sep = min(int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) for a in ta for b in da) if len(ta) * len(da) <= 40000 \
        else _min_sep_fast(ta, da)
    if sep <= min_sep:
        return False
    ends = {tuple(s.target_end), tuple(s.distractor_end)}
    if len(ends) != 2:
        return False
    if tuple(s.cue) != tp[0]:
        return False
    return True


def _min_sep_fast(ta, da):
    m = 10 ** 9
    for a in ta:
        d = np.maximum(np.abs(da[:, 0] - a[0]), np.abs(da[:, 1] - a[1])).min()
        if d < m:
            m = int(d)
    return m


def gen_mislead_pairs(n, L, grid, seed, min_sep, gen_cap=None):
    # can come back short if L doesn't pack
    rng = make_rng(seed)
    out, att, cap = [], 0, (gen_cap if gen_cap else 800 * n + 40000)
    while len(out) < n and att < cap:
        att += 1
        try:
            s = make_curve_stimulus(rng, L, grid)
        except RuntimeError:
            continue
        if _is_mislead(s) and validate_pair(s, L, grid, min_sep):
            out.append(s)
    return out, att


def gen_long_curves(n, L, grid, seed, min_sep):
    rng = make_rng(seed)
    out, att, cap = [], 0, 800 * n + 40000
    while len(out) < n and att < cap:
        att += 1
        try:
            s = make_curve_stimulus(rng, L, grid)
        except RuntimeError:
            continue
        if validate_pair(s, L, grid, min_sep):
            out.append(s)
    return out, att


# stage A: field survival

def stage_a(net, curves, device, grid, budgets, settle_rel):
    # flat below reach at the cap = attenuation, still rising = raise the cap
    # gt only locates the far end, never feeds a readout
    recs = []
    cap = net.sidecar.t_max
    for s in curves:
        te = tuple(s.target_end)
        cue = tuple(s.cue)
        by_budget = []
        for b in budgets:
            field, _sel, cn, steps, y1n = forward_record(net, s, device, grid, budget=b)
            B = float(np.median(field))
            far = float(field[te[0], te[1]])
            # near-cue reference R: 90th pct within chebyshev radius 3 of the cue
            r0, c0 = cue
            disk = field[max(0, r0 - 3):r0 + 4, max(0, c0 - 3):c0 + 4].reshape(-1)
            R = float(np.percentile(disk, 90))
            rel = (cn[-1] / y1n) if (cn and y1n > 0) else None
            settled = bool(rel is not None and rel <= settle_rel)
            ceiling = bool(steps >= b and not settled)
            by_budget.append({"budget": int(b), "steps": steps, "far_amp": round(far, 5),
                              "bg_median": round(B, 5), "near_cue_R": round(R, 5),
                              "far_over_bg": round(far / B, 4) if B > 0 else None,
                              "far_frac_of_R": round((far - B) / (R - B), 4) if (R - B) > 1e-9 else None,
                              "rel_dY1": round(rel, 5) if rel is not None else None,
                              "settled": settled, "ceiling_bound": ceiling})
        full = by_budget[-1]
        far_series = [x["far_amp"] for x in by_budget]
        rising = far_series[-1] > far_series[-2] * 1.02 if len(far_series) >= 2 else False
        recs.append({"len": len(s.target_path), "cue": list(cue), "target_end": list(te),
                     "by_budget": by_budget, "far_over_bg_at_cap": full["far_over_bg"],
                     "far_frac_of_R_at_cap": full["far_frac_of_R"], "still_rising_at_cap": bool(rising),
                     "settled_at_cap": full["settled"], "ceiling_bound_at_cap": full["ceiling_bound"]})
    fob = [r["far_over_bg_at_cap"] for r in recs if r["far_over_bg_at_cap"] is not None]
    frac = [r["far_frac_of_R_at_cap"] for r in recs if r["far_frac_of_R_at_cap"] is not None]
    rising_any = any(r["still_rising_at_cap"] for r in recs)
    return {"cap": cap, "n_curves": len(curves), "records": recs,
            "median_far_over_bg_at_cap": round(float(np.median(fob)), 4) if fob else None,
            "median_far_frac_of_R_at_cap": round(float(np.median(frac)), 4) if frac else None,
            "any_still_rising_at_cap": bool(rising_any)}


# stage B: selection

def crit1_on(net, pairs, device, grid, budget=None):
    # chance 0.5
    if not pairs:
        return None, 0, None
    correct = 0
    steps_list = []
    for s in pairs:
        _field, sel, _cn, steps, _y1n = forward_record(net, s, device, grid, budget=budget)
        if sel == tuple(s.target_end):
            correct += 1
        steps_list.append(int(steps))
    med_steps = float(np.median(steps_list)) if steps_list else None
    return correct / len(pairs), len(pairs), med_steps


def stage_b(net_by_seed, lengths, grid, device, n_each, seeds, min_sep, budgets_subset, gen_cap=None):
    by_length = []
    stim_by_L = {}  # same stimuli for every seed
    for L in lengths:
        _t0 = time.time()
        pairs, att = gen_mislead_pairs(n_each, L, grid, seed=9000 + L, min_sep=min_sep, gen_cap=gen_cap)
        stim_by_L[L] = pairs
        row = {"len": L, "n_mislead": len(pairs), "gen_attempts": att, "crit1_per_seed": {}, "iters_per_seed": {}}
        for sd in seeds:
            c1, n, msteps = crit1_on(net_by_seed[sd], pairs, device, grid)
            row["crit1_per_seed"][str(sd)] = round(c1, 4) if c1 is not None else None
            row["iters_per_seed"][str(sd)] = round(msteps, 1) if msteps is not None else None
        vals = [v for v in row["crit1_per_seed"].values() if v is not None]
        row["crit1_mean"] = round(float(np.mean(vals)), 4) if vals else None
        row["crit1_min_seed"] = round(float(np.min(vals)), 4) if vals else None
        ivals = [v for v in row["iters_per_seed"].values() if v is not None]
        row["median_iters"] = round(float(np.median(ivals)), 1) if ivals else None
        by_length.append(row)
        print(f"[B]   L{L:3d} n={len(pairs):3d} crit1={row['crit1_mean']} (min seed {row['crit1_min_seed']}) "
              f"median_iters={row['median_iters']} ({att} att, {time.time()-_t0:.0f}s)", flush=True)
    # longest L, first seed only
    longest = max(lengths)
    plateau = []
    _capped = getattr(net_by_seed[seeds[0]].sidecar, "fixed_iters", None) is not None
    if _capped:
        print("[B]   plateau check skipped (fixed_iters ignores the budget)", flush=True)
    else:
        print(f"[B]   plateau check at L{longest} ({len(budgets_subset)} budgets, seed {seeds[0]})", flush=True)
        for b in budgets_subset:
            c1, n, _ = crit1_on(net_by_seed[seeds[0]], stim_by_L[longest], device, grid, budget=b)
            plateau.append({"budget": int(b), "crit1": round(c1, 4) if c1 is not None else None, "n": n})
    return {"lengths": lengths, "n_each": n_each, "seeds": seeds, "by_length": by_length,
            "plateau_check_len": longest, "crit1_vs_budget": plateau}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=66)  # % 6 == 0 (compute % 30 == 0 for the feedback round trip), so 66 not 64
    ap.add_argument("--stage", default="AB", choices=["A", "B", "AB"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lengths", default="30,90,120,150")  # 30 anchor + L >= 3*L_train
    ap.add_argument("--n_each", type=int, default=30)  # mislead pairs per length
    ap.add_argument("--n_a", type=int, default=8)  # stage A long curves
    ap.add_argument("--len_a", type=int, default=150)
    ap.add_argument("--settle_rel", type=float, default=1e-3)  # ||dY1||/||Y1|| settle threshold, stage A only
    ap.add_argument("--min_sep", type=int, default=2)  # inter-curve separation > this, px
    ap.add_argument("--gen_cap", type=int, default=None,
                    help="max reject-sampling attempts, default 800*n+40000")
    ap.add_argument("--ff_path", default=os.path.join(_HERE, "..", "..", "..", "results", "checkpoints", "scale_selection_group.pt"))
    ap.add_argument("--stage1", default=os.path.join(_HERE, "..", "..", "..", "results", "checkpoints/loop_relearnn.pt"))
    ap.add_argument("--ckpt_dir", default=os.path.join(_HERE, "..", "..", "..", "results"))
    ap.add_argument("--out", default=os.path.join(_HERE, "..", "..", "..", "results", "length_extrapolation.json"))
    ap.add_argument("--device", default=None, help="cpu or cuda, default auto")
    ap.add_argument("--fixed_iters", type=int, default=None,
                    help="run exactly K settle steps, norm halt off (K=116 is the L30 median on grid 66)")
    a = ap.parse_args()
    # hack: walk up to find mvbasnn/
    import os as _os, sys as _sys
    _gp = _os.path.dirname(_os.path.abspath(__file__))
    while _gp != _os.path.dirname(_gp) and not _os.path.isdir(_os.path.join(_gp, "mvbasnn")):
        _gp = _os.path.dirname(_gp)
    if _gp not in _sys.path:
        _sys.path.insert(0, _gp)
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    assert a.grid % 6 == 0, f"grid must be %6==0 (compute %30==0); got {a.grid} (nearest to 64 is 66)"
    dev = a.device if a.device else _device()
    seeds = [int(x) for x in a.seeds.split(",")]
    lengths = [int(x) for x in a.lengths.split(",")]
    cap = geodesic_cap(a.grid)
    budgets = sorted(set(int(x) for x in np.unique(np.linspace(cap // 12, cap, 10).astype(int))))  # 10 budgets up to the cap
    print(f"[cfg] grid={a.grid} compute={a.grid*ELEM} cap={cap} dev={dev} seeds={seeds} "
          f"lengths={lengths} n_each={a.n_each} settle_rel={a.settle_rel} min_sep>{a.min_sep}", flush=True)

    nets = {sd: build_n3(sd, a.grid, cap, a.ff_path, a.stage1, a.ckpt_dir, dev) for sd in seeds}
    if a.fixed_iters is not None:
        for sd in seeds:
            nets[sd].sidecar.fixed_iters = int(a.fixed_iters)
        print(f"[fixed_iters] exactly {a.fixed_iters} steps, norm halt off", flush=True)
    result = {"grid": a.grid,
              "compute": a.grid * ELEM, "cap_t_max": cap,
              "device": dev, "settle_rel": a.settle_rel, "min_sep_gt": a.min_sep, "elem": ELEM,
              "fixed_iters": a.fixed_iters,
              "settle_mode": ("adaptive settle" if a.fixed_iters is None
                              else f"fixed {a.fixed_iters} steps"),
              "seeds": seeds}

    if a.stage in ("A", "AB"):
        t0 = time.time()
        curves, att = gen_long_curves(a.n_a, a.len_a, a.grid, seed=4242, min_sep=a.min_sep)
        print(f"[A] {len(curves)}/{a.n_a} long curves L={a.len_a} ({att} attempts)", flush=True)
        result["stage_A"] = stage_a(nets[seeds[0]], curves, dev, a.grid, budgets, a.settle_rel)
        sa = result["stage_A"]
        print(f"[A] median far/bg @cap={sa['median_far_over_bg_at_cap']} "
              f"far_frac_of_R@cap={sa['median_far_frac_of_R_at_cap']} still_rising={sa['any_still_rising_at_cap']} "
              f"({time.time()-t0:.0f}s)", flush=True)

    if a.stage in ("B", "AB"):
        t0 = time.time()
        budgets_subset = sorted(set(int(x) for x in np.unique(np.linspace(cap // 6, cap, 6).astype(int))))
        result["stage_B"] = stage_b(nets, lengths, a.grid, dev, a.n_each, seeds, a.min_sep, budgets_subset, gen_cap=a.gen_cap)
        sb = result["stage_B"]
        print("[B] crit-1 by length (mean / min seed):")
        for r in sb["by_length"]:
            print(f"    L{r['len']:3d} n={r['n_mislead']:3d}  crit1={r['crit1_mean']} (min seed {r['crit1_min_seed']}) "
                  f"median_iters={r.get('median_iters')}", flush=True)
        # holds = every long length within 0.10 of the len-30 mean, every seed >= 0.65
        base = next((r for r in sb["by_length"] if r["len"] == 30), None)
        base_c1 = base["crit1_mean"] if base else None
        longrows = [r for r in sb["by_length"] if r["len"] >= 90 and r["crit1_mean"] is not None]
        holds = bool(base_c1 is not None and longrows and all(r["crit1_min_seed"] >= 0.65 and
                     r["crit1_mean"] >= base_c1 - 0.10 for r in longrows))
        pl = sb["crit1_vs_budget"]
        plateaued = bool(len(pl) >= 2 and pl[-1]["crit1"] is not None and pl[-2]["crit1"] is not None
                         and abs(pl[-1]["crit1"] - pl[-2]["crit1"]) <= 0.05)
        result["stage_B"]["len30_baseline"] = base_c1
        result["stage_B"]["holds_baseline_to_long"] = holds
        result["stage_B"]["crit1_plateaued"] = plateaued
        print(f"[B] len30 baseline={base_c1} holds={holds} plateaued={plateaued} ({time.time()-t0:.0f}s)", flush=True)

    A_ok = result.get("stage_A", {}).get("median_far_frac_of_R_at_cap")
    result["derisk_summary"] = {
        "stage_A_field_reaches_far": (A_ok is not None and A_ok >= 0.5) if "stage_A" in result else None,
        "stage_A_any_still_rising": result.get("stage_A", {}).get("any_still_rising_at_cap"),
        "stage_B_holds_baseline_to_long": result.get("stage_B", {}).get("holds_baseline_to_long"),
        "stage_B_plateaued": result.get("stage_B", {}).get("crit1_plateaued")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=2)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
