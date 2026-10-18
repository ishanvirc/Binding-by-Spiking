# -*- coding: utf-8 -*-
# drive at the frontier units per outer step, at the plane's points. reruns the plane's forward pass
# with hooks on hidden1; per-seed strict wins / ties must match the plane (exit 3 if not)
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import time
import argparse
import dataclasses as dc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig  # noqa: E402
from mvbasnn.rate_loop.model import rgb_to_input  # noqa: E402
from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain  # noqa: E402
from mvbasnn.experiments.carrier_exchange import (  # noqa: E402
    build_transplant_net, ELEM, HELDOUT_SEED_BASE)
from mvbasnn.experiments.floor_and_repairs import (  # noqa: E402
    floor_analytic, block_and_ring_masks, block_slice, _block_max)
from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,  # noqa: E402
                                         argmax_to_geometry, make_accuracy_set)

OUT_DEFAULT = str(_HERE.parents[2] / "results" / "frontier_drive.json")
PLANE_DEFAULT = [str(_HERE.parents[2] / "results" / ("beta_r_plane_%s.json" % p)) for p in "ABC"]

# per beta row: highest fail, lowest pass
BRACKET_LABELS = [
    "A_beta0.05_r3.4", "B_beta0.05_r3.5",
    "A_beta0.1_r3.4", "B_beta0.1_r3.5",
    "A_beta0.15_r3.4", "B_beta0.15_r3.5",
    "B_beta0.2_r3.5", "B_beta0.2_r3.6",
    "B_beta0.25_r3.5", "B_beta0.25_r3.6",
    "B_beta0.35_r3.7", "A_beta0.35_r3.8",
    "B_beta0.5_r4.1", "A_beta0.5_r4.2",
    "A_beta0.75_r5", "B_beta0.75_r5.5",
    "B_beta1_r6.5", "B_beta1_r7",
]
# the indeterminate point and the calibration control
EXTRA_LABELS = ["B_beta0.75_r5.25", "C_gain0.306952"]
DEFAULT_LABELS = BRACKET_LABELS + EXTRA_LABELS

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
RATIO_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
FRAC_CAL_EDGES = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5)
FRAC_MED_EDGES = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0)
DRIVE_FIELDS = ("drive", "ratio_to_floor", "frac_of_cal_drive", "frac_of_step_median_active")
VON_NEUMANN = ((-1, 0), (1, 0), (0, -1), (0, 1))
WIN, TIE, LOSS = 2, 1, 0
OUTCOME_NAME = {WIN: "win", TIE: "tie", LOSS: "loss"}
REGION_OFF, REGION_DISTRACTOR, REGION_TARGET = 0, 1, 2
REGION_NAME = {REGION_TARGET: "target_path", REGION_DISTRACTOR: "distractor_path", REGION_OFF: "off_path"}
EXIT_REPRODUCTION_MISMATCH = 3


def load_plane_points(paths: List[str]) -> Dict[str, Dict]:
    # label -> point; a label in two plane files is an error
    pts: Dict[str, Dict] = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        for pt in doc["points"]:
            if pt["label"] in pts:
                raise SystemExit("label %s appears in %s and %s"
                                 % (pt["label"], pts[pt["label"]]["_source"], os.path.basename(p)))
            pt = dict(pt)
            pt["_source"] = os.path.basename(p)
            pts[pt["label"]] = pt
    return pts


def region_map(s, hw: int, elem: int) -> np.ndarray:
    # a block on both paths counts as target (written last). never enters the forward pass
    m = np.full((hw, hw), REGION_OFF, dtype=np.int8)
    for code, path in ((REGION_DISTRACTOR, s.distractor_path), (REGION_TARGET, s.target_path)):
        for cell in path:
            rs, cs = block_slice(cell, elem)
            m[rs, cs] = code
    return m


def _shift(x: torch.Tensor, dr: int, dc: int) -> torch.Tensor:
    # out[t, r, c] = x[t, r + dr, c + dc], zero off the map, no wrap
    _, h, w = x.shape
    out = torch.zeros_like(x)
    out[:, max(-dr, 0):h - max(dr, 0), max(-dc, 0):w - max(dc, 0)] = \
        x[:, max(dr, 0):h - max(-dr, 0), max(dc, 0):w - max(-dc, 0)]
    return out


@torch.no_grad()
def analyse_scene(P: torch.Tensor, Y: torch.Tensor, HL: torch.Tensor, ring: torch.Tensor, *,
                  gain: float, fl: float, i_cal: float, t_sub: int, w: torch.Tensor) -> Dict:
    # P, Y, HL: (T, H, W) pre, y1 and the lateral term, step-aligned
    T = P.shape[0]
    nan = float("nan")
    D = gain * F.relu(P)  # the expression LIFNeuronGain integrates
    active = Y > 0
    step_med = torch.nanmedian(torch.where(active, D, torch.full_like(D, nan)).reshape(T, -1),
                               dim=1).values  # (T,), NaN where nothing is active
    k = torch.round(Y * float(t_sub)).to(torch.int64)

    # F_new: lateral term positive for the first time. F_ring: cue ring with pre > 0
    pos_hl = HL > 0
    f_new = pos_hl & (torch.cumsum(pos_hl.to(torch.int32), dim=0) == 1)
    nz = (HL != 0).to(torch.int32)
    prior_nz = (torch.cumsum(nz, dim=0) - nz) > 0
    f_ring = ring.unsqueeze(0) & (P > 0)

    adv = torch.zeros_like(active)
    n_cand = torch.zeros(P.shape, dtype=torch.int32, device=P.device)
    hl_next_sum = torch.zeros_like(P)
    own_sum = torch.zeros_like(P)
    nh_max = torch.full_like(P, float("-inf"))
    if T > 1:
        silent = ~active[:-1]
        newly = silent & active[1:]
        zero = torch.zeros_like(P[:-1])
        ninf = torch.full_like(P[:-1], float("-inf"))
        for dr, dc in VON_NEUMANN:
            s_sil = _shift(silent, dr, dc)  # neighbour v = u + (dr, dc) silent at t
            adv[:-1] |= _shift(newly, dr, dc)
            n_cand[:-1] += s_sil.to(torch.int32)
            hl_next_sum[:-1] += torch.where(s_sil, _shift(HL[1:], dr, dc), zero)
            # u = v - (dr, dc), so u's term in h_{t+1}[v] is w[1-dr, 1-dc] * y1_t[u]
            own_sum[:-1] += torch.where(s_sil, w[1 - dr, 1 - dc] * Y[:-1], zero)
            nh_max[:-1] = torch.maximum(nh_max[:-1],
                                        torch.where(s_sil, _shift(D[1:], dr, dc) / fl, ninf))

    def gather(M: torch.Tensor) -> Dict[str, np.ndarray]:
        t, rr, cc = M.nonzero(as_tuple=True)
        d = D[M]
        nc = n_cand[M]
        has_next = t < (T - 1)
        ok_nb = has_next & (nc > 0)
        den = nc.clamp(min=1).to(d.dtype)
        cols = {
            "step": t.to(torch.int32),
            "row": rr.to(torch.int16),
            "col": cc.to(torch.int16),
            "drive": d,
            "ratio_to_floor": d / fl,
            "frac_of_cal_drive": d / i_cal,
            "frac_of_step_median_active": d / step_med[t],
            "k": k[M].to(torch.int16),
            "lateral_received": HL[M],
            "has_next": has_next,
            "advanced": adv[M] & has_next,
            "n_silent_neighbours": nc.to(torch.int8),
            "next_hop_lateral": torch.where(ok_nb, hl_next_sum[M] / den, torch.full_like(d, nan)),
            "own_share_to_next_hop": torch.where(ok_nb, own_sum[M] / den, torch.full_like(d, nan)),
            "next_hop_ratio_to_floor_max": torch.where(ok_nb, nh_max[M], torch.full_like(d, nan)),
        }
        return {kk: v.detach().cpu().numpy() for kk, v in cols.items()}

    any_new = f_new.reshape(T, -1).any(dim=1).nonzero(as_tuple=True)[0]
    stall = int(any_new[-1].item()) if any_new.numel() else None
    return {"F_ring": gather(f_ring), "F_new": gather(f_new), "stall_step": stall,
            "n_f_new_with_prior_nonzero_lateral": int((f_new & prior_nz).sum().item())}


@torch.no_grad()
def measure_arm_frontier(seed: int, n: int, device: str, *, cfg: SpikingLoopConfig, gain: float,
                         i_cal: float) -> Dict:
    # scored as measure_arm scores it, with every outer step's hidden1 maps kept
    net = build_transplant_net(seed, device)
    loop = net.sidecar
    loop.stateless_y1 = False
    loop.stateless_y2 = False
    loop.horiz_off = False
    neuron = LIFNeuronGain(cfg, current_gain=float(gain))
    loop.hidden1.neuron = neuron.to(device)
    fl = floor_analytic(cfg)
    t_sub = int(cfg.lif_n_steps)
    w4 = loop.hidden1.h.weight.detach()
    if tuple(w4.shape) != (1, 1, 3, 3):
        raise SystemExit("hidden1.h kernel shape %s, expected (1, 1, 3, 3)"
                         % (tuple(w4.shape),))
    w = w4[0, 0].float()

    pre_caps: List[torch.Tensor] = []
    out_caps: List[torch.Tensor] = []
    hl_caps: List[torch.Tensor] = []

    def _nhook(_mod, inp, out):
        p = inp[0]
        pre_caps.append(p.detach().reshape(p.shape[-2], p.shape[-1]).float().clone())
        out_caps.append(out.detach().reshape(out.shape[-2], out.shape[-1]).float().clone())

    def _hhook(_mod, _inp, out):
        hl_caps.append(out.detach().reshape(out.shape[-2], out.shape[-1]).float().clone())

    hn = neuron.register_forward_hook(_nhook)
    hh = loop.hidden1.h.register_forward_hook(_hhook)

    cols: Dict[str, List[Dict[str, np.ndarray]]] = {"F_ring": [], "F_new": []}
    trials: List[Dict] = []
    glob_hit = 0
    rest_hit = 0.0
    strict = ties = 0
    n_pre_pos: List[int] = []
    cue_active: List[int] = []
    ring_active: List[int] = []
    ring_hlat_abs: List[float] = []
    ring_hlat_zero: List[int] = []
    no_capture = misaligned = with_new = prior_nz = 0

    stims, _ = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + seed)
    try:
        with active_render("oriented", ELEM):
            elem = active_elem_px()
            for idx, s in enumerate(stims):
                pre_caps.clear(); out_caps.clear(); hl_caps.clear()
                q, _ = net(rgb_to_input(render(s)).to(device))
                gs = q.shape[-1]
                sel = argmax_to_geometry(int(q.reshape(-1).argmax().item()), gs, elem)
                tgt, dst, cue = tuple(s.target_end), tuple(s.distractor_end), tuple(s.cue)
                glob_hit += int(sel == tgt)
                bt, bd = _block_max(q, tgt, elem), _block_max(q, dst, elem)
                if bt > bd:
                    rest_hit += 1.0; strict += 1; outcome = WIN
                elif bt == bd:
                    rest_hit += 0.5; ties += 1; outcome = TIE
                else:
                    outcome = LOSS

                if not pre_caps:
                    no_capture += 1
                    continue
                # last-step fields, measure_arm's own expressions on host copies
                pre_l = pre_caps[-1].cpu()
                y1_l = out_caps[-1].cpu()
                hl_l = hl_caps[-1].cpu() if hl_caps else torch.zeros_like(y1_l)
                hw = y1_l.shape[-1]
                drive_l = float(gain) * torch.clamp(pre_l, min=0.0)
                n_pre_pos.append(int((drive_l > 0).sum().item()))
                blk, ring = block_and_ring_masks(cue, hw, elem)
                cue_active.append(int((y1_l[blk] > 0).sum().item()))
                ring_active.append(int((y1_l[ring] > 0).sum().item()))
                ring_hlat_abs.append(float(hl_l[ring].abs().mean().item()))
                ring_hlat_zero.append(int((hl_l[ring] == 0).all().item()))

                n_steps = len(pre_caps)
                rec = {"seed": seed, "index": idx, "outcome": OUTCOME_NAME[outcome],
                       "n_steps": n_steps, "stall_step": None, "n_f_new_total": None,
                       "n_f_new_at_stall": None, "n_f_ring_at_stall": None}
                if not (len(pre_caps) == len(out_caps) == len(hl_caps)):
                    misaligned += 1
                    rec["misaligned"] = True
                    trials.append(rec)
                    continue
                P = torch.stack(pre_caps)
                Y = torch.stack(out_caps)
                HL = torch.stack(hl_caps)
                pre_caps.clear(); out_caps.clear(); hl_caps.clear()
                a = analyse_scene(P, Y, HL, ring.to(P.device), gain=float(gain), fl=fl,
                                  i_cal=float(i_cal), t_sub=t_sub, w=w.to(P.device))
                del P, Y, HL
                stall = a["stall_step"]
                prior_nz += a["n_f_new_with_prior_nonzero_lateral"]
                if stall is not None:
                    with_new += 1
                reg = region_map(s, hw, elem)
                for key in ("F_ring", "F_new"):
                    c = a[key]
                    c["region"] = reg[c["row"].astype(np.int64), c["col"].astype(np.int64)]
                tp_steps = a["F_new"]["step"][a["F_new"]["region"] == REGION_TARGET]
                stall_tp = int(tp_steps.max()) if tp_steps.size else None
                for key in ("F_ring", "F_new"):
                    c = a[key]
                    m = c["step"].shape[0]
                    c["seed"] = np.full(m, seed, dtype=np.int32)
                    c["outcome"] = np.full(m, outcome, dtype=np.int8)
                    c["at_stall"] = (c["step"] == stall) if stall is not None else np.zeros(m, bool)
                    c["at_stall_target_path"] = ((c["step"] == stall_tp) if stall_tp is not None
                                                 else np.zeros(m, bool))
                    c["trial"] = np.full(m, idx, dtype=np.int32)
                    cols[key].append(c)
                fn = a["F_new"]
                st = fn["at_stall"]
                rec.update({
                    "stall_step": stall,
                    "stall_step_target_path": stall_tp,
                    "n_f_new_total": int(fn["step"].shape[0]),
                    "n_f_new_at_stall": int(st.sum()),
                    "n_f_new_at_stall_by_region": {REGION_NAME[r]: int((st & (fn["region"] == r)).sum())
                                                   for r in (REGION_TARGET, REGION_DISTRACTOR, REGION_OFF)},
                    "n_f_ring_at_stall": int(a["F_ring"]["at_stall"].sum()),
                    "f_new_stall_k_hist": [int(v) for v in np.bincount(fn["k"][st].astype(np.int64),
                                                                        minlength=t_sub + 1)[:t_sub + 1]],
                    "f_new_stall_frac_of_cal_drive_median": _med(fn["frac_of_cal_drive"][st]),
                    "f_new_stall_ratio_to_floor_median": _med(fn["ratio_to_floor"][st]),
                    "f_new_stall_advanced_rate": _rate(fn["advanced"][st & fn["has_next"]]),
                })
                trials.append(rec)
    finally:
        hn.remove()
        hh.remove()

    m = len(stims)

    def _mean(v):
        v = [x for x in v if x == x]
        return round(sum(v) / len(v), 6) if v else None

    row = {
        "seed": seed, "n": m,
        "strict_wins": strict, "ties": ties,
        "global_argmax_acc": round(glob_hit / m, 4),
        "endpoint_restricted_acc": round(rest_hit / m, 4),
        "n_pre_positive_mean": _mean(n_pre_pos),
        "cue_block_active_px_mean": _mean(cue_active),
        "cue_ring_active_px_mean": _mean(ring_active),
        "cue_ring_h_lat_abs_mean": _mean(ring_hlat_abs),
        "cue_ring_frac_trials_h_lat_all_zero": _mean(ring_hlat_zero),
        "n_trials_no_capture": no_capture,
        "n_trials_misaligned": misaligned,
        "n_trials_with_f_new": with_new,
        "n_f_new_with_prior_nonzero_lateral": prior_nz,
        "lateral_kernel": [[float(x) for x in r] for r in w.cpu().tolist()],
        "floor": fl,
    }
    return {"row": row, "cols": cols, "trials": trials}


# pooling
def _med(x: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _rate(b: np.ndarray) -> Optional[float]:
    b = np.asarray(b)
    return float(b.mean()) if b.size else None


def _quantiles(x: np.ndarray) -> Optional[Dict[str, float]]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return None
    return {("q%02d" % int(round(100 * q))): float(v) for q, v in zip(QUANTILES, np.quantile(x, QUANTILES))}


def _hist(x: np.ndarray, edges) -> Dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    e = np.asarray(edges, dtype=np.float64)
    idx = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 1)
    return {"edges": [float(v) for v in e],
            "counts": [int(v) for v in np.bincount(idx, minlength=len(e))[:len(e)]]}


def _concat(chunks: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not chunks:
        return {}
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def summarise(u: Dict[str, np.ndarray], sel: np.ndarray, t_sub: int) -> Dict:
    n = int(sel.sum()) if u else 0
    out: Dict = {"n_units": n}
    if n == 0:
        out["n_trials"] = 0
        return out
    g = {k: v[sel] for k, v in u.items()}
    d = g["drive"]
    pos = d > 0
    out["n_trials"] = int(np.unique(np.stack([g["seed"], g["trial"]], axis=1), axis=0).shape[0])
    out["frac_zero_drive"] = float((~pos).mean())
    out["frac_below_floor"] = float((g["ratio_to_floor"] < 1.0).mean())
    out["quantiles"] = {f: _quantiles(g[f]) for f in DRIVE_FIELDS}
    out["quantiles_positive_drive"] = {f: _quantiles(g[f][pos]) for f in DRIVE_FIELDS}
    out["n_nan_frac_of_step_median_active"] = int((~np.isfinite(g["frac_of_step_median_active"])).sum())
    out["hist_ratio_to_floor"] = _hist(g["ratio_to_floor"], RATIO_EDGES)
    out["hist_frac_of_cal_drive"] = _hist(g["frac_of_cal_drive"], FRAC_CAL_EDGES)
    out["hist_frac_of_step_median_active"] = _hist(g["frac_of_step_median_active"], FRAC_MED_EDGES)
    kk = g["k"].astype(np.int64)
    kh = np.bincount(np.clip(kk, 0, t_sub), minlength=t_sub + 1)[:t_sub + 1]
    out["k_hist"] = [int(v) for v in kh]
    out["k_frac"] = [float(v) / n for v in kh]
    hn = g["has_next"].astype(bool)
    ad = g["advanced"].astype(bool)
    out["n_with_next"] = int(hn.sum())
    out["advanced_rate"] = _rate(ad[hn])
    fire = (kk >= 1) & hn
    out["n_fire_not_advanced"] = int((fire & ~ad).sum())
    out["frac_fire_not_advanced"] = (float((fire & ~ad).sum()) / int(fire.sum())) if fire.any() else None
    above = (g["ratio_to_floor"] > 1.0) & hn
    out["n_above_floor_not_advanced"] = int((above & ~ad).sum())
    out["frac_above_floor_not_advanced"] = ((float((above & ~ad).sum()) / int(above.sum()))
                                            if above.any() else None)
    by_k = {}
    for kv in range(t_sub + 1):
        mk = kk == kv
        if not mk.any():
            by_k[str(kv)] = {"n": 0}
            continue
        mkn = mk & hn
        by_k[str(kv)] = {
            "n": int(mk.sum()), "n_with_next": int(mkn.sum()),
            "n_not_advanced": int((mkn & ~ad).sum()),
            "advanced_rate": _rate(ad[mkn]),
            "frac_of_cal_drive_median": _med(g["frac_of_cal_drive"][mk]),
            "ratio_to_floor_median": _med(g["ratio_to_floor"][mk]),
            "next_hop_lateral_median": _med(g["next_hop_lateral"][mkn]),
            "own_share_to_next_hop_median": _med(g["own_share_to_next_hop"][mkn]),
            "next_hop_ratio_to_floor_max_median": _med(g["next_hop_ratio_to_floor_max"][mkn]),
        }
    out["by_k"] = by_k
    return out


def step_profile(u: Dict[str, np.ndarray], n_steps: np.ndarray) -> List[Dict]:
    if not u or not u["step"].size:
        return []
    order = np.argsort(u["step"], kind="stable")
    steps = u["step"][order]
    cuts = np.flatnonzero(np.diff(steps)) + 1
    rows = []
    for grp in np.split(order, cuts):
        t = int(u["step"][grp[0]])
        hn = u["has_next"][grp].astype(bool)
        rows.append({
            "t": t,
            "n_trials_running": int((n_steps > t).sum()),
            "n_units": int(grp.size),
            "ratio_to_floor_median": _med(u["ratio_to_floor"][grp]),
            "frac_of_cal_drive_median": _med(u["frac_of_cal_drive"][grp]),
            "frac_k_ge_2": float((u["k"][grp] >= 2).mean()),
            "advanced_rate": _rate(u["advanced"][grp][hn]),
        })
    return rows


def _q_list(v: List[float]) -> Optional[Dict[str, float]]:
    return _quantiles(np.asarray([x for x in v if x is not None], dtype=np.float64))


def pool_arm(per_seed_out: List[Dict], t_sub: int, keep_trials: bool) -> Dict:
    trials = [r for o in per_seed_out for r in o["trials"]]
    n_steps = np.asarray([r["n_steps"] for r in trials], dtype=np.int64)
    out: Dict = {
        "n_trials": int(sum(o["row"]["n"] for o in per_seed_out)),
        "n_trials_with_f_new": int(sum(o["row"]["n_trials_with_f_new"] for o in per_seed_out)),
        "outer_steps_quantiles": _q_list([r["n_steps"] for r in trials]),
        "stall_step_quantiles": _q_list([r["stall_step"] for r in trials]),
        "stall_step_target_path_quantiles": _q_list([r.get("stall_step_target_path") for r in trials]),
        "n_trials_with_f_new_target_path": int(sum(1 for r in trials
                                                   if r.get("stall_step_target_path") is not None)),
        "frontier": {},
    }
    for key in ("F_ring", "F_new"):
        u = _concat([c for o in per_seed_out for c in o["cols"][key]])
        if not u:
            out["frontier"][key] = {"all_steps": {"n_units": 0, "n_trials": 0},
                                    "stall_step": {"n_units": 0, "n_trials": 0},
                                    "stall_step_by_outcome": {}, "all_steps_by_region": {},
                                    "stall_step_by_region": {},
                                    "target_path_stall_step": {"n_units": 0, "n_trials": 0},
                                    "by_step": []}
            continue
        allm = np.ones(u["step"].shape[0], dtype=bool)
        st = u["at_stall"].astype(bool)
        regions = (REGION_TARGET, REGION_DISTRACTOR, REGION_OFF)
        out["frontier"][key] = {
            "all_steps": summarise(u, allm, t_sub),
            "stall_step": summarise(u, st, t_sub),
            "stall_step_by_outcome": {OUTCOME_NAME[o]: summarise(u, st & (u["outcome"] == o), t_sub)
                                      for o in (WIN, TIE, LOSS)},
            "all_steps_by_region": {REGION_NAME[r]: summarise(u, u["region"] == r, t_sub) for r in regions},
            "stall_step_by_region": {REGION_NAME[r]: summarise(u, st & (u["region"] == r), t_sub)
                                     for r in regions},
            "target_path_stall_step": summarise(
                u, u["at_stall_target_path"].astype(bool) & (u["region"] == REGION_TARGET), t_sub),
            "by_step": step_profile(u, n_steps),
        }
    if keep_trials:
        out["per_trial"] = trials
    return out


INSTRUMENT_FIELDS = ("n_pre_positive_mean", "cue_block_active_px_mean", "cue_ring_active_px_mean",
                     "global_argmax_acc", "endpoint_restricted_acc")


def run_label(label: str, pt: Dict, seeds: List[int], n: int, device: str,
              keep_trials: bool) -> Dict:
    cfg = dc.replace(SpikingLoopConfig(), lif_tau_mem=float(pt["beta"]),
                     lif_v_threshold=float(pt["v_th"]))
    fl = floor_analytic(cfg)
    if abs(fl - float(pt["floor_analytic"])) > 1e-12:
        raise SystemExit("%s: floor %r differs from the plane's %r" % (label, fl, pt["floor_analytic"]))
    gain = float(pt["gain"])
    i_cal = float(pt["calibration_drive_at_this_gain"])
    t_sub = int(cfg.lif_n_steps)
    plane_by_seed = {int(r["seed"]): r for r in pt["per_seed"]}

    per_seed_out: List[Dict] = []
    per_seed: Dict[str, Dict] = {}
    repro_rows: List[Dict] = []
    stopped = False
    for sd in seeds:
        t0 = time.time()
        o = measure_arm_frontier(sd, n, device, cfg=cfg, gain=gain, i_cal=i_cal)
        dt = time.time() - t0
        row = o["row"]
        ref = plane_by_seed.get(sd)
        applicable = bool(ref is not None and int(ref["n"]) == int(row["n"]))
        rep = {"seed": sd, "applicable": applicable,
               "strict_wins": row["strict_wins"], "ties": row["ties"],
               "plane_strict_wins": ref["strict_wins"] if ref else None,
               "plane_ties": ref["ties"] if ref else None}
        if applicable:
            rep["match"] = bool(row["strict_wins"] == ref["strict_wins"] and row["ties"] == ref["ties"])
            rep["instrument"] = {f: {"this": row[f], "plane": ref.get(f), "equal": row[f] == ref.get(f)}
                                 for f in INSTRUMENT_FIELDS}
        else:
            rep["match"] = None
        repro_rows.append(rep)
        u_new = _concat(o["cols"]["F_new"])
        trial_steps = [r["n_steps"] for r in o["trials"]]
        per_seed[str(sd)] = dict(row, seconds=round(dt, 2),
                                 plane_seconds=(ref.get("seconds") if ref else None),
                                 outer_steps_quantiles=_q_list(trial_steps),
                                 stall_step_quantiles=_q_list([r["stall_step"] for r in o["trials"]]),
                                 f_new_stall_step=(summarise(u_new, u_new["at_stall"].astype(bool), t_sub)
                                                   if u_new else {"n_units": 0, "n_trials": 0}),
                                 reproduction=rep)
        per_seed_out.append(o)
        fs = per_seed[str(sd)]["f_new_stall_step"]
        print("  [%s seed %d] strict %d ties %d (plane %s / %s) %s | steps med %s | F_new@stall n=%d "
              "frac_cal med %s k_hist %s | %.1fs (plane %ss)"
              % (label, sd, row["strict_wins"], row["ties"], rep["plane_strict_wins"], rep["plane_ties"],
                 {True: "MATCH", False: "MISMATCH", None: "n/a"}[rep["match"]],
                 (per_seed[str(sd)]["outer_steps_quantiles"] or {}).get("q50"),
                 fs["n_units"], ((fs.get("quantiles") or {}).get("frac_of_cal_drive") or {}).get("q50"),
                 fs.get("k_hist"), dt, (ref or {}).get("seconds")), flush=True)
        if rep["match"] is False:
            stopped = True
            break

    applicable_all = all(r["applicable"] for r in repro_rows)
    out = {
        "point": {"label": label, "source": pt["_source"], "beta": float(pt["beta"]),
                  "v_th": float(pt["v_th"]), "gain": gain, "ratio_nominal": float(pt["ratio_nominal"]),
                  "plane_verdict": pt.get("verdict"),
                  "plane_strict_wins_total": pt.get("strict_wins_total"),
                  "plane_ties_total": pt.get("ties_total"),
                  "calibration_drive_at_this_gain": i_cal, "floor_analytic": fl, "t_sub": t_sub},
        "lateral_kernel_per_seed": {str(o["row"]["seed"]): o["row"]["lateral_kernel"] for o in per_seed_out},
        "per_seed": per_seed,
        "reproduction": {"applicable": applicable_all,
                         "pass": (all(r["match"] for r in repro_rows) and not stopped) if applicable_all else None,
                         "per_seed": repro_rows},
        "seconds_total": round(sum(v["seconds"] for v in per_seed.values()), 2),
        "plane_seconds_total": round(sum((v["plane_seconds"] or 0.0) for v in per_seed.values()), 2),
        "_stopped_at_mismatch": stopped,
    }
    out["seconds_over_plane"] = (round(out["seconds_total"] / out["plane_seconds_total"], 4)
                                 if out["plane_seconds_total"] else None)
    out.update(pool_arm(per_seed_out, t_sub, keep_trials))
    return out


def _write(path: str, doc: Dict) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, allow_nan=False, default=_json_default)
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    raise TypeError(type(x))


def _clean(x):
    # nan/inf -> null, strict json
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=",".join(DEFAULT_LABELS),
                    help="plane labels, comma separated")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plane", default=",".join(PLANE_DEFAULT),
                    help="plane json files, comma separated")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no_per_trial", action="store_true", help="omit the per-scene rows")
    a = ap.parse_args(argv)

    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    if os.path.exists(a.out):
        raise SystemExit("%s exists, not overwriting" % a.out)
    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")

    labels = [x for x in a.labels.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    plane_paths = [x for x in a.plane.split(",") if x]
    pts = load_plane_points(plane_paths)
    missing = [l for l in labels if l not in pts]
    if missing:
        raise SystemExit("labels not in the plane files: %s" % missing)

    t0 = time.time()
    doc = {
        "config": {"labels": labels, "seeds": seeds, "n": a.n, "device": device,
                   "heldout_seed_base": HELDOUT_SEED_BASE, "elem": ELEM,
                   "quantiles": list(QUANTILES), "ratio_edges": list(RATIO_EDGES),
                   "frac_cal_edges": list(FRAC_CAL_EDGES), "frac_med_edges": list(FRAC_MED_EDGES),
                   "plane_artifacts": [os.path.basename(p) for p in plane_paths],
                   "torch_version": torch.__version__},
        "arms": {},
        "complete": False,
    }
    mismatches: List[Dict] = []
    applicable = True
    for label in labels:
        pt = pts[label]
        print("=== %s (beta %s, V_th %s, gain %s, r %s, plane %s %s/%s) ==="
              % (label, pt["beta"], pt["v_th"], pt["gain"], pt["ratio_nominal"], pt.get("verdict"),
                 pt.get("strict_wins_total"), pt.get("ties_total")), flush=True)
        arm = run_label(label, pt, seeds, a.n, device, keep_trials=not a.no_per_trial)
        stopped = arm.pop("_stopped_at_mismatch")
        doc["arms"][label] = arm
        applicable = applicable and arm["reproduction"]["applicable"]
        mismatches += [dict(r, label=label) for r in arm["reproduction"]["per_seed"] if r["match"] is False]
        doc["reproduction_gate"] = {"applicable": applicable,
                                    "pass": (not mismatches) if applicable else None,
                                    "mismatches": mismatches}
        doc["elapsed_seconds"] = round(time.time() - t0, 1)
        _write(a.out, _clean(doc))
        if stopped:
            print("reproduction mismatch at %s, stopping; partial artifact %s" % (label, a.out), flush=True)
            return EXIT_REPRODUCTION_MISMATCH
    doc["complete"] = True
    doc["elapsed_seconds"] = round(time.time() - t0, 1)
    _write(a.out, _clean(doc))
    print("reproduction gate: %s" % ({True: "PASS", False: "FAIL", None: "not applicable"}
                                     [doc["reproduction_gate"]["pass"]]), flush=True)
    print("wrote %s (%.1fs)" % (a.out, doc["elapsed_seconds"]), flush=True)
    return 0 if doc["reproduction_gate"]["pass"] is not False else EXIT_REPRODUCTION_MISMATCH


if __name__ == "__main__":
    raise SystemExit(main())
