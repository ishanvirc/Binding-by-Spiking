# floor of the LIF unit under the three repairs (A1 beta=1, A2 lower vth, A3 higher y1 gain)
# and the B topology switches. forward only, transplant ckpts.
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
from typing import Dict, List, Optional, Tuple

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.rate_loop.loop_neuron import RateReLUNeuron, SpikingLoopConfig  # noqa: E402
from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain, agc_setpoint_from_fI  # noqa: E402
from mvbasnn.experiments.carrier_exchange import (  # noqa: E402
    build_transplant_net, measure_warm_currents, ELEM, HELDOUT_SEED_BASE)
from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,  # noqa: E402
                                         argmax_to_geometry, make_accuracy_set)
from mvbasnn.rate_loop.model import rgb_to_input  # noqa: E402

OUT_DEFAULT = str(_HERE.parents[2] / "results" / "floor_and_repairs.json")


def floor_analytic(cfg: SpikingLoopConfig) -> float:
    # smallest constant current that fires within T_sub: vth (1-beta)/(1-beta^T); vth/T at beta=1, not 0 (A1)
    beta, vth, t = float(cfg.lif_tau_mem), float(cfg.lif_v_threshold), int(cfg.lif_n_steps)
    if beta >= 1.0:
        return vth / t
    return vth * (1.0 - beta) / (1.0 - beta ** t)


@torch.no_grad()
def floor_measured(cfg: SpikingLoopConfig, device: str = "cpu", iters: int = 60) -> float:
    # bisection on the real LIF forward, nan if it never fires
    neuron = LIFNeuronGain(cfg, current_gain=1.0).to(device)
    def fires(current: float) -> bool:
        pre = torch.full((1, 1, 1, 1), float(current), device=device)
        return float(neuron(pre).sum().item()) > 0.0
    lo, hi = 0.0, max(4.0 * float(cfg.lif_v_threshold), 1.0)
    if not fires(hi):
        return float("nan")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fires(mid):
            hi = mid
        else:
            lo = mid
    return hi


# cue block and the 1px ring outside it (the 3x3 lateral reach)
def block_slice(cell, elem: int) -> Tuple[slice, slice]:
    r, c = int(cell[0]), int(cell[1])
    return slice(elem * r, elem * r + elem), slice(elem * c, elem * c + elem)


def block_and_ring_masks(cell, hw: int, elem: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rs, cs = block_slice(cell, elem)
    block = torch.zeros(hw, hw, dtype=torch.bool)
    block[rs, cs] = True
    outer = torch.zeros(hw, hw, dtype=torch.bool)
    r0, r1 = max(rs.start - 1, 0), min(rs.stop + 1, hw)
    c0, c1 = max(cs.start - 1, 0), min(cs.stop + 1, hw)
    outer[r0:r1, c0:c1] = True
    return block, outer & ~block


@torch.no_grad()
def measure_arm(seed: int, n: int, device: str, label: str, *,
                cfg: SpikingLoopConfig, gain: float, rate_arm: bool = False,
                stateless_y1: bool = False, stateless_y2: bool = False, horiz_off: bool = False,
                sub_masks: Optional[List[torch.Tensor]] = None) -> Dict:
    # sub_masks: the control arm's below-floor mask per stimulus; control passes None and builds it
    net = build_transplant_net(seed, device)
    loop = net.sidecar
    loop.stateless_y1 = bool(stateless_y1)
    loop.stateless_y2 = bool(stateless_y2)
    loop.horiz_off = bool(horiz_off)

    neuron = RateReLUNeuron() if rate_arm else LIFNeuronGain(cfg, current_gain=float(gain))
    fl = 0.0 if rate_arm else floor_analytic(cfg)
    eff_gain = 1.0 if rate_arm else float(gain)

    pre_caps: List[torch.Tensor] = []
    out_caps: List[torch.Tensor] = []
    _orig = neuron.forward

    def _cap(pre):
        out = _orig(pre)
        pre_caps.append(pre.detach().reshape(pre.shape[-2], pre.shape[-1]).float().cpu())
        out_caps.append(out.detach().reshape(out.shape[-2], out.shape[-1]).float().cpu())
        return out
    neuron.forward = _cap
    loop.hidden1.neuron = neuron.to(device)

    hlat_caps: List[torch.Tensor] = []

    def _hhook(_mod, _inp, out):
        hlat_caps.append(out.detach().reshape(out.shape[-2], out.shape[-1]).float().cpu())
    handle = loop.hidden1.h.register_forward_hook(_hhook)

    built_masks: List[torch.Tensor] = []
    glob_hit = 0
    rest_hit = 0.0
    rest_strict = rest_tie = 0
    ep_t: List[float] = []
    ep_d: List[float] = []
    cue_active: List[int] = []
    ring_active: List[int] = []
    ring_hlat_abs: List[float] = []
    ring_hlat_zero: List[int] = []
    n_pre_pos: List[int] = []
    n_below: List[int] = []
    sub_fired: List[float] = []          # fraction of the control's sub-floor units now firing
    sub_n: List[int] = []

    stims, _ = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + seed)
    with active_render("oriented", ELEM):
        elem = active_elem_px()
        for idx, s in enumerate(stims):
            pre_caps.clear(); out_caps.clear(); hlat_caps.clear()
            q, _ = net(rgb_to_input(render(s)).to(device))
            gs = q.shape[-1]
            sel = argmax_to_geometry(int(q.reshape(-1).argmax().item()), gs, elem)
            tgt, dst, cue = tuple(s.target_end), tuple(s.distractor_end), tuple(s.cue)
            glob_hit += int(sel == tgt)

            bt, bd = _block_max(q, tgt, elem), _block_max(q, dst, elem)
            if bt > bd:
                rest_hit += 1.0; rest_strict += 1
            elif bt == bd:
                rest_hit += 0.5; rest_tie += 1

            if not pre_caps:
                continue
            pre = pre_caps[-1]  # last outer step, the one the readout sees
            y1 = out_caps[-1]
            hl = hlat_caps[-1] if hlat_caps else torch.zeros_like(y1)
            hw = y1.shape[-1]

            drive = eff_gain * torch.clamp(pre, min=0.0)
            pos = drive > 0
            below = pos & (drive < fl)  # fires iff gain*relu(pre) >= floor
            n_pre_pos.append(int(pos.sum().item()))
            n_below.append(int(below.sum().item()))
            if sub_masks is None:
                built_masks.append(below.clone())
                ref = below
            else:
                ref = sub_masks[idx] if idx < len(sub_masks) else below
            k = int(ref.sum().item())
            sub_n.append(k)
            sub_fired.append(float((y1[ref] > 0).float().mean().item()) if k else float("nan"))

            blk, ring = block_and_ring_masks(cue, hw, elem)
            cue_active.append(int((y1[blk] > 0).sum().item()))
            ring_active.append(int((y1[ring] > 0).sum().item()))
            ring_hlat_abs.append(float(hl[ring].abs().mean().item()))
            ring_hlat_zero.append(int((hl[ring] == 0).all().item()))

            ep_t.append(_cell_value(y1, tgt, elem))
            ep_d.append(_cell_value(y1, dst, elem))

    handle.remove()
    m = len(stims)

    def _mean(v):
        v = [x for x in v if x == x]
        return round(sum(v) / len(v), 6) if v else None

    out = {
        "arm": label, "seed": seed, "n": m,
        "cfg": {"beta": cfg.lif_tau_mem, "vth": cfg.lif_v_threshold, "t_sub": cfg.lif_n_steps,
                "reset": cfg.lif_reset, "gain": eff_gain, "rate_arm": bool(rate_arm)},
        "loop": {"stateless_y1": bool(stateless_y1), "stateless_y2": bool(stateless_y2),
                 "horiz_off": bool(horiz_off)},
        "floor": round(fl, 6),
        "global_argmax_acc": round(glob_hit / m, 4),
        "endpoint_restricted_acc": round(rest_hit / m, 4),
        "endpoint_restricted_strict_wins": rest_strict,
        "endpoint_restricted_ties": rest_tie,
        "sub_floor_units": {
            "n_pre_positive_mean": _mean(n_pre_pos),
            "n_below_own_floor_mean": _mean(n_below),
            "control_sub_floor_n_mean": _mean(sub_n),
            "frac_of_control_sub_floor_now_firing": _mean(sub_fired)},
        "cue_block": {"active_px_mean": _mean(cue_active), "block_px": elem * elem},
        "cue_ring": {"active_px_mean": _mean(ring_active),
                     "h_lat_abs_mean": _mean(ring_hlat_abs),
                     "frac_trials_h_lat_all_zero": _mean(ring_hlat_zero)},
        "y1_at_decision_cells": {
            "target_endpoint": {"mean": _mean(ep_t),
                                "frac_exactly_zero": round(sum(1 for v in ep_t if v == 0.0) / max(len(ep_t), 1), 4),
                                "max": round(max(ep_t), 6) if ep_t else None},
            "distractor_endpoint": {"mean": _mean(ep_d),
                                    "frac_exactly_zero": round(sum(1 for v in ep_d if v == 0.0) / max(len(ep_d), 1), 4),
                                    "max": round(max(ep_d), 6) if ep_d else None},
            "frac_trials_both_endpoints_zero": round(
                sum(1 for a, b in zip(ep_t, ep_d) if a == 0.0 and b == 0.0) / max(len(ep_t), 1), 4)},
    }
    if sub_masks is None:
        out["_built_masks"] = built_masks
    return out


def _block_max(q: torch.Tensor, cell, elem: int) -> float:
    rs, cs = block_slice(cell, elem)
    return float(q.reshape(q.shape[-2], q.shape[-1])[rs, cs].max().item())


def _cell_value(y: torch.Tensor, cell, elem: int) -> float:
    rs, cs = block_slice(cell, elem)
    return float(y[rs, cs].max().item())


def arm_table(cfg0: SpikingLoopConfig, gain0: float, vths: List[float],
              gains: List[float],
              topology_at_gain: Optional[List[float]] = None) -> List[Dict]:
    # gain stays at the control value everywhere except A3
    arms: List[Dict] = [
        dict(label="control_spk", cfg=cfg0, gain=gain0),
        dict(label="control_rate", cfg=cfg0, gain=gain0, rate_arm=True),
        dict(label="A1_beta1", cfg=dc.replace(cfg0, lif_tau_mem=1.0), gain=gain0),
    ]
    for v in vths:
        arms.append(dict(label="A2_vth_%g" % v, cfg=dc.replace(cfg0, lif_v_threshold=float(v)),
                         gain=gain0))
    for g in gains:
        arms.append(dict(label="A3_gain_%g" % g, cfg=cfg0, gain=float(g)))
    arms += [
        dict(label="B1_stateless_y1", cfg=cfg0, gain=gain0, stateless_y1=True),
        dict(label="B2_horiz_off", cfg=cfg0, gain=gain0, horiz_off=True),
        dict(label="B3_stateless_y2", cfg=cfg0, gain=gain0, stateless_y2=True),
    ]
    # positive control: a dead B flag looks like a null on the spiking unit (lateral term already 0
    # at the block edge), so the switches are crossed with the rate unit too
    for lbl, kw in (("stateless_y1", dict(stateless_y1=True)),
                    ("horiz_off", dict(horiz_off=True)),
                    ("stateless_y2", dict(stateless_y2=True))):
        arms.append(dict(label="PC_rate_%s" % lbl, cfg=cfg0, gain=gain0, rate_arm=True, **kw))
    # C arms, opt in: same switches on the spiking unit at a gain where the lateral term is live
    # (~1e-4 at the ring at control gain, so B1-B3 say little)
    for g in (topology_at_gain or []):
        for i, (lbl, kw) in enumerate((("stateless_y1", dict(stateless_y1=True)),
                                       ("horiz_off", dict(horiz_off=True)),
                                       ("stateless_y2", dict(stateless_y2=True))), start=1):
            arms.append(dict(label="C%d_gain%g_%s" % (i, float(g), lbl),
                             cfg=cfg0, gain=float(g), **kw))
    return arms


def _pool(rows: List[Dict]) -> Dict:
    # counts add, means are means of the per-seed means (equal n)
    n = sum(r["n"] for r in rows)
    def mean_of(path):
        vals = []
        for r in rows:
            v = r
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
                if v is None:
                    break
            if isinstance(v, (int, float)) and v == v:
                vals.append(float(v))
        return round(sum(vals) / len(vals), 6) if vals else None
    return {
        "n_total": n,
        "seeds": [r["seed"] for r in rows],
        "floor": rows[0]["floor"],
        "cfg": rows[0]["cfg"],
        "loop": rows[0]["loop"],
        "global_argmax_acc_per_seed": [r["global_argmax_acc"] for r in rows],
        "global_argmax_acc_mean": mean_of(["global_argmax_acc"]),
        "endpoint_restricted_acc_mean": mean_of(["endpoint_restricted_acc"]),
        "endpoint_restricted_ties_total": sum(r["endpoint_restricted_ties"] for r in rows),
        "endpoint_restricted_strict_wins_total": sum(r["endpoint_restricted_strict_wins"] for r in rows),
        "frac_of_control_sub_floor_now_firing": mean_of(["sub_floor_units", "frac_of_control_sub_floor_now_firing"]),
        "control_sub_floor_n_mean": mean_of(["sub_floor_units", "control_sub_floor_n_mean"]),
        "n_below_own_floor_mean": mean_of(["sub_floor_units", "n_below_own_floor_mean"]),
        "n_pre_positive_mean": mean_of(["sub_floor_units", "n_pre_positive_mean"]),
        "cue_block_active_px_mean": mean_of(["cue_block", "active_px_mean"]),
        "cue_ring_active_px_mean": mean_of(["cue_ring", "active_px_mean"]),
        "cue_ring_h_lat_abs_mean": mean_of(["cue_ring", "h_lat_abs_mean"]),
        "cue_ring_frac_trials_h_lat_all_zero": mean_of(["cue_ring", "frac_trials_h_lat_all_zero"]),
        "y1_target_endpoint_frac_exactly_zero": mean_of(["y1_at_decision_cells", "target_endpoint", "frac_exactly_zero"]),
        "y1_distractor_endpoint_frac_exactly_zero": mean_of(["y1_at_decision_cells", "distractor_endpoint", "frac_exactly_zero"]),
        "frac_trials_both_endpoints_zero": mean_of(["y1_at_decision_cells", "frac_trials_both_endpoints_zero"]),
    }


def run(seeds: List[int], n: int, device: str, out_json: str,
        vths: List[float], gains: List[float], only: Optional[List[str]],
        topology_at_gain: Optional[List[float]] = None) -> Dict:
    if device == "cuda" and not torch.cuda.is_available():
        print("no cuda, using cpu", flush=True)
        device = "cpu"
    cfg0 = SpikingLoopConfig()
    setpoint = agc_setpoint_from_fI(cfg0)
    tgt_I = float(setpoint["target_current"])

    fa, fm = floor_analytic(cfg0), floor_measured(cfg0, device)
    print("rheobase manipulation, device %s" % device, flush=True)
    print("  LIF: beta=%s vth=%s T_sub=%s reset=%s" % (cfg0.lif_tau_mem, cfg0.lif_v_threshold,
                                                       cfg0.lif_n_steps, cfg0.lif_reset), flush=True)
    print("  floor  analytic=%.6f  measured(bisection)=%.6f  |delta|=%.2e"
          % (fa, fm, abs(fa - fm)), flush=True)
    print("  f-I graded band %s -> target_current=%.4f" % (setpoint["graded_current_band"], tgt_I), flush=True)

    results = {"probe": "rheobase_manipulation",
               "device": device,
               "heldout_n_per_seed": n, "seeds": seeds,
               "heldout_seed_base": HELDOUT_SEED_BASE, "elem": ELEM,
               "floor_control": {"analytic": round(fa, 6), "measured_bisection": round(fm, 6),
                                 "abs_delta": round(abs(fa - fm), 9)},
               "target_current": round(tgt_I, 6),
               "per_seed": {}, "per_arm": {}}

    by_arm: Dict[str, List[Dict]] = {}
    for sd in seeds:
        warm = measure_warm_currents(sd, device)
        gain0 = float(tgt_I / warm["y1"]) if warm["y1"] > 0 else 1.0
        print("  seed %d: warm y1 median %.6f, control gain %.4f, pre must exceed %.4f"
              % (sd, warm["y1"], gain0, fa / gain0), flush=True)
        results["per_seed"].setdefault(str(sd), {})["warm_y1_median"] = round(warm["y1"], 6)
        results["per_seed"][str(sd)]["control_gain"] = round(gain0, 6)
        results["per_seed"][str(sd)]["pre_must_exceed"] = round(fa / gain0, 6)

        arms = arm_table(cfg0, gain0, vths, gains, topology_at_gain)
        if only:
            arms = [a for a in arms if a["label"] in only or a["label"] == "control_spk"]
        masks = None
        for spec in arms:
            spec = dict(spec)
            label = spec.pop("label")
            t0 = time.time()
            row = measure_arm(sd, n, device, label, sub_masks=masks, **spec)
            if label == "control_spk":
                masks = row.pop("_built_masks", None)
            row.pop("_built_masks", None)
            dt = time.time() - t0
            by_arm.setdefault(label, []).append(row)
            print("    %-18s acc=%.4f  ties=%-4d  sub-floor-firing=%s  cue=%s ring=%s  h_lat=%s  [%.1fs]"
                  % (label, row["global_argmax_acc"], row["endpoint_restricted_ties"],
                     row["sub_floor_units"]["frac_of_control_sub_floor_now_firing"],
                     row["cue_block"]["active_px_mean"], row["cue_ring"]["active_px_mean"],
                     row["cue_ring"]["h_lat_abs_mean"], dt), flush=True)

    results["per_arm"] = {k: _pool(v) for k, v in by_arm.items()}
    results["per_arm_rows"] = by_arm
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("\n  wrote %s" % out_json, flush=True)

    ctl = results["per_arm"].get("control_spk", {})
    print("\n  === pooled ===", flush=True)
    print("  %-18s %8s %8s %10s %8s %8s %10s" %
          ("arm", "acc", "ties", "subfire", "cue", "ring", "h_lat"), flush=True)
    for k, v in results["per_arm"].items():
        print("  %-18s %8s %8s %10s %8s %8s %10s" %
              (k, v["global_argmax_acc_mean"], v["endpoint_restricted_ties_total"],
               v["frac_of_control_sub_floor_now_firing"], v["cue_block_active_px_mean"],
               v["cue_ring_active_px_mean"], v["cue_ring_h_lat_abs_mean"]), flush=True)
    if ctl:
        print("\n  control_spk acc %s" % ctl["global_argmax_acc_mean"], flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--vths", default="0.30,0.248,0.24,0.20,0.15",
                    help="A2 sweep; 0.248 is what the floor algebra suggests, lands just above the drive")
    ap.add_argument("--gains", default="0.40,0.50,0.627,0.80,1.00", help="A3 sweep (absolute)")
    ap.add_argument("--only", default="", help="arm labels, comma separated; control_spk always runs")
    ap.add_argument("--topology-at-gain", default="",
                    help="absolute gains for the C arms (topology switches on the spiking unit), empty = off")
    ap.add_argument("--floor-only", action="store_true",
                    help="floor table only, no forward passes")
    a = ap.parse_args()

    if a.floor_only:
        cfg0 = SpikingLoopConfig()
        print("%-28s %12s %12s %12s" % ("cfg", "analytic", "measured", "|delta|"))
        rows = [("control", cfg0), ("A1 beta=1", dc.replace(cfg0, lif_tau_mem=1.0))]
        rows += [("A2 vth=%g" % v, dc.replace(cfg0, lif_v_threshold=float(v)))
                 for v in [float(x) for x in a.vths.split(",") if x]]
        for name, c in rows:
            fa, fm = floor_analytic(c), floor_measured(c, "cpu")
            print("%-28s %12.6f %12.6f %12.2e" % (name, fa, fm, abs(fa - fm)))
        return 0

    seeds = [int(x) for x in a.seeds.split(",") if x]
    vths = [float(x) for x in a.vths.split(",") if x]
    gains = [float(x) for x in a.gains.split(",") if x]
    only = [x for x in a.only.split(",") if x] or None
    topo = [float(x) for x in a.topology_at_gain.split(",") if x.strip()] or None
    # guard the tracked default --out; after --floor-only on purpose
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    run(seeds, a.n, a.device, a.out, vths, gains, only, topo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
