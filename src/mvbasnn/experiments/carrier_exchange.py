# -*- coding: utf-8 -*-
"""carrier exchange: one pyramidal population swapped for a LIF at the seam, transplant ckpts, forward only.
the LIF has no params so the state_dict loads unchanged; its gain comes from the loop's own warm currents."""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import argparse
import dataclasses as dc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.rate_loop.model import rgb_to_input
from mvbasnn.rate_loop.loop_neuron import RateReLUNeuron, SpikingLoopConfig
from mvbasnn.spiking_port.front_end_training import build_2b_net, _noloop_ablation_acc
from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain, agc_setpoint_from_fI
from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,
                                         argmax_to_geometry, make_accuracy_set,
                                         make_curve_stimulus)
from mvbasnn.metrics.accuracy import curve_tracing_accuracy
from mvbasnn.common.seeding import make_rng
from mvbasnn.common.config import DEFAULT

# transplant held-out protocol
GAMMA2, HIDDEN, NBLOCKS, ELEM = 0.5, 64, 3, 5
HELDOUT_N = 200
HELDOUT_SEED_BASE = 4242
CKPT_DIR = _HERE.parents[2] / "results"
FF_PATH = _HERE.parents[2] / "results" / "checkpoints" / "scale_selection_group.pt"
STAGE1_PATH = CKPT_DIR / "checkpoints/loop_relearnn.pt"  # only builds the architecture, weights get overwritten

LAYER_ATTR = {"y0": "input_layer", "y1": "hidden1", "y2": "hidden2"}  # pyramidal-output seam per population


def _device(arg: str) -> str:
    if arg == "cuda" and not torch.cuda.is_available():
        print("no cuda, using cpu", flush=True)
        return "cpu"
    return arg


class _RecNeuron(RateReLUNeuron):
    # relu that also stores relu(pre), for the warm-current calibration
    def __init__(self, store: dict, name: str):
        super().__init__()
        self._store = store
        self._name = name

    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        self._store.setdefault(self._name, []).append(F.relu(pre).detach().reshape(-1).cpu())
        return F.relu(pre)


def build_transplant_net(seed: int, device: str):
    grid = DEFAULT.task.grid
    t_max = DEFAULT.task.oriented_settle_tmax
    net = build_2b_net(str(STAGE1_PATH), ff_path=str(FF_PATH), gamma2=GAMMA2, freeze_loop=True,
                       hidden=HIDDEN, n_blocks=NBLOCKS)
    net.sidecar.grid = grid * ELEM
    net.sidecar.t_max = t_max
    net.load_state_dict(torch.load(CKPT_DIR / f"checkpoints/front_end_seed{seed}.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def measure_warm_currents(seed: int, device: str, n: int = 12) -> Dict[str, float]:
    # median active relu(pre) per layer on the rate net; the LIF gain is set against it
    net = build_transplant_net(seed, device)
    store: dict = {}
    net.sidecar.input_layer.neuron = _RecNeuron(store, "y0")
    net.sidecar.hidden1.neuron = _RecNeuron(store, "y1")
    net.sidecar.hidden2.neuron = _RecNeuron(store, "y2")
    stims, _ = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + seed)
    with active_render("oriented", ELEM):
        for s in stims:
            net(rgb_to_input(render(s)).to(device))
    out = {}
    for k in ("y0", "y1", "y2"):
        cur = torch.cat(store[k]) if k in store else torch.zeros(1)
        pos = cur[cur > 0]
        out[k] = float(pos.median().item()) if pos.numel() > 0 else 0.0
    return out


@torch.no_grad()
def score_heldout(net, seed: int, n: int, device: str) -> Dict:
    stims, _ = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + seed)
    sel, tgt = [], []
    with active_render("oriented", ELEM):
        for s in stims:
            q, _ = net(rgb_to_input(render(s)).to(device))
            sel.append(argmax_to_geometry(int(q.reshape(-1).argmax().item()), q.shape[-1], active_elem_px()))
            tgt.append(tuple(s.target_end))
    acc, (lo, hi), nn = curve_tracing_accuracy(sel, tgt, return_ci=True)
    return {"path_accuracy": round(float(acc), 4), "wilson95": [round(float(lo), 4), round(float(hi), 4)], "n": int(nn)}


def run(layers: List[str], seeds: List[int], n: int, device: str, abl_n: int, abl_len: int,
        target_current: Optional[float], out_json: str) -> Dict:
    device = _device(device)
    grid = DEFAULT.task.grid

    # target current = center of the LIF's f-I graded band
    cfg = SpikingLoopConfig()  # beta=0.25, vth=0.5, T_sub=6, atan slope=1 (Hu 2021)
    setpoint = agc_setpoint_from_fI(cfg)
    tgt_I = float(target_current) if target_current is not None else float(setpoint["target_current"])
    print(f"carrier exchange, device {device}", flush=True)
    print(f"  LIF cfg: beta={cfg.lif_tau_mem} vth={cfg.lif_v_threshold} T_sub={cfg.lif_n_steps} "
          f"reset={cfg.lif_reset} surrogate={cfg.lif_surrogate}(slope {cfg.lif_surrogate_slope})", flush=True)
    print(f"  f-I graded band = {setpoint['graded_current_band']} -> target_current={tgt_I:.3f} "
          f"(maps to f-I rate {setpoint['maps_to_fI_rate']})", flush=True)
    print(f"  spiking {layers}  n={n} seeds={seeds}", flush=True)

    results = {"config": {"gamma2": GAMMA2, "hidden": HIDDEN, "n_blocks": NBLOCKS, "elem": ELEM,
                          "compute_grid": grid * ELEM, "t_max": DEFAULT.task.oriented_settle_tmax,
                          "heldout_n": n, "heldout_seed_base": HELDOUT_SEED_BASE, "target_current": tgt_I,
                          "lif": {"beta": cfg.lif_tau_mem, "vth": cfg.lif_v_threshold, "t_sub": cfg.lif_n_steps,
                                  "reset": cfg.lif_reset, "surrogate": cfg.lif_surrogate,
                                  "surrogate_slope": cfg.lif_surrogate_slope},
                          "f_I_graded_band": setpoint["graded_current_band"],
                          "ablation": {"n": abl_n, "length": abl_len, "loop_off": "t_max=1,min_iters=1"}},
               "per_seed": {}}

    # rate baseline + its loop-off ablation
    rate_full, rate_abl, warm = [], [], {}
    for sd in seeds:
        warm[sd] = measure_warm_currents(sd, device)
        net = build_transplant_net(sd, device)
        full = score_heldout(net, sd, n, device)
        abl = float(_noloop_ablation_acc(net, grid, abl_n, abl_len, device, ELEM))
        rate_full.append(full["path_accuracy"]); rate_abl.append(abl)
        results["per_seed"].setdefault(sd, {})["rate"] = {
            "full": full, "loop_off_ablation": round(abl, 4),
            "warm_active_current_median": {k: round(v, 4) for k, v in warm[sd].items()}}
        print(f"rate s{sd} full={full['path_accuracy']:.4f} loop_off={abl:.4f} "
              f"warm y0/y1/y2 {warm[sd]['y0']:.3f}/{warm[sd]['y1']:.3f}/{warm[sd]['y2']:.3f}", flush=True)

    # spike arms, one population each
    for layer in layers:
        attr = LAYER_ATTR[layer]
        sp_full, sp_abl, gains = [], [], []
        for sd in seeds:
            gain = tgt_I / warm[sd][layer] if warm[sd][layer] > 1e-9 else 1.0
            gains.append(gain)
            net = build_transplant_net(sd, device)
            setattr(getattr(net.sidecar, attr), "neuron", LIFNeuronGain(cfg, current_gain=float(gain)).to(device))
            full = score_heldout(net, sd, n, device)
            abl = float(_noloop_ablation_acc(net, grid, abl_n, abl_len, device, ELEM))
            sp_full.append(full["path_accuracy"]); sp_abl.append(abl)
            results["per_seed"].setdefault(sd, {}).setdefault("spike", {})[layer] = {
                "full": full, "loop_off_ablation": round(abl, 4), "current_gain": round(float(gain), 4)}
            print(f"spike {layer} s{sd} gain={gain:.3f} full={full['path_accuracy']:.4f} "
                  f"loop_off={abl:.4f}", flush=True)
        results[f"spike_{layer}_summary"] = {
            "population": layer, "layer_attr": attr,
            "full_accs": sp_full, "full_mean": round(float(np.mean(sp_full)), 4),
            "full_min": round(float(np.min(sp_full)), 4),
            "ablation_accs": [round(a, 4) for a in sp_abl], "ablation_mean": round(float(np.mean(sp_abl)), 4),
            "ablation_max": round(float(np.max(sp_abl)), 4),
            "current_gain_mean": round(float(np.mean(gains)), 4)}

    results["rate_summary"] = {
        "full_accs": rate_full, "full_mean": round(float(np.mean(rate_full)), 4),
        "full_min": round(float(np.min(rate_full)), 4),
        "ablation_accs": [round(a, 4) for a in rate_abl], "ablation_mean": round(float(np.mean(rate_abl)), 4),
        "ablation_max": round(float(np.max(rate_abl)), 4)}

    # pass/fail
    rate_mean = results["rate_summary"]["full_mean"]
    verdicts = {}
    for layer in layers:
        s = results[f"spike_{layer}_summary"]
        preserved = bool(s["full_min"] >= 0.85 and s["full_mean"] >= rate_mean - 0.05)
        abl_chance = bool(s["ablation_max"] < 0.65)  # loop-off near chance (2AFC 0.5, bar 0.65)
        verdicts[layer] = {"floor_preserved": preserved, "ablation_to_chance": abl_chance,
                           "parity": "PASS" if (preserved and abl_chance) else "FAIL",
                           "full_mean": s["full_mean"], "full_min": s["full_min"],
                           "ablation_mean": s["ablation_mean"], "rate_full_mean": rate_mean}
    results["verdict"] = verdicts

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_json, "w"), indent=2)
    print("\nverdict", flush=True)
    print(f"  rate: full_mean={rate_mean:.4f} (min {results['rate_summary']['full_min']:.4f}) "
          f"loop_off_mean={results['rate_summary']['ablation_mean']:.4f}", flush=True)
    for layer, v in verdicts.items():
        print(f"  spike {layer}: full_mean={v['full_mean']:.4f} (min {v['full_min']:.4f}) "
              f"abl_mean={v['ablation_mean']:.4f} | preserved={v['floor_preserved']} "
              f"abl_chance={v['ablation_to_chance']} -> {v['parity']}", flush=True)
    print(f"wrote {out_json}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="y1", help="populations to spike, comma separated (y0,y1,y2)")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=HELDOUT_N)
    ap.add_argument("--abl_n", type=int, default=200)
    ap.add_argument("--abl_len", type=int, default=7)
    ap.add_argument("--target_current", type=float, default=None, help="LIF gain set-point, default is the f-I band center")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(CKPT_DIR / "carrier_exchange_verdict.json"))
    a = ap.parse_args()
    # guard the tracked default --out; find src/ for the import
    import os as _os, sys as _sys
    _gp = _os.path.dirname(_os.path.abspath(__file__))
    while _gp != _os.path.dirname(_gp) and not _os.path.isdir(_os.path.join(_gp, "mvbasnn")):
        _gp = _os.path.dirname(_gp)
    if _gp not in _sys.path:
        _sys.path.insert(0, _gp)
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    layers = [x.strip() for x in a.layers.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip() != ""]
    run(layers, seeds, a.n, a.device, a.abl_n, a.abl_len, a.target_current, a.out)
