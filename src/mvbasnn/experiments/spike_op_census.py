# -*- coding: utf-8 -*-
# per-locus spike / sop counts, forward hooks only, same arms as carrier_exchange.py
# run spike_op_identity_check.py first
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import math
import statistics
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

import dataclasses as dc
from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig
from mvbasnn.spiking_port.spike_op_counter import SpikeOpProbe
from mvbasnn.experiments.spike_op_identity_check import build_smoke_net, smoke_stimulus

CKPT_DIR = _HERE.parents[2] / "results"
DEFAULT_OUT = CKPT_DIR / "spike_op_census.json"



def _head() -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=str(_HERE.parents[1]), capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except OSError:
        return None


@torch.no_grad()
def in_loop_locus_capture_control(tol: float = 1e-6) -> Dict:
    # lone in-loop lif over its graded band, counter rate vs module rate
    # 0/1 firing hides capture bugs, need one graded current
    from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain
    cfg = SpikingLoopConfig()
    rows = []
    for current in (0.2, 0.4, 0.55, 0.7, 0.9, 1.2):
        neuron = LIFNeuronGain(cfg, current_gain=1.0).eval()
        pre = torch.full((1, 4, 9, 9), float(current))
        with SpikeOpProbe(neuron, enabled=True) as p:
            rates = [neuron(pre) for _ in range(3)]
            rep = p.report()
        key = next(iter(rep["loci"])) if rep["loci"] else None
        if key is None:
            rows.append({"current": current, "available": False, "reason": "no locus"})
            continue
        d = rep["loci"][key]
        module_rate = float(torch.stack(rates).mean().item())
        counter_rate = d["rate_spikes_per_neuron_per_step"]
        rows.append({
            "current": float(current), "available": True, "locus": key,
            "spikes": d["spikes"], "n_neurons_per_sample": d["n_neurons_per_sample"],
            "t_per_event": d["t_per_event"], "events": d["events"],
            "divisor": d["divisor_neurons_x_T_x_batch_x_events"],
            "divisor_matches_shape_product": d["divisor_matches_shape_product"],
            "counter_rate": counter_rate,
            "module_returned_rate_mean": module_rate,
            "abs_difference": abs(float(counter_rate) - module_rate),
            "agrees_within_tol": bool(abs(float(counter_rate) - module_rate) <= tol),
            "observed_shapes": d["observed_shapes"],
        })
    graded = [r for r in rows if r.get("available") and 0.0 < float(r["counter_rate"]) < 1.0]
    ok = (all(r.get("agrees_within_tol") for r in rows if r.get("available"))
          and all(r.get("divisor_matches_shape_product") for r in rows if r.get("available"))
          and len(graded) > 0)
    return {"rows": rows, "n_graded_non_degenerate_currents": len(graded), "tol": float(tol),
            "verdict": "PASS" if ok else "FAIL"}


# smoke: shapes only, small synthetic input, no ckpt read
@torch.no_grad()
def run_smoke(arms: List[str], n: int, grid: int, seed: int) -> Dict:
    per_arm: Dict[str, Dict] = {}
    for arm in arms:
        net = build_smoke_net(seed=seed, spike_layer=(None if arm == "rate" else arm))
        # positive control, one pass: counter spikes/divisor at the readout lif == the substrate's firing_rate
        with SpikeOpProbe(net, enabled=True) as p1:
            _q, info = net(smoke_stimulus(seed=seed + 1000, grid=grid))
            xcheck = p1.readout_cross_check(info["substrate"])
        with SpikeOpProbe(net, enabled=True) as p:
            for i in range(n):
                net(smoke_stimulus(seed=seed + 1000 + i, grid=grid))
            rep = p.report()
        rep["readout_cross_check_single_pass"] = xcheck
        loop_loci = {k: v for k, v in rep["loci"].items() if k.endswith(".neuron")}
        rep["in_loop_lif_locus"] = {k: {"spikes": v["spikes"],
                                        "n_neurons_per_sample": v["n_neurons_per_sample"],
                                        "t_per_event": v["t_per_event"], "events": v["events"],
                                        "observed_shapes": v["observed_shapes"]}
                                    for k, v in loop_loci.items()}
        per_arm[arm] = rep

    # silent in-loop lif on fresh init is the init (inhibitory input layer), not the counter
    # empty exercised = train path untested
    exercised = sorted(a for a, r in per_arm.items()
                       if any(v["spikes"] > 0 for v in r["in_loop_lif_locus"].values()))
    silent = sorted(a for a, r in per_arm.items()
                    if r["in_loop_lif_locus"] and not any(v["spikes"] > 0
                                                          for v in r["in_loop_lif_locus"].values()))
    capture = in_loop_locus_capture_control()
    xall = all(r["readout_cross_check_single_pass"].get("agrees_within_tol") for r in per_arm.values())
    sub_nonzero = all(any(v["spikes"] > 0 for k, v in r["loci"].items() if not k.endswith(".neuron"))
                      for r in per_arm.values())
    disagree = sorted({k for r in per_arm.values()
                       for k in r["positive_controls"]["borderless_disagree"]})
    verdict = {
        "readout_cross_check_passes_on_every_arm": bool(xall),
        "substrate_loci_recorded_nonzero_spikes": bool(sub_nonzero),
        "in_loop_lif_spike_train_path_exercised_by_arms": exercised,
        "arms_whose_in_loop_lif_was_silent": silent,
        "borderless_sop_derivations_that_disagree": disagree,
        "in_loop_locus_capture_control": capture["verdict"],
        "in_loop_locus_capture_control_graded_currents": capture["n_graded_non_degenerate_currents"],
        "verdict": "PASS" if (xall and sub_nonzero and exercised and not disagree
                              and capture["verdict"] == "PASS") else "FAIL",
    }
    return {"arms": per_arm, "smoke_verdict": verdict,
            "in_loop_locus_capture_control": capture}


# base = unrepaired control. A3_literal: 0.80 at y1 only, A3_scaled: all control gains x one factor
A3_ABS_GAIN = 0.80

LENGTH_VALUES = [3, 5, 7, 10, 14, 18, 24, 30]  # one length per arm, past the 3..7 curriculum


# T_sub sweep: a shorter window raises the floor, I_min = V_th(1-beta)/(1-beta**T), 0.375092 at T=6
# up to 0.5 at T=1, gains recalibrated per arm
RATIO_TARGET = 4.343
TSUB_VALUES = [1, 2, 3, 4, 6, 8, 12]
# ratio controls at T_sub=1
TSUB1_RATIO_CONTROLS = [3.0, 3.5, 5.0, 6.0]


LENGTH_REPAIRS = ("A2", "A3", "T1")  # T1: one-step readout window, gains as in the T_sub sweep
MISLEAD_SCENE_SEED_BASE = 9000      # length_extrapolation's scene seed, 9000 + L
MISLEAD_MIN_SEP = 2  # and its inter-curve min separation


def _parse_repairs(spec: str) -> List[str]:
    reps = [x.strip() for x in str(spec).split(",") if x.strip()]
    if not reps or any(r not in LENGTH_REPAIRS for r in reps) or len(set(reps)) != len(reps):
        raise ValueError("length_repair must name each of %s at most once, got %r"
                         % (list(LENGTH_REPAIRS), spec))
    return reps


def _parse_length_cap(spec: Optional[str], repairs: List[str]) -> Optional[Dict[str, int]]:
    # None: no cap. 'K': every arm at K. 'rate=K,A2=K2,A3=K3': per arm, every arm the job runs named
    if spec is None:
        return None
    arms = ["rate"] + list(repairs)
    if "=" not in spec:
        caps = {k: int(spec) for k in arms}
    else:
        caps = {}
        for item in spec.split(","):
            key, val = item.split("=")
            caps[key.strip()] = int(val)
        missing = [k for k in arms if k not in caps]
        extra = [k for k in caps if k not in arms]
        if missing or extra:
            raise ValueError("length_cap must name exactly the arms %s (missing %s, extra %s)"
                             % (arms, missing, extra))
    if any(v < 1 for v in caps.values()):
        raise ValueError("length_cap values must be >= 1, got %r" % caps)
    return caps


def _scene_record(si: int, s, q, info, sel, elem: int, length: Optional[int]) -> Dict:
    # q at each endpoint = max over its elem x elem block
    from mvbasnn.spiking_port.length_extrapolation import _is_mislead, validate_pair
    cue, te, de = tuple(s.cue), tuple(s.target_end), tuple(s.distractor_end)
    qm = q.reshape(q.shape[-2], q.shape[-1])

    def _blk(cell):
        r, c = int(cell[0]), int(cell[1])
        return float(qm[elem * r:elem * r + elem, elem * c:elem * c + elem].max().item())
    bt, bd = _blk(te), _blk(de)
    return {"index": int(si), "cue": [int(cue[0]), int(cue[1])],
            "target_end": [int(te[0]), int(te[1])],
            "distractor_end": [int(de[0]), int(de[1])],
            "d_target": math.sqrt((te[0] - cue[0]) ** 2 + (te[1] - cue[1]) ** 2),
            "d_distractor": math.sqrt((de[0] - cue[0]) ** 2 + (de[1] - cue[1]) ** 2),
            "misleading": bool(_is_mislead(s)),
            "pair_valid": (None if length is None
                           else bool(validate_pair(s, int(length), int(s.grid), MISLEAD_MIN_SEP))),
            "selected": [int(sel[0]), int(sel[1])], "correct": bool(tuple(sel) == te),
            "iterations": int(info["steps"]), "converged": bool(info["converged"]),
            "q_target_block_max": bt, "q_distractor_block_max": bd,
            "strict_win": bool(bt > bd), "tie": bool(bt == bd)}


def _floor_for(cfg_like) -> float:
    # I_min = V_th (1-beta) / (1 - beta**T_sub); beta=1 -> V_th/T_sub
    beta = float(cfg_like.lif_tau_mem); vth = float(cfg_like.lif_v_threshold)
    T = int(cfg_like.lif_n_steps)
    if abs(beta - 1.0) < 1e-12:
        return vth / float(T)
    return vth * (1.0 - beta) / (1.0 - beta ** T)

ALL_LOCI_ARMS = [
    dict(label="base",          cfg_kw={}, gain_mode="control"),
    dict(label="A1_beta1",      cfg_kw=dict(lif_tau_mem=1.0), gain_mode="control"),
    dict(label="A2_vth_0.2",    cfg_kw=dict(lif_v_threshold=0.2), gain_mode="control"),
    dict(label="A3_literal",    cfg_kw={}, gain_mode="abs_at_y1"),
    dict(label="A3_scaled",     cfg_kw={}, gain_mode="scale_all"),
]


@torch.no_grad()
def run_real(layers: List[str], seeds: List[int], n: int, device: str,
             target_current: Optional[float], recovered_arms: bool = False,
             all_loci_arms: bool = False, abl_n: int = 200, abl_len: int = 7,
             tsub_sweep: bool = False, length_sweep: bool = False,
             settle_tmax: Optional[int] = None,
             lengths: Optional[List[int]] = None,
             length_repair: str = "A2",
             sweep_grid: Optional[int] = None, scenes: str = "heldout",
             length_cap: Optional[Dict[str, int]] = None,
             per_scene: bool = False) -> Dict:
    from mvbasnn.experiments.carrier_exchange import (build_transplant_net, measure_warm_currents,
                                                    LAYER_ATTR, HELDOUT_SEED_BASE, ELEM)
    from mvbasnn.spiking_port.front_end_training import _noloop_ablation_acc
    from mvbasnn.common.config import DEFAULT
    from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain, agc_setpoint_from_fI
    from mvbasnn.rate_loop.model import rgb_to_input
    from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,
                                             argmax_to_geometry, make_accuracy_set)
    from mvbasnn.metrics.accuracy import curve_tracing_accuracy

    cfg = SpikingLoopConfig()
    setpoint = agc_setpoint_from_fI(cfg)
    tgt_I = float(target_current) if target_current is not None else float(setpoint["target_current"])

    def _score_and_count(net, sd: int, length: Optional[int] = None,
                         given: Optional[Dict] = None, scene_grid: Optional[int] = None,
                         record_scenes: bool = False) -> Dict:
        # counts and accuracy off the same forwards
        # length None = curriculum 3..7
        if given is None:
            _lk = {} if length is None else dict(min_len=int(length), max_len=int(length))
            if scene_grid is not None:
                _lk["grid"] = int(scene_grid)
            stims, _nex = make_accuracy_set(n=n, two_tier_solvable=True,
                                            seed=HELDOUT_SEED_BASE + sd, **_lk)
        else:
            stims, _nex = given["stims"], None
        sel, tgt = [], []
        recs: List[Dict] = []
        xcheck = None
        with SpikeOpProbe(net, enabled=True) as p:
            with active_render("oriented", ELEM):
                for si, s in enumerate(stims):
                    q, info = net(rgb_to_input(render(s)).to(device))
                    if si == 0:      # single-pass check against the substrate's own readout
                        xcheck = p.readout_cross_check(info["substrate"])
                    sel.append(argmax_to_geometry(int(q.reshape(-1).argmax().item()),
                                                  q.shape[-1], active_elem_px()))
                    tgt.append(tuple(s.target_end))
                    if record_scenes:
                        recs.append(_scene_record(si, s, q, info, sel[-1], active_elem_px(), length))
            rep = p.report()
        rep["readout_cross_check_single_pass"] = xcheck
        acc, (lo, hi), nn_ = curve_tracing_accuracy(sel, tgt, return_ci=True)
        rep["path_accuracy"] = float(acc)
        rep["wilson95"] = [float(lo), float(hi)]
        rep["n_scored"] = int(nn_)
        rep["stimulus_length"] = None if length is None else int(length)
        rep["stimuli_excluded_by_solvability_filter"] = None if _nex is None else int(_nex)
        if given is not None:
            rep["scene_seed"] = int(given["seed"])
            rep["scene_generation_attempts"] = int(given["attempts"])
        if record_scenes:
            its = [r["iterations"] for r in recs]
            mis = [r for r in recs if r["misleading"]]
            rep["per_scene"] = recs
            rep["per_scene_summary"] = {
                "n": len(recs),
                "iterations_median": float(statistics.median(its)) if its else None,
                "iterations_max": max(its) if its else None,
                "n_not_converged": sum(1 for r in recs if not r["converged"]),
                "n_misleading": len(mis),
                "misleading_correct": sum(1 for r in mis if r["correct"]),
                "strict_wins": sum(1 for r in recs if r["strict_win"]),
                "ties": sum(1 for r in recs if r["tie"]),
                "compute_grid": int(net.sidecar.grid),
                "t_max": int(net.sidecar.t_max),
                "fixed_iters": (None if getattr(net.sidecar, "fixed_iters", None) is None
                                else int(net.sidecar.fixed_iters)),
            }
        return rep

    # as floor_and_repairs.arm_table, y1 only, control gain except A3
    recovered: List[Dict] = []
    if recovered_arms:
        recovered = [
            dict(label="A1_beta1",   cfg=dc.replace(cfg, lif_tau_mem=1.0),          gain=None),
            dict(label="A2_vth_0.2", cfg=dc.replace(cfg, lif_v_threshold=0.2),      gain=None),
            dict(label="A3_gain_0.8", cfg=cfg,                                      gain=0.8),
        ]

    # misleading scenes don't depend on the model seed (9000 + L): generated once per length,
    # shared across seeds and arms
    mislead_by_length: Dict[int, Dict] = {}
    per_seed: Dict[str, Dict] = {}
    for sd in seeds:
        warm = measure_warm_currents(sd, device)
        entry: Dict = {"warm_active_current_median": {k: float(v) for k, v in warm.items()},
                       "rate": _score_and_count(build_transplant_net(sd, device), sd),
                       "spike": {}}
        for layer in layers:
            gain = tgt_I / warm[layer] if warm[layer] > 1e-9 else 1.0
            net = build_transplant_net(sd, device)
            setattr(getattr(net.sidecar, LAYER_ATTR[layer]), "neuron",
                    LIFNeuronGain(cfg, current_gain=float(gain)).to(device))
            r = _score_and_count(net, sd)
            r["current_gain"] = float(gain)
            entry["spike"][layer] = r
        if recovered:
            ctrl_gain = tgt_I / warm["y1"] if warm["y1"] > 1e-9 else 1.0
            entry["recovered"] = {}
            for spec in recovered:
                g = ctrl_gain if spec["gain"] is None else float(spec["gain"])
                net = build_transplant_net(sd, device)
                setattr(getattr(net.sidecar, LAYER_ATTR["y1"]), "neuron",
                        LIFNeuronGain(spec["cfg"], current_gain=float(g)).to(device))
                r = _score_and_count(net, sd)
                r["current_gain"] = float(g)
                r["gain_is_control_value"] = bool(spec["gain"] is None)
                r["arm_cfg"] = {"beta": spec["cfg"].lif_tau_mem,
                                "vth": spec["cfg"].lif_v_threshold,
                                "t_sub": spec["cfg"].lif_n_steps}
                r["locus"] = "y1"
                entry["recovered"][spec["label"]] = r
        # all loci spiking
        if all_loci_arms:
            entry["all_loci"] = {}
            ctrl = {L: (tgt_I / warm[L] if warm[L] > 1e-9 else 1.0) for L in layers}
            for spec in ALL_LOCI_ARMS:
                acfg = dc.replace(cfg, **spec["cfg_kw"]) if spec["cfg_kw"] else cfg
                mode = spec["gain_mode"]
                if mode == "control":
                    gains = dict(ctrl)
                elif mode == "abs_at_y1":
                    gains = dict(ctrl); gains["y1"] = float(A3_ABS_GAIN)
                elif mode == "scale_all":
                    k = A3_ABS_GAIN / ctrl["y1"] if ctrl["y1"] > 1e-9 else 1.0
                    gains = {L: ctrl[L] * float(k) for L in layers}
                else:
                    raise ValueError("unknown gain_mode %r" % mode)
                net = build_transplant_net(sd, device)
                for layer in layers:
                    setattr(getattr(net.sidecar, LAYER_ATTR[layer]), "neuron",
                            LIFNeuronGain(acfg, current_gain=float(gains[layer])).to(device))
                r = _score_and_count(net, sd)
                # loop-off ablation, same net
                r["loop_off_ablation"] = float(_noloop_ablation_acc(
                    net, DEFAULT.task.grid, abl_n, abl_len, device, ELEM))
                # per-locus firing, 0 = silent, 1.0 = saturated. gains were calibrated on the all-rate
                # net and can go stale once upstream loci spike
                per_locus = {}
                for lname, ld in (r.get("loci") or {}).items():
                    if lname.startswith("sidecar.") and isinstance(ld, dict):
                        per_locus[lname] = ld.get("rate_spikes_per_neuron_per_step")
                r["sidecar_rate_per_locus"] = per_locus
                vals = [v for v in per_locus.values() if isinstance(v, (int, float))]
                r["all_loci_spiking"] = bool(len(vals) == len(layers) and all(0.0 < v < 1.0 for v in vals))
                r["silent_loci"] = [k for k, v in per_locus.items()
                                    if isinstance(v, (int, float)) and v <= 0.0]
                r["saturated_loci"] = [k for k, v in per_locus.items()
                                       if isinstance(v, (int, float)) and v >= 1.0]
                r["current_gain_per_locus"] = gains
                r["gain_mode"] = mode
                r["control_gain_per_locus"] = dict(ctrl)
                r["loci_live"] = list(layers)
                r["arm_cfg"] = {"beta": acfg.lif_tau_mem, "vth": acfg.lif_v_threshold,
                                "t_sub": acfg.lif_n_steps}
                entry["all_loci"][spec["label"]] = r
        # T_sub sweep, all loci spiking, drive/floor held, only the window moves
        # at T_sub=1 the loop convs see binary spikes, not rates
        if tsub_sweep:
            entry["tsub_sweep"] = {}
            specs = [dict(label="T%d" % T, t=T, ratio=RATIO_TARGET) for T in TSUB_VALUES]
            specs += [dict(label="T1_ratio_%s" % ("%g" % r).replace(".", "p"), t=1, ratio=r)
                      for r in TSUB1_RATIO_CONTROLS]
            for spec in specs:
                acfg = dc.replace(cfg, lif_n_steps=int(spec["t"]))
                fl = _floor_for(acfg)
                gains = {}
                net = build_transplant_net(sd, device)
                for layer in layers:
                    g = (float(spec["ratio"]) * fl / warm[layer]) if warm[layer] > 1e-9 else 1.0
                    setattr(getattr(net.sidecar, LAYER_ATTR[layer]), "neuron",
                            LIFNeuronGain(acfg, current_gain=float(g)).to(device))
                    gains[layer] = float(g)
                r = _score_and_count(net, sd)
                r["t_sub"] = int(spec["t"])
                r["ratio_target"] = float(spec["ratio"])
                r["floor"] = float(fl)
                r["current_gain_per_locus"] = gains
                r["drive_over_floor_per_locus"] = {L: gains[L] * warm[L] / fl for L in layers}
                syn = r.get("synapse_layers") or {}
                loop_layers = [k for k in syn if k.startswith("sidecar")]
                r["loop_layers_total"] = len(loop_layers)
                r["loop_layers_spike_driven"] = sorted(
                    k for k in loop_layers if syn[k].get("input_was_spikes"))
                # input_was_spikes is an identity test on the probe's (T, ...) tensor; at T_sub=1 the
                # values are binary but the tensor differs, so log the value test too
                r["loop_layers_binary_valued"] = sorted(
                    k for k in loop_layers if syn[k].get("input_nonbinary_elements") == 0)
                r["loop_layer_nonbinary_elements"] = {
                    k: syn[k].get("input_nonbinary_elements") for k in loop_layers}
                per_locus = {k: v.get("rate_spikes_per_neuron_per_step")
                             for k, v in (r.get("loci") or {}).items() if k.startswith("sidecar.")}
                r["sidecar_rate_per_locus"] = per_locus
                vals = [v for v in per_locus.values() if isinstance(v, (int, float))]
                r["all_loci_spiking"] = bool(len(vals) == len(layers) and all(0.0 < v < 1.0 for v in vals))
                entry["tsub_sweep"][spec["label"]] = r
        # rate arm at every length too
        if length_sweep:
            entry["length_sweep"] = {}
            # A3 here is the _scaled reading
            repair_specs = []
            for rp in _parse_repairs(length_repair):
                if rp == "A2":
                    acfg = dc.replace(cfg, lif_v_threshold=0.2)
                    gain_scale = 1.0
                elif rp == "T1":
                    acfg = dc.replace(cfg, lif_n_steps=1)
                    gain_scale = None            # gains from the T_sub sweep's rule below
                else:
                    acfg = cfg
                    ctrl_y1 = tgt_I / warm["y1"] if warm["y1"] > 1e-9 else 1.0
                    gain_scale = A3_ABS_GAIN / ctrl_y1 if ctrl_y1 > 1e-9 else 1.0
                repair_specs.append((rp, acfg, gain_scale))

            # grid, settle ceiling and fixed-iter cap go on both arms or neither
            def _sweep_budget(net_, arm: str) -> None:
                if sweep_grid is not None:
                    net_.sidecar.grid = int(sweep_grid) * ELEM
                    net_.sidecar.t_max = 4 * (int(sweep_grid) * ELEM - 1)
                if settle_tmax is not None:
                    net_.sidecar.t_max = int(settle_tmax)
                if length_cap is not None:
                    net_.sidecar.fixed_iters = int(length_cap[arm])

            for L in (lengths if lengths is not None else LENGTH_VALUES):
                given = None
                if scenes == "misleading":
                    if L not in mislead_by_length:
                        from mvbasnn.spiking_port.length_extrapolation import gen_mislead_pairs
                        _g = int(sweep_grid) if sweep_grid is not None else int(DEFAULT.task.grid)
                        pairs, att = gen_mislead_pairs(n, L, _g, seed=MISLEAD_SCENE_SEED_BASE + L,
                                                       min_sep=MISLEAD_MIN_SEP)
                        mislead_by_length[L] = {"stims": pairs, "attempts": att,
                                                "seed": MISLEAD_SCENE_SEED_BASE + L}
                    given = mislead_by_length[L]
                sk = dict(length=L, given=given, scene_grid=sweep_grid, record_scenes=per_scene)
                rnet = build_transplant_net(sd, device)
                _sweep_budget(rnet, "rate")
                rrec = _score_and_count(rnet, sd, **sk)
                cell = {"rate": rrec}
                for rp, acfg, gain_scale in repair_specs:
                    net = build_transplant_net(sd, device)
                    _sweep_budget(net, rp)
                    gains = {}
                    for layer in layers:
                        if gain_scale is None:   # T1: r = RATIO_TARGET at this arm's own floor
                            g = (RATIO_TARGET * _floor_for(acfg) / warm[layer]
                                 if warm[layer] > 1e-9 else 1.0)
                        else:
                            g = (tgt_I / warm[layer] if warm[layer] > 1e-9 else 1.0) * gain_scale
                        setattr(getattr(net.sidecar, LAYER_ATTR[layer]), "neuron",
                                LIFNeuronGain(acfg, current_gain=float(g)).to(device))
                        gains[layer] = float(g)
                    srec = _score_and_count(net, sd, **sk)
                    srec["current_gain_per_locus"] = gains
                    srec["repair"] = rp
                    srec["gain_scale_over_control"] = (float(gain_scale) if gain_scale is not None
                                                       else None)
                    srec["arm_cfg"] = {"beta": acfg.lif_tau_mem, "vth": acfg.lif_v_threshold,
                                       "t_sub": acfg.lif_n_steps}
                    per_locus = {k: v.get("rate_spikes_per_neuron_per_step")
                                 for k, v in (srec.get("loci") or {}).items()
                                 if k.startswith("sidecar.")}
                    srec["sidecar_rate_per_locus"] = per_locus
                    vals = [v for v in per_locus.values() if isinstance(v, (int, float))]
                    srec["all_loci_spiking"] = bool(len(vals) == len(layers)
                                                    and all(0.0 < v < 1.0 for v in vals))
                    cell["spiking_all_loci_%s" % rp] = srec
                entry["length_sweep"]["L%d" % L] = cell
        per_seed[str(sd)] = entry
        print("seed %d done: rate + %s%s" % (
            sd, layers, (" + recovered %s" % [s["label"] for s in recovered]) if recovered else ""),
            flush=True)
    return {"per_seed": per_seed,
            "calibration": {"target_current": tgt_I,
                            "f_I_graded_band": setpoint["graded_current_band"],
                            "lif": {"beta": cfg.lif_tau_mem, "vth": cfg.lif_v_threshold,
                                    "t_sub": cfg.lif_n_steps, "reset": cfg.lif_reset,
                                    "surrogate": cfg.lif_surrogate,
                                    "surrogate_slope": cfg.lif_surrogate_slope}}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="real", choices=["real", "smoke"])
    ap.add_argument("--layers", default="y0,y1,y2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target_current", type=float, default=None)
    ap.add_argument("--recovered", action="store_true",
                    help="also the y1 recovered arms: A1 beta=1, A2 vth=0.2, A3 gain=0.8")
    ap.add_argument("--abl_n", type=int, default=200, help="stimuli for the loop-off ablation, all-loci arms")
    ap.add_argument("--abl_len", type=int, default=7, help="curve length for that ablation")
    ap.add_argument("--settle_tmax", type=int, default=None,
                    help="loop settle ceiling (config oriented_settle_tmax, 240), both arms of the length sweep")
    ap.add_argument("--lengths", default=None, help="curve lengths for the sweep, comma separated")
    ap.add_argument("--length_sweep", action="store_true",
                    help="one curve length per arm, rate and spiking, past the curriculum ceiling")
    ap.add_argument("--length_repair", default="A2",
                    help="A2, A3 or T1, comma list ok")
    ap.add_argument("--grid", type=int, default=36,
                    help="length-sweep grid, net runs at grid*5, multiple of 6")
    ap.add_argument("--scenes", default="heldout", choices=["heldout", "misleading"],
                    help="heldout (4242+seed) or misleading (9000+L)")
    ap.add_argument("--length_cap", default=None,
                    help="fixed loop iterations for every arm of the length sweep, halt off; "
                         "'rate=K,A2=K2,A3=K3' sets one per arm")
    ap.add_argument("--per_scene", action="store_true", help="per-scene record on every length-sweep arm")
    ap.add_argument("--tsub_sweep", action="store_true",
                    help="sweep T_sub with the gain recalibrated per arm and locus to hold drive/floor, "
                         "plus ratio controls at T_sub 1")
    ap.add_argument("--all_loci", action="store_true", help="arms with every locus spiking on one net")
    ap.add_argument("--smoke_n", type=int, default=2)
    ap.add_argument("--smoke_grid", type=int, default=36)
    ap.add_argument("--seed", type=int, default=0, help="smoke build seed")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    import os as _os, sys as _sys
    _gp = _os.path.dirname(_os.path.abspath(__file__))
    while _gp != _os.path.dirname(_gp) and not _os.path.isdir(_os.path.join(_gp, "mvbasnn")):
        _gp = _os.path.dirname(_gp)
    if _gp not in _sys.path:
        _sys.path.insert(0, _gp)
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)

    from mvbasnn.common.config import DEFAULT as _DEF
    _proto_grid = int(_DEF.task.grid)
    try:
        repairs = _parse_repairs(a.length_repair)
        caps = _parse_length_cap(a.length_cap, repairs)
    except ValueError as e:
        ap.error(str(e))
    sweep_opts = (a.grid != _proto_grid or a.scenes != "heldout" or caps is not None
                  or a.per_scene)
    if sweep_opts and not a.length_sweep:
        ap.error("--grid, --scenes, --length_cap and --per_scene apply to --length_sweep only")
    if a.grid % 6 != 0:
        ap.error("--grid must be a multiple of 6, got %d" % a.grid)

    layers = [x.strip() for x in a.layers.split(",") if x.strip()]
    doc = {
        "mode": a.mode,
        "measured_at_head": _head(),
        "torch_version": torch.__version__,
        "device": a.device,
    }

    if a.mode == "smoke":
        doc["config"] = {"arms": ["rate"] + layers, "n_stimuli": a.smoke_n, "grid": a.smoke_grid,
                         "build_seed": a.seed, "checkpoints_read": False}
        doc.update(run_smoke(["rate"] + layers, a.smoke_n, a.smoke_grid, a.seed))
        print(json.dumps(doc["smoke_verdict"], indent=2), flush=True)
    else:
        seeds = [int(x) for x in a.seeds.split(",") if x.strip() != ""]
        doc["config"] = {"layers": layers, "seeds": seeds, "heldout_n": a.n,
                         "checkpoints_read": True, "recovered_arms": bool(a.recovered),
                         "all_loci_arms": bool(a.all_loci),
                         "tsub_sweep": bool(a.tsub_sweep),
                         "length_sweep": bool(a.length_sweep),
                         "settle_tmax_override": a.settle_tmax,
                         "lengths_override": a.lengths,
                         "length_repair": a.length_repair,
                         "default_protocol_length_span": [3, 7]}
        sweep_grid = a.grid if a.grid != _proto_grid else None
        if sweep_opts:
            ceiling = (a.settle_tmax if a.settle_tmax is not None
                       else (4 * (a.grid * 5 - 1) if sweep_grid is not None
                             else int(_DEF.task.oriented_settle_tmax)))
            doc["config"]["sweep_protocol"] = {
                "grid": a.grid, "compute_grid": a.grid * 5, "scenes": a.scenes,
                "settle_ceiling": (None if caps is not None else int(ceiling)),
                "length_cap": caps,
                "per_scene": bool(a.per_scene),
            }
        doc.update(run_real(layers, seeds, a.n, a.device, a.target_current, a.recovered,
                            a.all_loci, a.abl_n, a.abl_len, a.tsub_sweep, a.length_sweep,
                            a.settle_tmax,
                            [int(x) for x in a.lengths.split(",")] if a.lengths else None,
                            a.length_repair, sweep_grid, a.scenes, caps, a.per_scene))

    if a.mode == "real" or a.out != str(DEFAULT_OUT):
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(doc, open(a.out, "w"), indent=2)
        print("wrote %s" % a.out, flush=True)
    else:
        print("smoke: nothing written, pass --out to save", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
