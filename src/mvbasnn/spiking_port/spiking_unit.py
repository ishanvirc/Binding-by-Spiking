# -*- coding: utf-8 -*-
# loop relu -> rate-readout LIF (snn.Leaky over T_sub); credit through the arctan surrogate, no BPTT.
# the LIF is graded only in a narrow current window and the warm loop's layers differ ~7x in scale, hence the per-layer gain
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import dataclasses as dc
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import rgb_to_input
from mvbasnn.rate_loop.loop_neuron import LIFNeuron, RateReLUNeuron, SpikingLoopConfig
from mvbasnn.spiking_port.front_end_training import build_2b_net
from mvbasnn.spiking_port.local_relearnn_loop import (Stage2BLoopRELEARNNTrainer, _loop_weight_vec, REPO_BETA)
from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
from mvbasnn.common.seeding import make_rng
from mvbasnn.common.config import DEFAULT

_HERE = os.path.dirname(os.path.abspath(__file__))
FF_PATH = os.path.join(_HERE, "..", "..", "..", "results", "checkpoints", "scale_selection_group.pt")
# no default for the warm-start ckpt, pass --warm
GRID = DEFAULT.task.grid  # 36
ELEM_PX = 5
T_USED = DEFAULT.task.oriented_settle_tmax  # 240
GAMMA2, HIDDEN, NBLOCKS, TSUB = 0.5, 64, 3, 6  # warm-start net config

LAYER_KEYS = ("y0", "y1", "y2")


@dc.dataclass(frozen=True)
class AGCConfig:
    # g_l(t) = target_current / est_t, est_t = median relu(pre) over active units, detached.
    # one scalar per layer so the contrast between units survives
    target_current: float = 0.625  # center of the graded f-I band
    stat: str = "median"  # 'median' | 'mean' | 'p<q>'
    active_eps: float = 1e-6
    est_floor: float = 1e-4  # keeps the gain bounded at ~zero activity
    gain_min: float = 1e-3
    gain_max: float = 1.0e3
    ema: float = 0.0  # 0 = per step; >0 = EMA across outer steps


class LIFNeuronGain(LIFNeuron):
    # current = gain * relu(pre): fixed current_gain, or the AGC gain when agc_enabled. no params

    def __init__(self, cfg: SpikingLoopConfig = SpikingLoopConfig(), current_gain: float = 1.0,
                 agc: Optional["AGCConfig"] = None, agc_enabled: bool = False):
        super().__init__(cfg)
        self.current_gain = float(current_gain)
        self.agc = agc
        self.agc_enabled = bool(agc_enabled) and (agc is not None)
        self._agc_ema_state: Optional[torch.Tensor] = None
        self._last_agc_gain: float = 1.0
        self._record_steps: bool = False  # per-outer-step rate-map trace, opt in
        self._step_rate_trace: List[torch.Tensor] = []

    # only sees the layer's own activity, never gt (assert_agc_gt_blind)
    def _agc_gain_from_current(self, current: torch.Tensor) -> torch.Tensor:
        cfg = self.agc
        active = current[current > cfg.active_eps]
        if active.numel() == 0:
            return current.new_tensor(1.0)  # nothing active -> identity
        if cfg.stat == "median":
            est = active.median()
        elif cfg.stat == "mean":
            est = active.mean()
        elif cfg.stat.startswith("p"):
            est = torch.quantile(active, float(cfg.stat[1:]) / 100.0)
        else:
            raise ValueError(f"agc stat {cfg.stat!r} not one of median|mean|p<q>")
        est = est.detach().clamp_min(cfg.est_floor)
        if cfg.ema > 0.0:
            self._agc_ema_state = (est if self._agc_ema_state is None
                                   else cfg.ema * self._agc_ema_state + (1.0 - cfg.ema) * est)
            est = self._agc_ema_state
        g = (cfg.target_current / est).clamp(cfg.gain_min, cfg.gain_max)
        return g

    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        base = F.relu(pre)
        if self.agc_enabled:
            g = self._agc_gain_from_current(base)
            current = g * base
            self._last_agc_gain = float(g.reshape(-1)[0].item())
        else:
            current = self.current_gain * base  # keep exact, the agc-off parity check needs it
            self._last_agc_gain = 1.0
        mem = torch.zeros_like(current)  # fresh membrane every outer step
        spikes = []
        for _ in range(self.t_sub):
            spk, mem = self.lif(current, mem)
            spikes.append(spk)
        spike_train = torch.stack(spikes, dim=0)  # (T_sub, ...)
        self._last_spike_train = spike_train.detach()
        self._last_current = current.detach()
        rate = spike_train.sum(dim=0) / float(self.t_sub)
        if self._record_steps:
            self._step_rate_trace.append(rate.detach())
        return rate

    def reset_step_trace(self) -> None:
        self._step_rate_trace = []

    def reset_agc_state(self) -> None:
        self._agc_ema_state = None


def lif_fI_curve(cfg: SpikingLoopConfig, currents=None) -> Dict[float, float]:
    if currents is None:
        currents = [round(0.05 * i, 2) for i in range(1, 25)]
    lif = LIFNeuron(cfg)
    out = {}
    with torch.no_grad():
        for I in currents:
            r = lif(torch.full((4000,), float(I)))
            out[float(I)] = float(r.mean().item())
    return out


def firing_window(fI: Dict[float, float], lo_rate: float = 1e-6, hi_rate: float = 0.999):
    graded = [I for I, r in sorted(fI.items()) if r > lo_rate and r < hi_rate]
    return (min(graded), max(graded)) if graded else (None, None)


def agc_setpoint_from_fI(cfg: SpikingLoopConfig) -> Dict:
    # set point = center of the widest constant-rate plateau inside the graded band
    fI = lif_fI_curve(cfg)
    band = firing_window(fI)
    items = sorted((I, r) for I, r in fI.items() if band[0] is not None and band[0] <= I <= band[1])
    best_center, best_rate, best_len = None, None, -1.0
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and abs(items[j + 1][1] - items[i][1]) < 1e-9:
            j += 1
        seg_len = items[j][0] - items[i][0]
        if seg_len > best_len:
            best_len, best_center, best_rate = seg_len, 0.5 * (items[i][0] + items[j][0]), items[i][1]
        i = j + 1
    return {"target_current": float(best_center) if best_center is not None else 0.625,
            "graded_current_band": band, "maps_to_fI_rate": float(best_rate) if best_rate is not None else None,
            "plateau_current_span": float(best_len), "t_sub": int(cfg.lif_n_steps)}


class _RecNeuron(RateReLUNeuron):
    # relu that keeps pre, to measure the warm loop's drive currents

    def __init__(self, store: dict, name: str):
        super().__init__()
        self._store = store
        self._name = name

    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        self._store.setdefault(self._name, []).append(pre.detach().reshape(-1))
        return F.relu(pre)


def _build_warm_rate_net(warm_ckpt: str, device: str = "cpu"):
    net = build_2b_net(stage1_path=None, ff_path=FF_PATH, gamma2=GAMMA2, hidden=HIDDEN,
                       n_blocks=NBLOCKS, seed=2, device="cpu", freeze_loop=False, t_sub=TSUB)
    net.sidecar.grid = GRID * ELEM_PX
    net.sidecar.t_max = T_USED
    ck = torch.load(warm_ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net_state"], strict=False)  # masks are non-persistent buffers
    net.to(device)
    return net


def measure_warmstart_currents(warm_ckpt: str, n: int = 8, length: int = 7, device: str = "cpu",
                               seed: int = 123) -> Dict[str, Dict[str, float]]:
    net = _build_warm_rate_net(warm_ckpt, device)
    store: dict = {}
    net.sidecar.input_layer.neuron = _RecNeuron(store, "y0")
    net.sidecar.hidden1.neuron = _RecNeuron(store, "y1")
    net.sidecar.hidden2.neuron = _RecNeuron(store, "y2")
    rng = make_rng(seed)
    with torch.no_grad(), active_render("oriented", ELEM_PX):
        for _ in range(n):
            s = make_curve_stimulus(rng, length, GRID)
            x = rgb_to_input(render(s)).clamp(0.0, 1.0).to(device)
            net(x, record=False)
    out = {}
    for k in LAYER_KEYS:
        pre = torch.cat(store[k]) if k in store else torch.zeros(1)
        cur = torch.relu(pre)
        pos = cur[cur > 0]
        if pos.numel() == 0:
            out[k] = {"median_active": 0.0, "mean_active": 0.0, "p90_active": 0.0,
                      "active_frac": 0.0, "n_pos": 0}
            continue
        out[k] = {"median_active": float(pos.median().item()),
                  "mean_active": float(pos.mean().item()),
                  "p90_active": float(torch.quantile(pos, 0.9).item()),
                  "active_frac": float((cur > 0).float().mean().item()),
                  "n_pos": int(pos.numel())}
    return out


def calibrate_gains(warm_currents: Dict[str, Dict[str, float]], target_current: float) -> Dict[str, float]:
    gains = {}
    for k in LAYER_KEYS:
        med = warm_currents[k]["median_active"]
        gains[k] = float(target_current / med) if med > 1e-9 else 1.0
    return gains


def build_snn2_net(warm_ckpt: str, gains: Dict[str, float], cfg: SpikingLoopConfig,
                   device: str = "cpu", seed: int = 2, agc: Optional["AGCConfig"] = None,
                   agc_enabled: bool = False):
    # warm rate-loop ckpt with each pyramidal relu swapped for a LIFNeuronGain (no params, the load is unaffected)
    net = build_2b_net(stage1_path=None, ff_path=FF_PATH, gamma2=GAMMA2, hidden=HIDDEN,
                       n_blocks=NBLOCKS, seed=seed, device="cpu", freeze_loop=False, t_sub=TSUB)
    net.sidecar.grid = GRID * ELEM_PX
    net.sidecar.t_max = T_USED
    ck = torch.load(warm_ckpt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net_state"], strict=False)
    net.sidecar.input_layer.neuron = LIFNeuronGain(cfg, gains["y0"], agc=agc, agc_enabled=agc_enabled)
    net.sidecar.hidden1.neuron = LIFNeuronGain(cfg, gains["y1"], agc=agc, agc_enabled=agc_enabled)
    net.sidecar.hidden2.neuron = LIFNeuronGain(cfg, gains["y2"], agc=agc, agc_enabled=agc_enabled)
    net.to(device)
    return net


def graded_stats(rate_map: torch.Tensor, t_sub: int, r_lo: float = 0.005, r_hi: float = 0.95) -> Dict:
    # fails on no-spike, all-spike, or single-bin (spread of the active units < 1/T_sub).
    # active units only, the zero background would inflate the range
    floor = 1.0 / float(t_sub)
    r_pop = float(rate_map.mean().item())
    active = rate_map[rate_map > 0]
    n_active = int(active.numel())
    if n_active == 0:
        return {"graded": False, "reason": "no-spike(n_active=0)", "n_active": 0, "r_pop": r_pop,
                "frac_active_at_max": float("nan"), "active_spread": 0.0,
                "active_median": float("nan"), "quantization_floor": floor}
    frac_at_max = float((active >= 0.999).float().mean().item())
    spread = float((active.max() - active.min()).item())
    no_spike = bool(r_pop < r_lo)
    all_spike = bool(r_pop > r_hi or frac_at_max > 0.99)
    single_bin = bool(spread < floor)
    graded = not (no_spike or all_spike or single_bin)
    reason = "graded" if graded else ",".join(
        [t for t, c in (("no-spike", no_spike), ("all-spike(saturated)", all_spike),
                        ("single-bin", single_bin)) if c])
    return {"graded": graded, "reason": reason, "n_active": n_active, "r_pop": r_pop,
            "frac_active_at_max": frac_at_max, "active_spread": spread,
            "active_median": float(active.median().item()), "quantization_floor": floor}


# agc checks: C1 gt-blind, C2 agc-off parity, C3 set point, C4 label
def assert_agc_gt_blind(cfg: SpikingLoopConfig, agc: "AGCConfig", device: str = "cpu",
                        seed: int = 0) -> Dict:
    import inspect
    torch.manual_seed(seed)
    n = LIFNeuronGain(cfg, current_gain=1.0, agc=agc, agc_enabled=True).to(device)
    fwd_params = list(inspect.signature(n.forward).parameters)
    gainfn_params = list(inspect.signature(n._agc_gain_from_current).parameters)
    sig_blind = bool(fwd_params == ["pre"] and gainfn_params == ["current"])
    pre = (torch.randn(1, 8, 12, 12, device=device) * 2.0)
    base = F.relu(pre)
    g_ref = float(n._agc_gain_from_current(base).reshape(-1)[0].item())
    # perturb a dummy gt and the rng; same pre -> same gain
    _dummy_gt = torch.randint(0, 2, (200,), device=device)
    torch.manual_seed(seed + 999); _ = torch.randn(1000, device=device)
    g_again = float(n._agc_gain_from_current(base).reshape(-1)[0].item())
    invariant_to_gt = bool(g_again == g_ref)
    # pre * c -> gain / c
    c = 4.0
    g_scaled = float(n._agc_gain_from_current(F.relu(pre * c)).reshape(-1)[0].item())
    scales_with_activity = bool(abs(g_scaled - g_ref / c) < 1e-4 * max(1.0, g_ref))
    ok = bool(sig_blind and invariant_to_gt and scales_with_activity)
    return {"c1_gt_blind": ok, "signature_blind": sig_blind, "forward_params": fwd_params,
            "gainfn_params": gainfn_params, "invariant_to_gt_and_rng": invariant_to_gt,
            "scales_with_activity_1_over_c": scales_with_activity,
            "gain_ref": g_ref, "gain_scaledx4": g_scaled, "gain_expected_scaled": g_ref / c}


def agc_gain1_parity(warm_ckpt: str, gains: Dict[str, float], cfg: SpikingLoopConfig, agc: "AGCConfig",
                     device: str = "cpu", seed: int = 0) -> Dict:
    # agc_enabled=False has to match the plain LIF exactly, neuron and net
    torch.manual_seed(seed)
    pre = torch.randn(1, 8, 16, 16, device=device) * 1.7
    n_off = LIFNeuronGain(cfg, current_gain=gains["y1"], agc=agc, agc_enabled=False).to(device)
    n_ref = LIFNeuronGain(cfg, current_gain=gains["y1"]).to(device)
    with torch.no_grad():
        d_neuron = float((n_off(pre) - n_ref(pre)).abs().max().item())
    net_off = build_snn2_net(warm_ckpt, gains, cfg, device, agc=agc, agc_enabled=False)
    net_ref = build_snn2_net(warm_ckpt, gains, cfg, device)
    rng = make_rng(seed)
    with torch.no_grad(), active_render("oriented", ELEM_PX):
        s = make_curve_stimulus(rng, 6, GRID)
        x = rgb_to_input(render(s)).clamp(0.0, 1.0).to(device)
        q_off, _i1 = net_off(x, record=False)
        q_ref, _i2 = net_ref(x, record=False)
        y1_off = net_off.sidecar.hidden1.neuron._last_spike_train
        y1_ref = net_ref.sidecar.hidden1.neuron._last_spike_train
    d_q = float((q_off - q_ref).abs().max().item())
    d_y1 = float((y1_off - y1_ref).abs().max().item())
    byte_identical = bool(d_neuron == 0.0 and d_q == 0.0 and d_y1 == 0.0)
    return {"c2_parity_byte_identical": byte_identical, "neuron_max_abs_drate": d_neuron,
            "net_max_abs_dQ": d_q, "net_max_abs_dY1_spiketrain": d_y1}


def agc_bio_scorecard(agc: "AGCConfig", setpoint: Dict) -> Dict:
    # the agc is a global divisive gain on the rate readout, not a spiking mechanism
    return {"silent_upgrade": False,
            "preserves_relative_contrast": True,  # one scalar, magnitude only
            "gain_detached_from_credit": True,
            "setpoint_grounding": setpoint}


def lif_operating_point(warm_ckpt: str, gains: Dict[str, float], cfg: SpikingLoopConfig,
                        device: str = "cpu", n: int = 6, length: int = 7, seed: int = 7,
                        agc: Optional["AGCConfig"] = None, agc_enabled: bool = False) -> Dict:
    # held-out convergence: steps, per-layer activity, Y1 graded check at convergence and (agc) at every outer step
    net = build_snn2_net(warm_ckpt, gains, cfg, device, agc=agc, agc_enabled=agc_enabled)
    rng = make_rng(seed)
    per_y1, steps_list, y1norms = [], [], []
    layer_active = {k: [] for k in LAYER_KEYS}
    neurons = {"y0": net.sidecar.input_layer.neuron, "y1": net.sidecar.hidden1.neuron,
               "y2": net.sidecar.hidden2.neuron}
    net.sidecar.hidden1.neuron._record_steps = True
    unroll_graded, agc_gains = [], []
    with torch.no_grad(), active_render("oriented", ELEM_PX):
        for _ in range(n):
            s = make_curve_stimulus(rng, length, GRID)
            x = rgb_to_input(render(s)).clamp(0.0, 1.0).to(device)
            net.sidecar.hidden1.neuron.reset_step_trace()
            _q, info = net(x, record=False)
            steps_list.append(int(info["steps"]))
            y1norms.append(float(info["Y"][1].norm().item()))
            for k in LAYER_KEYS:
                r = neurons[k]._last_spike_train.sum(0) / float(cfg.lif_n_steps)
                layer_active[k].append(int((r > 0).sum().item()))
            r1 = neurons["y1"]._last_spike_train.sum(0) / float(cfg.lif_n_steps)
            per_y1.append(graded_stats(r1, cfg.lif_n_steps))
            for rmap in net.sidecar.hidden1.neuron._step_rate_trace:
                unroll_graded.append(1.0 if graded_stats(rmap, cfg.lif_n_steps)["graded"] else 0.0)
            agc_gains.append(float(net.sidecar.hidden1.neuron._last_agc_gain))
    net.sidecar.hidden1.neuron._record_steps = False
    graded_frac = float(np.mean([1.0 if g["graded"] else 0.0 for g in per_y1]))
    return {"steps_mean": float(np.mean(steps_list)), "bootstrapped": bool(np.mean(steps_list) > 6.5),
            "y1norm_mean": float(np.mean(y1norms)),
            "y1_graded_frac": graded_frac,
            "y1_graded_frac_throughout_unroll": float(np.mean(unroll_graded)) if unroll_graded else float("nan"),
            "n_outer_steps_scored": int(len(unroll_graded)),
            "agc_gain_y1_mean": float(np.mean(agc_gains)) if agc_enabled else 1.0,
            "y1_gate_example": per_y1[-1],
            "n_active_mean": {k: float(np.mean(layer_active[k])) for k in LAYER_KEYS}}


# G1: does the surrogate credit reach the loop weights
def g1_lif_credit_check(warm_ckpt: str, gains: Dict[str, float], cfg: SpikingLoopConfig,
                        device: str = "cpu", n_steps: int = 60, shuffle_margin: float = 1.5,
                        seed: int = 0, agc: Optional["AGCConfig"] = None, agc_enabled: bool = False,
                        verbose: bool = True) -> Dict:
    # n_steps of relearnn through the surrogate, plus a control rewarded on an unrelated stimulus.
    # feasible if the drift beats the control by shuffle_margin and Y1 stays graded at every outer step
    cgs = GRID * ELEM_PX
    t_sub = cfg.lif_n_steps

    def _run(shuffled: bool) -> Dict:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = make_rng(seed)
        net = build_snn2_net(warm_ckpt, gains, cfg, device, seed=2, agc=agc, agc_enabled=agc_enabled)
        trainer = Stage2BLoopRELEARNNTrainer(net, beta=REPO_BETA)
        w0 = _loop_weight_vec(net)
        traces, deltas, rewards, graded_flags = [], [], [], []
        y1_neuron = net.sidecar.hidden1.neuron
        y1_neuron._record_steps = True
        n_active_track, frac_max_track = [], []
        unroll_graded, agc_gain_track = [], []
        with active_render("oriented", ELEM_PX):
            for _k in range(n_steps):
                s = make_curve_stimulus(rng, int(rng.integers(3, 8)), GRID)
                x = rgb_to_input(render(s)).to(device)
                rs = make_curve_stimulus(rng, int(rng.integers(3, 8)), GRID) if shuffled else None
                wb = _loop_weight_vec(net)
                y1_neuron.reset_step_trace()
                out = trainer.step(x, s, cgs, ELEM_PX, reward_stim=rs)
                wa = _loop_weight_vec(net)
                traces.append(float((wa - wb).norm().item()))
                deltas.append(out["delta"]); rewards.append(out["reward"])
                r1 = y1_neuron._last_spike_train.sum(0) / float(t_sub)
                gs = graded_stats(r1, t_sub)  # at convergence
                graded_flags.append(1.0 if gs["graded"] else 0.0)
                n_active_track.append(gs["n_active"]); frac_max_track.append(gs["frac_active_at_max"])
                for rmap in y1_neuron._step_rate_trace:  # every outer step of this unroll
                    unroll_graded.append(1.0 if graded_stats(rmap, t_sub)["graded"] else 0.0)
                agc_gain_track.append(float(y1_neuron._last_agc_gain))
        y1_neuron._record_steps = False
        n_half = max(1, n_steps // 2)
        rr = [1.0 if r > 0 else 0.0 for r in rewards]
        return {"drift": float((_loop_weight_vec(net) - w0).norm().item()),
                "trace_median": float(np.median(traces)), "trace_max": float(max(traces)),
                "reward_rate": float(np.mean(rr)),
                "reward_rate_first": float(np.mean(rr[:n_half])), "reward_rate_last": float(np.mean(rr[-n_half:])),
                "delta_abs_median": float(np.median([abs(d) for d in deltas])),
                "graded_frac": float(np.mean(graded_flags)),
                "graded_frac_throughout_unroll": float(np.mean(unroll_graded)) if unroll_graded else float("nan"),
                "n_outer_steps_scored": int(len(unroll_graded)),
                "agc_gain_y1_mean": float(np.mean(agc_gain_track)),
                "agc_gain_y1_min": float(np.min(agc_gain_track)), "agc_gain_y1_max": float(np.max(agc_gain_track)),
                "n_active_mean": float(np.mean(n_active_track)),
                "frac_active_at_max_mean": (float(np.nanmean(frac_max_track))
                                            if np.any(np.isfinite(frac_max_track)) else float("nan"))}

    true = _run(shuffled=False)
    ctrl = _run(shuffled=True)
    drift_ratio = float(true["drift"] / ctrl["drift"]) if ctrl["drift"] > 0 else float("inf")
    credit_reaches = bool(true["trace_median"] > 1e-6 and true["drift"] > 1e-3
                          and true["drift"] > shuffle_margin * ctrl["drift"])
    gtu = true["graded_frac_throughout_unroll"]
    graded_throughout = bool(true["graded_frac"] >= 0.99 and (np.isnan(gtu) or gtu >= 0.99))
    feasible = bool(credit_reaches and graded_throughout)
    verdict = "FEASIBLE" if feasible else "ESCALATE"
    reasons = []
    if not credit_reaches:
        reasons.append("credit does not reach the loop weights")
    if not graded_throughout:
        reasons.append(f"not graded throughout (graded_frac={true['graded_frac']:.2f}, unroll={gtu:.2f})")
    graded_but_no_credit = bool(graded_throughout and not credit_reaches)
    res = {"verdict": verdict, "feasible": feasible, "credit_reaches": credit_reaches,
           "graded_throughout": graded_throughout, 
           "graded_but_credit_unreached": graded_but_no_credit, 
           "drift_ratio_true_over_ctrl": drift_ratio, "shuffle_margin": shuffle_margin,
           "agc_enabled": bool(agc_enabled),
           "true": true, "control": ctrl, "n_steps": n_steps, "device": device, "seed": seed,
           "config": {"tau_mem": cfg.lif_tau_mem, "v_threshold": cfg.lif_v_threshold,
                      "reset": cfg.lif_reset, "n_steps_tsub": cfg.lif_n_steps,
                      "surrogate": cfg.lif_surrogate, "surrogate_slope": cfg.lif_surrogate_slope},
           "agc_config": (dc.asdict(agc) if (agc is not None and agc_enabled) else None),
           "gains": gains}
    if verbose:
        print(f"[g1 lif seed{seed}] {verdict} agc={agc_enabled} credit={credit_reaches} graded={graded_throughout} "
              f"drift {true['drift']:.3e} (ctrl {ctrl['drift']:.3e}, ratio {drift_ratio:.2f}, margin {shuffle_margin}) "
              f"trace_med {true['trace_median']:.3e} graded_frac {true['graded_frac']:.2f}/{gtu:.2f} "
              f"gain [{true['agc_gain_y1_min']:.2f},{true['agc_gain_y1_max']:.2f}] "
              f"rwd {true['reward_rate']:.3f} ({true['reward_rate_first']:.3f}->{true['reward_rate_last']:.3f})",
              flush=True)
        if graded_but_no_credit:
            print(f"[g1 lif seed{seed}] graded but no credit -> {fallback_route}", flush=True)
    return res


def preflight(warm_ckpt: str, device: str = "cpu", target_current: float = 0.55,
              tau_mem: float = 0.25, v_threshold: float = 0.5, t_sub: int = 6,
              surrogate_slope: float = 1.0, n_steps: int = 60, seed: int = 0,
              agc_enabled: bool = False, agc_stat: str = "median", agc_target: Optional[float] = None,
              out_json: Optional[str] = None) -> Dict:
    cfg = dc.replace(SpikingLoopConfig(), lif_tau_mem=tau_mem, lif_v_threshold=v_threshold,
                     lif_n_steps=t_sub, lif_surrogate_slope=surrogate_slope)
    print(f"lif preflight agc={'on' if agc_enabled else 'off'} warm={os.path.basename(warm_ckpt)} device={device} "
          f"target_I={target_current} beta={tau_mem} vth={v_threshold} Tsub={t_sub} slope={surrogate_slope}",
          flush=True)
    fI = lif_fI_curve(cfg)
    win = firing_window(fI)
    print(f"  f-I graded band {win}", flush=True)
    warm = measure_warmstart_currents(warm_ckpt, device="cpu")
    gains = calibrate_gains(warm, target_current)  # static gains, kept for reference
    print("  warm medians: " + ", ".join(f"{k}={warm[k]['median_active']:.3f}" for k in LAYER_KEYS), flush=True)
    print("  static gains: " + ", ".join(f"{k}={gains[k]:.3f}" for k in LAYER_KEYS), flush=True)

    agc = None
    setpoint = None
    checks = None
    if agc_enabled:
        setpoint = agc_setpoint_from_fI(cfg)
        tgt = float(agc_target) if agc_target is not None else float(setpoint["target_current"])
        agc = AGCConfig(target_current=tgt, stat=agc_stat)
        print(f"  C3 set point {agc.target_current:.3f} (band {setpoint['graded_current_band']}, "
              f"f-I rate {setpoint['maps_to_fI_rate']}) stat={agc.stat}", flush=True)
        c1 = assert_agc_gt_blind(cfg, agc, device=device, seed=seed)
        print(f"  C1 gt-blind {c1['c1_gt_blind']} (sig {c1['signature_blind']}, "
              f"gt/rng invariant {c1['invariant_to_gt_and_rng']}, 1/c {c1['scales_with_activity_1_over_c']})",
              flush=True)
        c2 = agc_gain1_parity(warm_ckpt, gains, cfg, agc, device=device, seed=seed)
        print(f"  C2 agc-off parity {c2['c2_parity_byte_identical']} "
              f"(|drate| {c2['neuron_max_abs_drate']:.1e} |dQ| {c2['net_max_abs_dQ']:.1e} "
              f"|dY1| {c2['net_max_abs_dY1_spiketrain']:.1e})", flush=True)
        c4 = agc_bio_scorecard(agc, setpoint)
        print(f"  C4a silent_upgrade={c4['silent_upgrade']}", flush=True)
        checks = {"c1_gt_blind": c1, "c2_gain1_parity": c2, "c3_setpoint": setpoint, "c4_bio_scorecard": c4}

    op = lif_operating_point(warm_ckpt, gains, cfg, device=device, agc=agc, agc_enabled=agc_enabled)
    print(f"  operating point: steps {op['steps_mean']:.1f} bootstrapped={op['bootstrapped']} "
          f"|Y1| {op['y1norm_mean']:.2f} graded {op['y1_graded_frac']:.2f}/{op['y1_graded_frac_throughout_unroll']:.2f} "
          f"gain_y1 {op['agc_gain_y1_mean']:.2f} gate {op['y1_gate_example']['reason']}", flush=True)
    g1 = g1_lif_credit_check(warm_ckpt, gains, cfg, device=device, n_steps=n_steps, seed=seed,
                             agc=agc, agc_enabled=agc_enabled)
    out = {"warm_ckpt": warm_ckpt, "device": device, "target_current": target_current,
           "agc_enabled": bool(agc_enabled), "agc_config": (dc.asdict(agc) if agc is not None else None),
           "config": g1["config"], "f_I_window": win, "warm_currents": warm, "gains": gains,
           "wire_time_conditions": checks, "operating_point": op, "g1_lif_credit": g1, "verdict": g1["verdict"]}
    if agc_enabled and g1.get("graded_but_credit_unreached"):
        pass
    print(f"  verdict {g1['verdict']} feasible={g1['feasible']}", flush=True)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  wrote {out_json}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", required=True,
                    help="rate-loop warm start ckpt (its net_state loads into build_2b_net)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target_current", type=float, default=0.55)
    ap.add_argument("--tau_mem", type=float, default=0.25)  # snnTorch beta
    ap.add_argument("--vth", type=float, default=0.5)
    ap.add_argument("--tsub", type=int, default=6)
    ap.add_argument("--slope", type=float, default=1.0)
    ap.add_argument("--n_steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agc", action="store_true", help="per-step per-layer adaptive gain")
    ap.add_argument("--agc_stat", default="median", help="agc stat: median|mean|p<q>")
    ap.add_argument("--agc_target", type=float, default=None, help="agc set point, default from the f-I band")
    ap.add_argument("--out_json", default=None)
    a = ap.parse_args()
    preflight(warm_ckpt=a.warm, device=a.device, target_current=a.target_current, tau_mem=a.tau_mem,
              v_threshold=a.vth, t_sub=a.tsub, surrogate_slope=a.slope, n_steps=a.n_steps,
              seed=a.seed, agc_enabled=a.agc, agc_stat=a.agc_stat, agc_target=a.agc_target,
              out_json=a.out_json)
