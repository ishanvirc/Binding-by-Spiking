# -*- coding: utf-8 -*-
# achieved drive/floor per locus in the scored run, plus a relu pass at the same n (sample vs substrate)
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

import dataclasses as dc
from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig

CKPT_DIR = _HERE.parents[2] / "results"
DEFAULT_OUT = CKPT_DIR / "achieved_ratio.json"

ACHIEVED_RATIO_REPORT_TOL = 0.01  # same tol as beta_r_plane.py
RATIO_TARGET = 4.343
RESERVOIR_CAP = 4_000_000  # per locus


def _floor_for(cfg_like) -> float:
    # I_min = vth (1-beta)/(1-beta^T), vth/T at beta=1; same as the census
    beta = float(cfg_like.lif_tau_mem)
    vth = float(cfg_like.lif_v_threshold)
    T = int(cfg_like.lif_n_steps)
    if abs(beta - 1.0) < 1e-12:
        return vth / T
    return vth * (1.0 - beta) / (1.0 - beta ** T)


class _Reservoir:
    # reservoir sample, positive drive only
    def __init__(self, cap: int, seed: int):
        self.cap = int(cap)
        self.buf: Optional[torch.Tensor] = None
        self.n_seen = 0
        self.g = torch.Generator().manual_seed(int(seed))

    def add(self, vals: torch.Tensor) -> None:
        vals = vals.detach().reshape(-1).float().cpu()
        vals = vals[vals > 0]
        if vals.numel() == 0:
            return
        if self.buf is None:
            self.buf = vals[: self.cap].clone()
            self.n_seen = int(vals.numel())
            if vals.numel() > self.cap:
                self._replace(vals[self.cap:])
            return
        room = self.cap - int(self.buf.numel())
        if room > 0:
            take = vals[:room]
            self.buf = torch.cat([self.buf, take])
            self.n_seen += int(take.numel())
            vals = vals[room:]
        if vals.numel():
            self._replace(vals)

    def _replace(self, vals: torch.Tensor) -> None:
        for v in vals:
            self.n_seen += 1
            j = int(torch.randint(0, self.n_seen, (1,), generator=self.g).item())
            if j < self.cap:
                self.buf[j] = v

    def median(self) -> Optional[float]:
        if self.buf is None or self.buf.numel() == 0:
            return None
        return float(self.buf.median().item())

    def stats(self) -> Dict[str, Optional[float]]:
        # the median can sit still with n while the mean and quartiles move
        if self.buf is None or self.buf.numel() == 0:
            return {"median": None, "mean": None, "q25": None, "q75": None}
        b = self.buf
        return {"median": float(b.median().item()), "mean": float(b.mean().item()),
                "q25": float(torch.quantile(b, 0.25).item()),
                "q75": float(torch.quantile(b, 0.75).item())}

    def report(self) -> Dict:
        return {"n_positive_seen": int(self.n_seen),
                "n_retained": 0 if self.buf is None else int(self.buf.numel()),
                "cap": self.cap,
                "subsampled": bool(self.n_seen > self.cap)}


def build_recorder(base_cls):
    class _RecLIFGain(base_cls):
        def __init__(self, *a, reservoir: _Reservoir = None, **kw):
            super().__init__(*a, **kw)
            self._res = reservoir

        def forward(self, pre: torch.Tensor) -> torch.Tensor:
            if self._res is not None:
                self._res.add(F.relu(pre))
            return super().forward(pre)

    return _RecLIFGain


def run(seeds: List[int], n: int, ratio: float, device: str, out_json: str,
        t_sub: Optional[int] = None) -> Dict:
    from mvbasnn.experiments.carrier_exchange import (build_transplant_net, measure_warm_currents,
                                                    LAYER_ATTR, HELDOUT_SEED_BASE, ELEM, _RecNeuron)
    from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain
    from mvbasnn.rate_loop.model import rgb_to_input
    from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,
                                             argmax_to_geometry, make_accuracy_set)
    from mvbasnn.metrics.accuracy import curve_tracing_accuracy

    RecLIF = build_recorder(LIFNeuronGain)
    cfg = SpikingLoopConfig()
    if t_sub is not None:
        # floor moves with T_sub, gain re-solved per window like the census
        cfg = dc.replace(cfg, lif_n_steps=int(t_sub))
    fl = _floor_for(cfg)
    layers = ["y0", "y1", "y2"]
    per_seed: List[Dict] = []

    print("achieved drive/floor ratio, device %s" % device, flush=True)
    print("  cfg: beta=%s vth=%s T_sub=%s | floor=%.9g | ratio_nominal=%s | n=%d"
          % (cfg.lif_tau_mem, cfg.lif_v_threshold, cfg.lif_n_steps, fl, ratio, n), flush=True)

    for sd in seeds:
        warm = measure_warm_currents(sd, device)  # calibration: ReLU net, n=12
        net = build_transplant_net(sd, device)
        gains, res = {}, {}
        for L in layers:
            g = (float(ratio) * fl / warm[L]) if warm[L] > 1e-9 else 1.0
            res[L] = _Reservoir(RESERVOIR_CAP, seed=1000 * sd + layers.index(L))
            setattr(getattr(net.sidecar, LAYER_ATTR[L]), "neuron",
                    RecLIF(cfg, current_gain=float(g), reservoir=res[L]).to(device))
            gains[L] = float(g)

        stims, n_ex = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + sd)
        sel, tgt, steps_spk = [], [], []
        with torch.no_grad():
            with active_render("oriented", ELEM):
                for s in stims:
                    q, info = net(rgb_to_input(render(s)).to(device))
                    steps_spk.append(int(info.get("steps", -1)))
                    sel.append(argmax_to_geometry(int(q.reshape(-1).argmax().item()),
                                                  q.shape[-1], active_elem_px()))
                    tgt.append(tuple(s.target_end))
        acc, (lo, hi), nn_ = curve_tracing_accuracy(sel, tgt, return_ci=True)

        # relu pass, same stimuli
        rnet = build_transplant_net(sd, device)
        rres, steps_relu = {}, []
        rstore: dict = {}
        for L in layers:
            setattr(getattr(rnet.sidecar, LAYER_ATTR[L]), "neuron", _RecNeuron(rstore, L))
        with torch.no_grad():
            with active_render("oriented", ELEM):
                for s in stims:
                    _q, rinfo = rnet(rgb_to_input(render(s)).to(device))
                    steps_relu.append(int(rinfo.get("steps", -1)))
        for L in layers:
            r = _Reservoir(RESERVOIR_CAP, seed=7000 + 1000 * sd + layers.index(L))
            for chunk in rstore.get(L, []):
                r.add(chunk)
            rres[L] = r
        rstore.clear()

        row: Dict = {
            "seed": int(sd), "floor": float(fl), "ratio_nominal": float(ratio),
            "n_scored": int(nn_), "path_accuracy": float(acc),
            "wilson95": [float(lo), float(hi)],
            "stimuli_excluded_by_solvability_filter": int(n_ex),
            "warm_calibration_median": {L: float(warm[L]) for L in layers},
            "current_gain_per_locus": gains,
            "drive_over_floor_nominal": {L: gains[L] * warm[L] / fl for L in layers},
            "warm_scored_run_median": {}, "ratio_achieved": {},
            "abs_rel_deviation": {}, "reservoir": {},
            "warm_relu_at_scored_n_median": {}, "reservoir_relu_at_scored_n": {},
            "stats_spiking_at_scored_n": {}, "stats_relu_at_scored_n": {},
            "dev_by_statistic": {},
            "dev_sample_component": {}, "dev_substrate_component": {},
            "settle_steps_spiking": {"mean": (sum(steps_spk) / len(steps_spk)) if steps_spk else None,
                                     "min": min(steps_spk) if steps_spk else None,
                                     "max": max(steps_spk) if steps_spk else None},
            "settle_steps_relu": {"mean": (sum(steps_relu) / len(steps_relu)) if steps_relu else None,
                                  "min": min(steps_relu) if steps_relu else None,
                                  "max": max(steps_relu) if steps_relu else None},
        }
        for L in layers:
            m = res[L].median()
            row["reservoir"][L] = res[L].report()
            row["warm_scored_run_median"][L] = m
            if m is None:
                row["ratio_achieved"][L] = None
                row["abs_rel_deviation"][L] = None
            else:
                a = gains[L] * m / fl
                row["ratio_achieved"][L] = float(a)
                row["abs_rel_deviation"][L] = float(abs(a / float(ratio) - 1.0))
            mr = rres[L].median()
            sp, sr = res[L].stats(), rres[L].stats()
            row["stats_spiking_at_scored_n"][L] = sp
            row["stats_relu_at_scored_n"][L] = sr
            # per statistic too, the median can hide a sample effect
            row["dev_by_statistic"][L] = {
                k: (None if (sr.get(k) is None or warm[L] <= 1e-12) else
                    {"sample": float(abs(sr[k] / warm[L] - 1.0)),
                     "substrate": (None if (sp.get(k) is None or not sr.get(k)) else
                                   float(abs(sp[k] / sr[k] - 1.0)))})
                for k in ("median", "mean", "q25", "q75")}
            row["reservoir_relu_at_scored_n"][L] = rres[L].report()
            row["warm_relu_at_scored_n_median"][L] = mr
            # sample: ReLU at n vs ReLU at 12
            row["dev_sample_component"][L] = (
                None if (mr is None or warm[L] <= 1e-12) else float(abs(mr / warm[L] - 1.0)))
            # substrate: spiking at n vs ReLU at n
            row["dev_substrate_component"][L] = (
                None if (m is None or mr is None or mr <= 1e-12) else float(abs(m / mr - 1.0)))
        per_seed.append(row)
        print("  seed %d acc=%.4f | dev y0=%s y1=%s y2=%s"
              % (sd, acc, *[("%.6f" % row["abs_rel_deviation"][L]
                             if row["abs_rel_deviation"][L] is not None else "None")
                            for L in layers]), flush=True)

    def pooled(L, key="abs_rel_deviation"):
        v = [r[key][L] for r in per_seed if r[key][L] is not None]
        return (sum(v) / len(v)) if v else None

    dev = {L: pooled(L) for L in layers}
    dev_sample = {L: pooled(L, "dev_sample_component") for L in layers}
    dev_substrate = {L: pooled(L, "dev_substrate_component") for L in layers}
    have = all(dev[L] is not None for L in layers)
    tol = ACHIEVED_RATIO_REPORT_TOL
    # breach -> whichever component is bigger
    breach = [L for L in layers if dev[L] is not None and dev[L] > tol]
    comps_ok = all(dev_sample[L] is not None and dev_substrate[L] is not None for L in breach)
    if not have:
        verdict, why = "INDETERMINATE", "no positive drive at some locus"
    elif not breach:
        verdict, why = ("(a) nominal ok",
                        "dev_total <= %g at every locus" % tol)
    elif not comps_ok:
        verdict, why = ("INDETERMINATE",
                        "breach without decomposition")
    elif all(dev_substrate[L] > dev_sample[L] for L in breach):
        verdict, why = ("(b) substrate",
                        "substrate-dominated: %s" % ",".join(breach))
    elif all(dev_sample[L] >= dev_substrate[L] for L in breach):
        verdict, why = ("(c) calib sample too small",
                        "sample-dominated: %s" % ",".join(breach))
    else:
        verdict, why = ("(d) mixed",
                        "substrate %s, sample %s"
                        % ([L for L in breach if dev_substrate[L] > dev_sample[L]],
                           [L for L in breach if dev_sample[L] >= dev_substrate[L]]))

    result = {
        "cfg": {"beta": cfg.lif_tau_mem, "vth": cfg.lif_v_threshold, "t_sub": cfg.lif_n_steps,
                "reset": str(cfg.lif_reset)},
        "t_sub_override": (None if t_sub is None else int(t_sub)),
        "floor": float(fl), "ratio_nominal": float(ratio), "n_per_seed": int(n),
        "seeds": [int(s) for s in seeds], "device": str(device),
        "calibration_n_stimuli": 12,
        "per_seed": per_seed,
        "pooled_abs_rel_deviation": dev,
        "pooled_dev_sample_component": dev_sample,
        "pooled_dev_substrate_component": dev_substrate,
        "tolerance": tol,
        "breaching_loci": breach,
        "produced_by": "achieved_ratio.py",
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("\n  pooled dev: " + "  ".join("%s=%s" % (L, dev[L]) for L in layers), flush=True)
    print("  verdict: %s (%s)" % (verdict, why), flush=True)
    print("  wrote %s" % out_json, flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--ratio", type=float, default=RATIO_TARGET)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tsub", type=int, default=None,
                    help="T_sub override")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    run([int(s) for s in a.seeds.split(",") if s.strip()], a.n, a.ratio, dev, a.out, a.tsub)


if __name__ == "__main__":
    main()
