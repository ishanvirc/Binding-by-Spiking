# -*- coding: utf-8 -*-
# counter must not touch the forward: q and steps torch.equal, counting off vs on
# small random net on cpu, no ckpt
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.rate_loop.model import FFScaleSelect, Stage1RateRNN
from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig
from mvbasnn.spiking_port.ms_resnet import MSResNetFrontEnd
from mvbasnn.spiking_port.network import Stage2ANet
from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain
from mvbasnn.spiking_port.spike_op_counter import SpikeOpProbe

LAYER_ATTR = {"y0": "input_layer", "y1": "hidden1", "y2": "hidden2"}  # pyramidal output per population


def build_smoke_net(seed: int = 0, hidden: int = 8, n_blocks: int = 3, gamma2: float = 0.5,
                    spike_layer: Optional[str] = None, current_gain: float = 1.0,
                    t_max: int = 8, min_iters: int = 4, open_ff_gate: bool = True) -> Stage2ANet:
    # same modules as the real net, small enough for cpu. fixture only
    torch.manual_seed(seed)
    ff = FFScaleSelect()
    s1 = Stage1RateRNN(ff)
    sub = MSResNetFrontEnd(channels=3, hidden=hidden, n_blocks=n_blocks, gamma2=gamma2)
    net = Stage2ANet.from_stage1(s1, sub)
    net.sidecar.t_max = int(t_max)
    net.sidecar.min_iters = int(min_iters)
    if open_ff_gate:
        # at random init the gate sits under its 0.7 threshold everywhere and the loop lifs never
        # fire; +2 on the bias opens it
        with torch.no_grad():
            for l in net.ff.ff_out:
                if net.ff.ff_out[l].bias is not None:
                    net.ff.ff_out[l].bias.add_(2.0)
    if spike_layer is not None:
        setattr(getattr(net.sidecar, LAYER_ATTR[spike_layer]), "neuron",
                LIFNeuronGain(SpikingLoopConfig(), current_gain=float(current_gain)))
    return net.eval()


def smoke_stimulus(seed: int = 1234, batch: int = 1, grid: int = 36) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed))
    return torch.rand((batch, 3, grid, grid), generator=g).clamp(0.0, 1.0)


class _UlpPerturbation:
    # +1 ulp on every q element, removable mid-run

    def __init__(self, net: torch.nn.Module):
        self.handle = net.register_forward_hook(self._hook)

    @staticmethod
    def _hook(_m, _args, out):
        q, info = out
        return torch.nextafter(q, torch.full_like(q, float("inf"))), info

    def remove(self) -> None:
        self.handle.remove()


@torch.no_grad()
def _run(net, x) -> Dict:
    q, info = net(x)
    return {"q": q.detach().clone(), "steps": int(info["steps"]),
            "firing_rate": float(info["substrate"].get("firing_rate", float("nan")))}


def _cmp(a: Dict, b: Dict) -> Dict:
    return {"torch_equal": bool(torch.equal(a["q"], b["q"])),
            "torch_allclose": bool(torch.allclose(a["q"], b["q"])),
            "steps_equal": bool(a["steps"] == b["steps"]),
            "steps": [a["steps"], b["steps"]]}


@torch.no_grad()
def check_arm(arm: str, seed: int, grid: int) -> Dict:
    net = build_smoke_net(seed=seed, spike_layer=(None if arm == "rate" else arm))
    x = smoke_stimulus(seed=seed + 1234, grid=grid)

    a1 = _run(net, x)
    finite = bool(torch.isfinite(a1["q"]).all().item())
    a2 = _run(net, x)  # determinism control

    probe_off = SpikeOpProbe(net, enabled=False).attach()
    n_hooks_off = len(probe_off._handles)
    b = _run(net, x)
    probe_off.detach()

    probe_on = SpikeOpProbe(net, enabled=True).attach()
    n_hooks_on = len(probe_on._handles)
    c = _run(net, x)
    probe_on.detach()

    probe_d = SpikeOpProbe(net, enabled=True).attach()
    pert = _UlpPerturbation(net)
    d = _run(net, x)  # must differ
    pert.remove()
    probe_d.detach()

    probe_on2 = SpikeOpProbe(net, enabled=True).attach()
    c2 = _run(net, x)  # perturbation removed
    probe_on2.detach()

    cmp_det, cmp_off, cmp_on = _cmp(a1, a2), _cmp(a1, b), _cmp(a1, c)
    cmp_pert, cmp_back = _cmp(a1, d), _cmp(a1, c2)
    passed = (cmp_det["torch_equal"] and cmp_off["torch_equal"] and cmp_on["torch_equal"]
              and (not cmp_pert["torch_equal"]) and cmp_back["torch_equal"]
              and cmp_det["steps_equal"] and cmp_off["steps_equal"] and cmp_on["steps_equal"]
              and cmp_back["steps_equal"] and finite and n_hooks_off == 0 and n_hooks_on > 0)
    return {
        "arm": arm,
        "q_all_finite": finite,
        "hooks_registered_when_counting_off": int(n_hooks_off),
        "hooks_registered_when_counting_on": int(n_hooks_on),
        "1_determinism_control_must_be_equal": cmp_det,
        "2_counting_off_must_be_equal": cmp_off,
        "3_counting_on_must_be_equal": cmp_on,
        "4_one_ulp_sensitivity_control_must_be_UNEQUAL": cmp_pert,
        "5_perturbation_removed_must_be_equal_again": cmp_back,
        "substrate_firing_rate": [a1["firing_rate"], c["firing_rate"]],
        "verdict": "PASS" if passed else "FAIL",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="rate,y0,y1,y2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=36)
    ap.add_argument("--json", default=None, help="write the result json here")
    a = ap.parse_args(argv)

    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    print("counter identity check", flush=True)
    print("allclose for contrast only", flush=True)
    out = {"arms": {}, "torch_version": torch.__version__}
    ok = True
    for arm in arms:
        r = check_arm(arm, a.seed, a.grid)
        out["arms"][arm] = r
        ok = ok and (r["verdict"] == "PASS")
        print("", flush=True)
        print("[arm %s]  hooks off/on = %d/%d   q finite = %s"
              % (arm, r["hooks_registered_when_counting_off"],
                 r["hooks_registered_when_counting_on"], r["q_all_finite"]), flush=True)
        for k in ("1_determinism_control_must_be_equal", "2_counting_off_must_be_equal",
                  "3_counting_on_must_be_equal", "4_one_ulp_sensitivity_control_must_be_UNEQUAL",
                  "5_perturbation_removed_must_be_equal_again"):
            c = r[k]
            print("    %-46s torch.equal=%-5s  allclose=%-5s  steps=%s"
                  % (k, c["torch_equal"], c["torch_allclose"], c["steps"]), flush=True)
        print("    -> %s" % r["verdict"], flush=True)
    out["verdict"] = "PASS" if ok else "FAIL"
    print("", flush=True)
    print("overall %s" % out["verdict"], flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=2)
        print("wrote %s" % a.json, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
