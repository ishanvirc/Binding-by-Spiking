# stage-2A parity: sidecar vs stage-1, loop/substrate isolation, bridge round trip, composed acc

from __future__ import annotations
# inputs resolve relative to the repo root (override with MVBA_REPO_ROOT)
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

# outputs go to results (override with MVBA_ARTIFACTS_DIR)
_REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = __import__("pathlib").Path(__import__("os").environ.get(
    "MVBA_ARTIFACTS_DIR", _REPO_ROOT / "results"))

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import Stage1RateRNN, FFScaleSelect, rgb_to_input
from mvbasnn.spiking_port.ms_resnet import MSResNetFrontEnd
from mvbasnn.spiking_port.recurrent_loop import SideCarLoop
from mvbasnn.spiking_port.network import Stage2ANet
from mvbasnn.spiking_port.spike_rate_bridge import SpikeRateBridge
from mvbasnn.tasks.curve_tracing import (make_curve_stimulus, make_accuracy_set, render_rgb,
                                         render, argmax_to_geometry, active_elem_px)
from mvbasnn.common.config import DEFAULT


def _curve_tensor(seed: int = 0, length: int = 7):
    from mvbasnn.common.seeding import make_rng
    return rgb_to_input(render_rgb(make_curve_stimulus(make_rng(seed), length=length)))


@torch.no_grad()
def stage1_parity_check(seed: int = 0, n: int = 5) -> Dict:
    # shared layers, dQ should be exactly 0
    torch.manual_seed(seed)
    ff = FFScaleSelect(); ff.freeze()
    net = Stage1RateRNN(ff); net.eval()
    sidecar = SideCarLoop.from_stage1(net)
    max_dq, max_dtraj, all_steps_match = 0.0, 0.0, True
    for k in range(n):
        stim = _curve_tensor(seed=seed + k, length=7)
        q1, info1 = net(stim, record=True)
        gates = net.ff(stim)
        q2, info2 = sidecar(gates, stimulus_drive=stim, record=True)
        max_dq = max(max_dq, float((q1 - q2).abs().max().item()))
        all_steps_match = all_steps_match and (info1["steps"] == info2["steps"])
        for (a0, a1, a2), (b0, b1, b2) in zip(info1["traj"], info2["traj"]):
            d = max(float((a0 - b0).abs().max()), float((a1 - b1).abs().max()),
                    float((a2 - b2).abs().max()))
            max_dtraj = max(max_dtraj, d)
    return {"max_abs_dQ": max_dq, "max_abs_dtraj": max_dtraj,
            "steps_match": bool(all_steps_match),
            "passes": bool(max_dq == 0.0 and max_dtraj == 0.0 and all_steps_match)}


def loop_off_shortcut_check(net: Stage2ANet) -> Dict:
    sub_ids = {id(p) for p in net.substrate.parameters()}
    loop_ids = {id(p) for p in net.sidecar.parameters()}
    disjoint = len(sub_ids & loop_ids) == 0
    substrate_frozen = net.substrate.is_frozen
    # crude: only looks at forward()'s signature
    import inspect
    sub_params = list(inspect.signature(net.substrate.forward).parameters)
    loop_state_names = {"gates", "y", "y0", "y1", "y2", "loop_state", "q", "sidecar",
                        "drive", "stimulus_drive", "upper_y", "horiz"}
    one_directional = (sub_params[0] == "stimulus_rgb"
                       and not (set(sub_params) & loop_state_names))
    return {"params_disjoint": bool(disjoint), "substrate_frozen": bool(substrate_frozen),
            "loop_output_not_fed_back": bool(one_directional),
            "passes": bool(disjoint and substrate_frozen and one_directional)}


@torch.no_grad()
def seam_c_fidelity_check(substrate: MSResNetFrontEnd, seed: int = 0) -> Dict:
    # only the bridge round trip is gated; hu2021 range is trained imagenet, ours sits lower
    bridge = SpikeRateBridge(t_sub=substrate.t_sub)
    torch.manual_seed(seed)
    probe = torch.rand(1, 3, 12, 12)
    rt = bridge.roundtrip_error(probe)
    stim = _curve_tensor(seed=seed, length=7).clamp(0.0, 1.0)
    rate, sub_info = substrate(stim)
    err = (rate - stim).abs()
    return {"bridge_roundtrip": rt,
            "substrate_firing_rate_on_curve": sub_info["firing_rate"],
            "hu2021_sparsity_range": [0.192, 0.225],
            "substrate_rate_vs_input_max_abs": float(err.max().item()),
            "substrate_rate_vs_input_mean_abs": float(err.mean().item()),
            "rate_margin": sub_info["rate_margin"],
            "passes": bool(rt["within_floor"])}


@torch.no_grad()
def composed_accuracy_check(trained_net_path: str, n: int = 200, seed: int = 4242) -> Optional[Dict]:
    # acc gap = spike-rate quantization cost
    from mvbasnn.metrics.accuracy import curve_tracing_accuracy
    p = Path(trained_net_path)
    if not p.exists():
        return None
    net = Stage1RateRNN(FFScaleSelect())
    net.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True))
    net.eval()
    substrate = MSResNetFrontEnd(); substrate.freeze()
    s2 = Stage2ANet.from_stage1(net, substrate)
    stims, n_excluded = make_accuracy_set(n=n, two_tier_solvable=True, seed=seed)
    g = DEFAULT.task.grid
    sel1, sel2, tgt = [], [], []
    for s in stims:
        x = rgb_to_input(render(s))
        q1, _ = net(x); q2, _ = s2(x)
        f1 = int(q1.reshape(-1).argmax().item()); f2 = int(q2.reshape(-1).argmax().item())
        sel1.append(argmax_to_geometry(f1, q1.shape[-1], active_elem_px()))
        sel2.append(argmax_to_geometry(f2, q2.shape[-1], active_elem_px())); tgt.append(s.target_end)
    a1, _, n1 = curve_tracing_accuracy(sel1, tgt, return_ci=True)
    a2, _, _ = curve_tracing_accuracy(sel2, tgt, return_ci=True)
    return {"net": p.name, "n_eval": int(n1), "n_excluded": int(n_excluded),
            "stage1_baseline_acc": float(a1), "stage2a_acc": float(a2),
            "seam_c_delta": float(a1 - a2), "t_sub": substrate.t_sub}


def _smoke() -> None:
    print("stage-2A parity")
    p1 = stage1_parity_check()
    print(f"[1] side-car == stage-1: max|dQ|={p1['max_abs_dQ']:.2e} "
          f"max|dtraj|={p1['max_abs_dtraj']:.2e} steps_match={p1['steps_match']} pass={p1['passes']}")

    torch.manual_seed(0)
    ff = FFScaleSelect(); ff.freeze()
    net0 = Stage1RateRNN(ff); net0.eval()
    sub0 = MSResNetFrontEnd(); sub0.freeze()
    s2 = Stage2ANet.from_stage1(net0, sub0)
    p2 = loop_off_shortcut_check(s2)
    print(f"[2] loop off shortcut: params_disjoint={p2['params_disjoint']} "
          f"substrate_frozen={p2['substrate_frozen']} "
          f"loop_not_fed_back={p2['loop_output_not_fed_back']} pass={p2['passes']}")

    p3 = seam_c_fidelity_check(sub0)
    rt = p3["bridge_roundtrip"]
    print(f"[3] seam c: bridge max|err|={rt['max_abs_err']:.4f} "
          f"floor=1/T_sub={rt['quantization_floor']:.4f} within_floor={rt['within_floor']}; "
          f"substrate firing_rate={p3['substrate_firing_rate_on_curve']:.3f}; "
          f"rate-vs-input mean|err|={p3['substrate_rate_vs_input_mean_abs']:.4f} "
          f"pass={p3['passes']}")
    rm = p3["rate_margin"]
    print(f"    rate margin: n_active={rm['n_active']} frac_below_floor={rm.get('frac_below_floor')}")

    # (4)
    stim = _curve_tensor(seed=1, length=7)
    q, info = s2(stim, record=True)
    finite = bool(torch.isfinite(q).all())
    print(f"[4a] composed forward (untrained): Q finite={finite} shape={tuple(q.shape)} "
          f"loop steps={info['steps']} sub firing_rate={info['substrate']['firing_rate']:.3f}")
    _trained_net = _repo("results/checkpoints/loop_relearnn.pt")
    p4 = composed_accuracy_check(_trained_net)
    if p4 is None:
        print(f"[4b] composed accuracy: {_trained_net} not found, skipped")
    else:
        print(f"[4b] composed accuracy ({p4['net']}, n={p4['n_eval']}): "
              f"stage-1 {p4['stage1_baseline_acc']:.3f} -> stage-2A {p4['stage2a_acc']:.3f} "
              f"(seam c delta {p4['seam_c_delta']:+.3f}, T_sub={p4['t_sub']})")

    out = {"stage1_parity": p1, "loop_off_shortcut": p2, "seam_c_fidelity": p3,
           "composed_forward_finite": finite, "composed_accuracy": p4}
    gates_pass = p1["passes"] and p2["passes"] and p3["passes"] and finite
    out["architecture_parity_gate"] = bool(gates_pass)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(str(ARTIFACTS_DIR / "stage2a_parity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"gate pass={gates_pass}")
    print(f"wrote {ARTIFACTS_DIR / 'stage2a_parity.json'}")


if __name__ == "__main__":
    _smoke()
