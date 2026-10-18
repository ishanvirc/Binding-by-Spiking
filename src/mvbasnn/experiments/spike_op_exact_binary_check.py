# -*- coding: utf-8 -*-
# check count_binary_unmatched against a conv-free enumeration (0/1 tap tables + einsum)
# cpu only, no ckpt
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import argparse
import functools
import dataclasses as dc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.spiking_port.spike_op_counter import (OpCounter, SpikeOpProbe, exact_conv2d_sops)

ONES_K = "sops_exact_ones_kernel_binary_unmatched"
NZW_K = "sops_exact_nonzero_weights_binary_unmatched"
NEW_LAYER_KEYS = {"binary_unmatched_calls_counted_exactly", "binary_unmatched_calls_exact_unavailable",
                  ONES_K, NZW_K, "input_binary_on_every_call",
                  ONES_K + "_per_inference", NZW_K + "_per_inference"}
NEW_TOTAL_KEYS = {ONES_K, ONES_K + "_per_inference", NZW_K, NZW_K + "_per_inference",
                  "binary_unmatched_layers_in_total",
                  "binary_unmatched_layers_excluded_for_nonbinary_calls",
                  "binary_unmatched_layers_with_exact_unavailable"}


def _pair(v) -> Tuple[int, int]:
    return (int(v[0]), int(v[1])) if isinstance(v, (tuple, list)) else (int(v), int(v))


def _pads(mod: nn.Module) -> Tuple[int, int]:
    p = mod.padding
    if isinstance(p, str):
        if p == "valid":
            return (0, 0)
        kh, kw = _pair(mod.kernel_size)
        dh, dw = _pair(mod.dilation)
        return (dh * (kh - 1) // 2, dw * (kw - 1) // 2)  # 'same', stride 1, left side
    return _pair(p)


@functools.lru_cache(maxsize=None)
def _taps(n_in: int, n_out: int, k: int, s: int, p: int, d: int, transposed: bool) -> torch.Tensor:
    v = torch.zeros((n_in, k), dtype=torch.float64)
    for i in range(n_in):
        for t in range(k):
            if transposed:
                o = i * s - p + t * d
                ok = 0 <= o < n_out
            else:
                num = i + p - t * d
                ok = (num % s == 0) and 0 <= num // s < n_out
            if ok:
                v[i, t] = 1.0
    return v


def enumerate_counts(mod: nn.Module, x: torch.Tensor, out_hw: Tuple[int, int],
                     flip: bool = False) -> Tuple[int, int]:
    # (weight-slot count, nonzero-synapse count), no convolution
    tr = isinstance(mod, nn.ConvTranspose2d)
    kh, kw = _pair(mod.kernel_size)
    sh, sw = _pair(mod.stride)
    dh, dw = _pair(mod.dilation)
    ph, pw = _pads(mod)
    xd = x.detach().to("cpu", torch.float64)
    if xd.dim() == 3:
        xd = xd.unsqueeze(0)
    vh = _taps(int(xd.shape[-2]), int(out_hw[0]), kh, sh, ph, dh, tr)
    vw = _taps(int(xd.shape[-1]), int(out_hw[1]), kw, sw, pw, dw, tr)
    S = torch.einsum("bcij,ik,jl->ckl", xd, vh, vw)  # (C_in, kH, kW)
    w = mod.weight.detach().to("cpu")
    if flip:
        w = w.flip(-1, -2)
    m = (w != 0).to(torch.float64)
    if tr:  # (C_in, C_out, kH, kW)
        c_out = int(w.shape[1])
        nz = (m * S[:, None]).sum()
    else:  # (C_out, C_in, kH, kW)
        c_out = int(w.shape[0])
        nz = (m * S[None]).sum()
    return int(round(float(S.sum()) * c_out)), int(round(float(nz)))


# parts 1-2: geometry and controls
GEOMETRIES = [
    # name, ctor, input (C, H, W), borderless (exact must equal avg fan-out)
    ("conv1x1_3to1", lambda: nn.Conv2d(3, 1, 1, padding="same", bias=False), (3, 180, 180), True),
    ("conv3x3_same_1to1", lambda: nn.Conv2d(1, 1, 3, padding="same", bias=False), (1, 180, 180), False),
    ("conv3x3_same_1to3", lambda: nn.Conv2d(1, 3, 3, padding="same", bias=False), (1, 180, 180), False),
    ("conv3x3_same_6to6", lambda: nn.Conv2d(6, 6, 3, padding="same", bias=False), (6, 60, 60), False),
    ("conv3x3_s3_p0_1to6", lambda: nn.Conv2d(1, 6, 3, stride=3, bias=False), (1, 180, 180), True),
    ("convT3x3_s3_p0_6to1", lambda: nn.ConvTranspose2d(6, 1, 3, stride=3, bias=False), (6, 60, 60), True),
    ("conv71_same_1to1", lambda: nn.Conv2d(1, 1, 71, padding="same", bias=False), (1, 180, 180), False),
    ("convT71_s3_p34_6to1", lambda: nn.ConvTranspose2d(6, 1, 71, stride=3, padding=34, bias=False),
     (6, 60, 60), False),
    ("conv5_s2_p1_d2_2to3", lambda: nn.Conv2d(2, 3, 5, stride=2, padding=1, dilation=2, bias=False),
     (2, 23, 19), False),
    ("convT4_s2_p1_op1_2to3", lambda: nn.ConvTranspose2d(2, 3, 4, stride=2, padding=1, output_padding=1,
                                                          bias=False), (2, 17, 13), False),
]


@torch.no_grad()
def geometry_part(seed: int) -> Dict:
    g = torch.Generator().manual_seed(seed)
    rows, flip_moved = [], 0
    for name, ctor, shp, borderless in GEOMETRIES:
        torch.manual_seed(seed)
        mod = ctor().eval()
        mod.weight.mul_((torch.rand(mod.weight.shape, generator=g) < 0.5).to(mod.weight.dtype))
        c = OpCounter(enabled=True, count_binary_unmatched=True)
        c.new_forward()
        ref_ones = ref_nz = flip_nz = 0
        conv2d_ref = 0
        nz_elems = 0
        for call in range(2):
            x = (torch.rand((1,) + shp, generator=g) < (0.05 if call == 0 else 0.3)).float()
            y = mod(x)
            c.note_synapse(name, mod, x, y)
            o, n = enumerate_counts(mod, x, tuple(y.shape[-2:]))
            ref_ones += o; ref_nz += n
            flip_nz += enumerate_counts(mod, x, tuple(y.shape[-2:]), flip=True)[1]
            nz_elems += int((x != 0).sum())
            if isinstance(mod, nn.Conv2d):
                conv2d_ref += int(round(float(exact_conv2d_sops(mod, x))))
        d = c.report()["synapse_layers"][name]
        fan = float(d["fanout_avg_from_weight_shape"])
        avg = int(round(nz_elems * fan))
        r = {
            "layer": name, "module_type": type(mod).__name__, "borderless": borderless,
            "counted_calls": d["binary_unmatched_calls_counted_exactly"],
            "unavailable_calls": d["binary_unmatched_calls_exact_unavailable"],
            "ones_counter": d[ONES_K], "ones_enumeration": ref_ones,
            "nzw_counter": d[NZW_K], "nzw_enumeration": ref_nz, "nzw_enumeration_flipped_mask": flip_nz,
            "avg_fanout_count": avg,
            "conv2d_exact_sops_reference": conv2d_ref if isinstance(mod, nn.Conv2d) else None,
        }
        r["ones_equal"] = r["ones_counter"] == ref_ones
        r["nzw_equal"] = r["nzw_counter"] == ref_nz
        r["conv2d_reference_equal"] = (True if r["conv2d_exact_sops_reference"] is None
                                       else r["conv2d_exact_sops_reference"] == r["ones_counter"])
        # avg fan-out matches exact only when nothing is clipped at a border
        r["border_control_ok"] = (avg == ref_ones) if borderless else (avg != ref_ones)
        r["nzw_not_above_ones"] = r["nzw_counter"] <= r["ones_counter"]
        flip_moved += int(flip_nz != ref_nz)
        r["ok"] = bool(r["ones_equal"] and r["nzw_equal"] and r["conv2d_reference_equal"]
                       and r["border_control_ok"] and r["nzw_not_above_ones"]
                       and r["counted_calls"] == 2 and r["unavailable_calls"] == 0)
        rows.append(r)
    ok = all(r["ok"] for r in rows) and flip_moved > 0
    return {"rows": rows, "layers_where_a_flipped_mask_changes_the_count": flip_moved,
            "verdict": "PASS" if ok else "FAIL"}


# parts 3-4: totals, the matched path, flag off
def _leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, p + "/" + str(i))
    else:
        yield p, x


@torch.no_grad()
def totals_part(seed: int) -> Dict:
    g = torch.Generator().manual_seed(seed + 1)
    torch.manual_seed(seed)
    a = nn.Conv2d(1, 2, 3, padding="same", bias=False).eval()
    b = nn.Conv2d(1, 2, 3, padding="same", bias=False).eval()
    m = nn.Conv2d(1, 2, 3, padding="same", bias=False).eval()
    xa = [(torch.rand((1, 1, 20, 20), generator=g) < 0.2).float() for _ in range(2)]
    xb_bin = (torch.rand((1, 1, 20, 20), generator=g) < 0.2).float()
    xb_real = torch.rand((1, 1, 20, 20), generator=g)
    xm = (torch.rand((1, 1, 20, 20), generator=g) < 0.2).float()

    def feed(counter: OpCounter) -> Dict:
        # two forwards so the per-inference divisor is 2
        counter.new_forward()
        counter.new_forward()
        for x in xa:
            counter.note_synapse("a", a, x, a(x))
        counter.note_synapse("b", b, xb_bin, b(xb_bin))
        counter.note_synapse("b", b, xb_real, b(xb_real))
        counter.note_spikes("m_src", "m_src", xm, "module_output", "per_step")
        counter.note_synapse("m", m, xm, m(xm))
        return counter.report()

    on = feed(OpCounter(enabled=True, count_binary_unmatched=True))
    off = feed(OpCounter(enabled=True))
    t = on["totals"]
    s = on["synapse_layers"]
    a_ref = sum(enumerate_counts(a, x, (20, 20))[0] for x in xa)
    checks = {
        "a_summed_alone": t["binary_unmatched_layers_in_total"] == ["a"],
        "a_total_equals_enumeration": t[ONES_K] == a_ref and s["a"][ONES_K] == a_ref,
        "b_listed_as_excluded": t["binary_unmatched_layers_excluded_for_nonbinary_calls"] == ["b"],
        "b_counted_its_binary_call_only": s["b"]["binary_unmatched_calls_counted_exactly"] == 1,
        "m_on_existing_exact_path": s["m"]["input_was_spikes"] and s["m"]["sops_exact_ones_kernel"] > 0,
        "m_not_in_new_keys": s["m"][ONES_K] == 0 and s["m"]["binary_unmatched_calls_counted_exactly"] == 0,
        "per_inference_is_count_over_forward_calls": (
            on["forward_calls"] == 2 and t[ONES_K] > 0
            and t[ONES_K + "_per_inference"] == float(t[ONES_K]) / 2.0
            and t[NZW_K + "_per_inference"] == float(t[NZW_K]) / 2.0
            and s["a"][ONES_K + "_per_inference"] == float(s["a"][ONES_K]) / 2.0),
    }
    # flag off: no new keys, every shared leaf equal
    on_l, off_l = dict(_leaves(on)), dict(_leaves(off))
    extra = sorted(set(on_l) - set(off_l))
    missing = sorted(set(off_l) - set(on_l))
    differing = sorted(k for k in off_l if k in on_l and on_l[k] != off_l[k])

    def _allowed(k: str) -> bool:
        parts = k.strip("/").split("/")
        if parts[0] == "synapse_layers" and len(parts) >= 3:
            return parts[2] in NEW_LAYER_KEYS
        if parts[0] == "totals" and len(parts) >= 2:
            return parts[1] in NEW_TOTAL_KEYS
        return False

    checks["flag_off_emits_no_new_key"] = not any(_allowed(k) for k in off_l)
    checks["flag_on_adds_only_named_keys"] = all(_allowed(k) for k in extra) and len(extra) > 0
    checks["flag_on_removes_no_key"] = not missing
    checks["shared_leaves_equal"] = not differing
    return {"checks": checks, "leaves_off": len(off_l), "leaves_on": len(on_l),
            "added_leaves": len(extra), "differing_leaves": differing[:10],
            "verdict": "PASS" if all(checks.values()) else "FAIL"}


# part 5: the composed net at T_sub = 1
@torch.no_grad()
def composed_part(seed: int, grid: int, n: int) -> Dict:
    from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig
    from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain
    from mvbasnn.experiments.spike_op_identity_check import build_smoke_net, smoke_stimulus, LAYER_ATTR
    cfg1 = dc.replace(SpikingLoopConfig(), lif_n_steps=1)
    tried = []
    for gain in (1.0, 2.0, 4.0, 8.0):
        net = build_smoke_net(seed=seed)
        for L in ("y0", "y1", "y2"):
            setattr(getattr(net.sidecar, LAYER_ATTR[L]), "neuron", LIFNeuronGain(cfg1, current_gain=gain))
        net = net.eval()
        xs = [smoke_stimulus(seed=seed + 2000 + i, grid=grid) for i in range(n)]
        base = [net(x) for x in xs]
        base = [(q.detach().clone(), int(info["steps"])) for q, info in base]

        indep: Dict[str, Dict[str, int]] = {}
        handles = []
        for path, mod in net.named_modules():
            if path.startswith("sidecar") and isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                def h(m, args, out, path=path):
                    x = args[0]
                    y = out[0] if isinstance(out, (tuple, list)) else out
                    xc = x.detach()
                    if bool(((xc != 0) & (xc != 1)).any()) or not bool((xc != 0).any()):
                        return
                    o, z = enumerate_counts(m, xc, tuple(y.shape[-2:]))
                    e = indep.setdefault(path, {"calls": 0, "ones": 0, "nzw": 0})
                    e["calls"] += 1; e["ones"] += o; e["nzw"] += z
                handles.append(mod.register_forward_hook(h))
        with SpikeOpProbe(net, enabled=True, count_binary_unmatched=True) as p:
            inst = [net(x) for x in xs]
            rep = p.report()
        for hd in handles:
            hd.remove()
        same_q = all(torch.equal(bq, q) for (bq, _s), (q, _i) in zip(base, inst))
        same_steps = all(bs == int(i["steps"]) for (_q, bs), (_qq, i) in zip(base, inst))
        rows = {}
        for path, e in sorted(indep.items()):
            d = rep["synapse_layers"].get(path, {})
            if d.get("spike_driven_calls", 0) > 0:
                continue  # identity-matched calls take the other path
            rows[path] = {"module_type": d.get("module_type"),
                          "calls_counter": d.get("binary_unmatched_calls_counted_exactly"),
                          "calls_enumeration": e["calls"],
                          "ones_counter": d.get(ONES_K), "ones_enumeration": e["ones"],
                          "nzw_counter": d.get(NZW_K), "nzw_enumeration": e["nzw"]}
            rows[path]["equal"] = (rows[path]["calls_counter"] == e["calls"]
                                   and rows[path]["ones_counter"] == e["ones"]
                                   and rows[path]["nzw_counter"] == e["nzw"])
        types = sorted({r["module_type"] for r in rows.values()})
        tried.append({"gain": gain, "layers_exercised": len(rows), "module_types": types})
        if len(rows) >= 3:
            ok = same_q and same_steps and all(r["equal"] for r in rows.values())
            return {"gain": gain, "t_sub": 1, "n_stimuli": n, "q_torch_equal": same_q,
                    "steps_equal": same_steps, "layers": rows, "module_types_exercised": types,
                    "totals": {k: rep["totals"][k] for k in sorted(NEW_TOTAL_KEYS)},
                    "attempts": tried, "verdict": "PASS" if ok else "FAIL"}
    return {"attempts": tried, "verdict": "FAIL"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=36)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--json", default=None, help="write the result json here")
    a = ap.parse_args(argv)
    out = {"torch_version": torch.__version__,
           "1_2_geometry_and_controls": geometry_part(a.seed),
           "3_4_totals_and_flag_off": totals_part(a.seed),
           "5_composed_net_t_sub_1": composed_part(a.seed, a.grid, a.n)}
    parts = [k for k in out if k[0].isdigit()]
    out["verdict"] = "PASS" if all(out[k]["verdict"] == "PASS" for k in parts) else "FAIL"
    for k in parts:
        print("%-28s %s" % (k, out[k]["verdict"]), flush=True)
    for r in out["1_2_geometry_and_controls"]["rows"]:
        print("    %-24s ones %d/%d  nzw %d/%d  avg-fanout %d  ok=%s" % (
            r["layer"], r["ones_counter"], r["ones_enumeration"], r["nzw_counter"],
            r["nzw_enumeration"], r["avg_fanout_count"], r["ok"]), flush=True)
    c5 = out["5_composed_net_t_sub_1"]
    for path, r in (c5.get("layers") or {}).items():
        print("    %-34s calls %s/%s ones %s/%s nzw %s/%s" % (
            path, r["calls_counter"], r["calls_enumeration"], r["ones_counter"], r["ones_enumeration"],
            r["nzw_counter"], r["nzw_enumeration"]), flush=True)
    print("overall %s" % out["verdict"], flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=2)
        print("wrote %s" % a.json, flush=True)
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
