# -*- coding: utf-8 -*-
# spikes per locus, sops per conv, via forward hooks. off by default
# spike-driven = input is the exact tensor a locus emitted, and 0/1
from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as _snn
    _LEAKY_TYPES: tuple = (_snn.Leaky,)
except Exception:  # pragma: no cover
    _snn = None
    _LEAKY_TYPES = ()


# on-device float64 (exact ints), synced once in report()
_Acc = Dict[str, torch.Tensor]


def _acc(d: _Acc, key: str, val: torch.Tensor) -> None:
    cur = d.get(key)
    d[key] = val.to(torch.float64) if cur is None else cur + val.to(torch.float64)


def _get(d: _Acc, key: str) -> float:
    t = d.get(key)
    return 0.0 if t is None else float(t.item())


def _geti(d: _Acc, key: str) -> int:
    return int(round(_get(d, key)))


@dataclass
class LocusRecord:
    name: str
    module_path: str
    capture: str  # module_output | spike_train_attr | module_input
    t_layout: str  # leading_T (T,B,...) | per_step (B,...)
    slots: int = 0  # sum of numel over events
    events: int = 0
    n_neurons: Optional[int] = None  # per sample
    t_per_event: Optional[int] = None
    batch: Optional[int] = None
    shapes: List[Tuple[int, ...]] = field(default_factory=list)
    acc: _Acc = field(default_factory=dict)  # spikes, nonbinary
    drives: _Acc = field(default_factory=dict)  # synapse path -> exact sops attributed
    identical_steps_seen: bool = False  # a leading_T train whose steps were all equal
    identical_steps_nonzero: bool = False

    def as_dict(self) -> Dict:
        divisor = self.slots
        spikes = _geti(self.acc, "spikes")
        drives = {k: int(round(float(v.item()))) for k, v in sorted(self.drives.items())}
        return {
            "module_path": self.module_path,
            "capture": self.capture,
            "t_layout": self.t_layout,
            "spikes": spikes,
            "n_neurons_per_sample": self.n_neurons,
            "t_per_event": self.t_per_event,
            "batch": self.batch,
            "events": int(self.events),
            "divisor_neurons_x_T_x_batch_x_events": int(divisor),
            "divisor_matches_shape_product": bool(
                self.n_neurons is not None and self.t_per_event is not None and self.batch is not None
                and divisor == self.n_neurons * self.t_per_event * self.batch * self.events),
            "rate_spikes_per_neuron_per_step": (float(spikes) / float(divisor)) if divisor else None,
            "nonbinary_elements": _geti(self.acc, "nonbinary"),
            # repeated-step trains, see note_spikes
            "all_steps_identical": bool(self.identical_steps_seen),
            "all_steps_identical_and_nonzero": bool(self.identical_steps_nonzero),
            "observed_shapes": [list(x) for x in self.shapes],
            "drives_synapses_sops_exact": drives,
            "sops_exact_total": int(sum(drives.values())),
        }


@dataclass
class SynapseRecord:
    name: str
    module_type: str
    weight_shape: Tuple[int, ...]
    stride: object
    padding: object
    dilation: object
    groups: int
    fanout_avg: Optional[float] = None  # macs / in_numel, from the weight shape
    calls: int = 0
    in_numel: int = 0
    out_numel: int = 0
    macs: int = 0  # dense, over all calls
    spike_driven_calls: int = 0
    acc: _Acc = field(default_factory=dict)  # in_spikes, sops_exact, sops_fanout, nonbinary, nonzero, unmatched_binary
    attributed_to: _Acc = field(default_factory=dict)
    derivation_valid: bool = True  # False if groups != 1, fan-out formula unchecked there
    binary_unmatched_on: bool = False  # count_binary_unmatched; False emits none of the keys below
    binary_unmatched_calls: int = 0
    binary_unmatched_unavailable: int = 0         # binary unmatched calls the construction doesn't cover

    def as_dict(self) -> Dict:
        def _fmt(v):
            return list(v) if isinstance(v, (tuple, list)) else v
        d = {
            "module_type": self.module_type,
            "weight_shape": list(self.weight_shape),
            "stride": _fmt(self.stride),
            "padding": _fmt(self.padding),
            "dilation": _fmt(self.dilation),
            "groups": int(self.groups),
            "fanout_avg_from_weight_shape": self.fanout_avg,
            "calls": int(self.calls),
            "input_elements_total": int(self.in_numel),
            "output_elements_total": int(self.out_numel),
            "macs_dense": int(self.macs),
            "input_was_spikes": bool(self.spike_driven_calls > 0),
            "spike_driven_calls": int(self.spike_driven_calls),
            "input_spikes": _geti(self.acc, "in_spikes"),
            "sops_exact_ones_kernel": _geti(self.acc, "sops_exact"),
            "sops_from_avg_fanout": _get(self.acc, "sops_fanout"),
            "input_nonbinary_elements": _geti(self.acc, "nonbinary"),
            "input_nonzero_elements": _geti(self.acc, "nonzero"),
            "binary_nonzero_calls_matched_to_no_locus": _geti(self.acc, "unmatched_binary"),
            "attributed_to_locus": {k: int(round(float(v.item())))
                                    for k, v in sorted(self.attributed_to.items())},
            "fanout_derivation_valid": bool(self.derivation_valid),
        }
        if self.binary_unmatched_on:
            d["binary_unmatched_calls_counted_exactly"] = int(self.binary_unmatched_calls)
            d["binary_unmatched_calls_exact_unavailable"] = int(self.binary_unmatched_unavailable)
            d["sops_exact_ones_kernel_binary_unmatched"] = _geti(self.acc, "sops_ones_binary_unmatched")
            d["sops_exact_nonzero_weights_binary_unmatched"] = _geti(self.acc, "sops_nzw_binary_unmatched")
            d["input_binary_on_every_call"] = bool(d["input_nonbinary_elements"] == 0)
        return d


def conv_macs_and_fanout(mod: nn.Module, in_numel: int, out_numel: int) -> Tuple[int, Optional[float], bool]:
    # (macs, fanout_avg, derivation_valid). the formula is unchecked for grouped convs
    w = mod.weight
    groups = int(getattr(mod, "groups", 1))
    valid = (groups == 1)
    if isinstance(mod, nn.ConvTranspose2d):
        per_in = int(w.shape[1]) * int(w.shape[2]) * int(w.shape[3])  # (C_out/g) * kH * kW
        macs = int(in_numel) * per_in
    else:
        per_out = int(w.shape[1]) * int(w.shape[2]) * int(w.shape[3])  # (C_in/g) * kH * kW
        macs = int(out_numel) * per_out
    fan = (float(macs) / float(in_numel)) if in_numel else None
    return macs, fan, valid


def exact_conv2d_sops(mod: nn.Conv2d, x: torch.Tensor) -> Optional[torch.Tensor]:
    # all-ones kernel with the layer's geometry = spikes per receptive field, padded border
    # included, times C_out. None for grouped / non-conv2d
    if not isinstance(mod, nn.Conv2d) or int(getattr(mod, "groups", 1)) != 1:
        return None
    w = mod.weight
    ones = torch.ones((1, int(w.shape[1]), int(w.shape[2]), int(w.shape[3])),
                      dtype=x.dtype, device=x.device)
    hits = F.conv2d(x, ones, bias=None, stride=mod.stride, padding=mod.padding,
                    dilation=mod.dilation, groups=1)
    return hits.sum(dtype=torch.float64) * float(w.shape[0])


def _hits(mod: nn.Module, x: torch.Tensor, kernel: torch.Tensor,
          out_hw: Optional[Tuple[int, int]]) -> Optional[torch.Tensor]:
    # the layer's geometry applied to x with kernel as the weight. fp32, autocast off, rounded per
    # element to undo inexact conv algorithms (fft, low precision). None if the output isn't out_hw
    xf = x.to(torch.float32)
    with torch.autocast(device_type=xf.device.type, enabled=False):
        if isinstance(mod, nn.ConvTranspose2d):
            h = F.conv_transpose2d(xf, kernel, bias=None, stride=mod.stride, padding=mod.padding,
                                   output_padding=mod.output_padding, groups=1,
                                   dilation=mod.dilation)
        else:
            h = F.conv2d(xf, kernel, bias=None, stride=mod.stride, padding=mod.padding,
                         dilation=mod.dilation, groups=1)
    if out_hw is not None and tuple(int(v) for v in h.shape[-2:]) != tuple(int(v) for v in out_hw):
        return None
    return h.round()


def _binary_geometry_supported(mod: nn.Module) -> bool:
    return (isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d))
            and int(getattr(mod, "groups", 1)) == 1
            and str(getattr(mod, "padding_mode", "zeros")) == "zeros")


def exact_convtranspose2d_sops(mod: nn.ConvTranspose2d, x: torch.Tensor,
                               out_hw: Optional[Tuple[int, int]] = None) -> Optional[torch.Tensor]:
    # transposed twin of exact_conv2d_sops: all-ones (C_in, 1, kH, kW) kernel, times C_out
    if not isinstance(mod, nn.ConvTranspose2d) or not _binary_geometry_supported(mod):
        return None
    w = mod.weight
    ones = torch.ones((int(w.shape[0]), 1, int(w.shape[2]), int(w.shape[3])),
                      dtype=torch.float32, device=x.device)
    h = _hits(mod, x, ones, out_hw)
    return None if h is None else h.sum(dtype=torch.float64) * float(w.shape[1])


def exact_binary_input_sops(mod: nn.Module, x: torch.Tensor, out_hw: Optional[Tuple[int, int]] = None
                            ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    # (weight-slot count, nonzero-synapse count) for a 0/1 input, both 0-dim float64, or None.
    # the second uses (w != 0) as the kernel with no C_out factor, the mask already spans C_out
    if not _binary_geometry_supported(mod):
        return None
    w = mod.weight
    mask = (w.detach() != 0).to(device=x.device, dtype=torch.float32)
    if isinstance(mod, nn.ConvTranspose2d):
        ones_t = exact_convtranspose2d_sops(mod, x, out_hw)
    else:
        ones = torch.ones((1, int(w.shape[1]), int(w.shape[2]), int(w.shape[3])),
                          dtype=torch.float32, device=x.device)
        h = _hits(mod, x, ones, out_hw)
        ones_t = None if h is None else h.sum(dtype=torch.float64) * float(w.shape[0])
    if ones_t is None:
        return None
    hn = _hits(mod, x, mask, out_hw)
    if hn is None:
        return None
    return ones_t, hn.sum(dtype=torch.float64)


class OpCounter:

    def __init__(self, enabled: bool = False, count_binary_unmatched: bool = False):
        self.enabled = bool(enabled)
        self._ever_enabled = bool(enabled)
        # exact counts for 0/1 input that no locus emitted
        self.count_binary_unmatched = bool(count_binary_unmatched)
        self.loci: Dict[str, LocusRecord] = {}
        self.synapses: Dict[str, SynapseRecord] = {}
        self.forward_calls = 0
        self.outer_loop_steps = 0
        self.notes: List[str] = []
        # ptr -> (locus_name, shape, weakref); weak so a reused address can't pass as a live spike tensor
        self._spike_tensors: Dict[int, Tuple[str, Tuple[int, ...], object]] = {}

    def new_forward(self) -> None:
        self.forward_calls += 1
        self._spike_tensors.clear()

    def note_outer_step(self) -> None:
        self.outer_loop_steps += 1

    def _prune(self) -> None:
        dead = [p for p, (_n, _s, r) in self._spike_tensors.items() if r() is None]
        for p in dead:
            self._spike_tensors.pop(p, None)

    def note_spikes(self, name: str, module_path: str, x: torch.Tensor,
                    capture: str, t_layout: str) -> None:
        # leading_T: x is (T, B, ...), T the inner window. per_step: x is (B, ...), one outer step
        rec = self.loci.get(name)
        if rec is None:
            rec = LocusRecord(name=name, module_path=module_path, capture=capture, t_layout=t_layout)
            self.loci[name] = rec
        shp = tuple(int(v) for v in x.shape)
        if shp not in rec.shapes:
            rec.shapes.append(shp)
        if t_layout == "leading_T":
            # saturated, silent, or one step copied T times; can't tell which
            if shp[0] > 1:
                x0 = x[0]
                if all(bool(torch.equal(x[i], x0)) for i in range(1, shp[0])):
                    rec.identical_steps_seen = True
                    rec.identical_steps_nonzero = rec.identical_steps_nonzero or bool(x0.any())
                    kind = "nonzero (saturated, or one step repeated)" if bool(x0.any()) else "all zero (silent)"
                    msg = ("locus %s: all %d steps identical, %s; counted as is, spikes may be %dx inflated"
                           % (name, shp[0], kind, shp[0]))
                    if msg not in self.notes:
                        self.notes.append(msg)
            t_per_event = shp[0] if len(shp) >= 1 else 1
            batch = shp[1] if len(shp) >= 2 else 1
            neurons = 1
            for v in shp[2:]:
                neurons *= v
        else:
            t_per_event = 1
            batch = shp[0] if len(shp) >= 1 else 1
            neurons = 1
            for v in shp[1:]:
                neurons *= v
        if rec.n_neurons is None:
            rec.n_neurons, rec.t_per_event, rec.batch = neurons, t_per_event, batch
        elif (rec.n_neurons, rec.t_per_event, rec.batch) != (neurons, t_per_event, batch):
            msg = ("locus %s changed shape: %s -> %s" %
                   (name, (rec.n_neurons, rec.t_per_event, rec.batch), (neurons, t_per_event, batch)))
            if msg not in self.notes:
                self.notes.append(msg)
        xf = x.detach()
        _acc(rec.acc, "spikes", xf.sum(dtype=torch.float64))
        _acc(rec.acc, "nonbinary", ((xf != 0) & (xf != 1)).sum(dtype=torch.float64))
        rec.slots += int(xf.numel())
        rec.events += 1
        if xf.numel():
            self._prune()
            # ref x, not xf: xf dies on return and every sop reads 0
            self._spike_tensors[int(x.data_ptr())] = (name, shp, weakref.ref(x))

    def _lookup_spike_source(self, x: torch.Tensor) -> Optional[str]:
        # 0/1 check is the caller's
        ent = self._spike_tensors.get(int(x.data_ptr()))
        if ent is None:
            return None
        name, shp, ref = ent
        if ref() is None or tuple(int(v) for v in x.shape) != shp:
            return None
        return name

    def note_synapse(self, name: str, mod: nn.Module, x: torch.Tensor, y: torch.Tensor) -> None:
        rec = self.synapses.get(name)
        in_numel, out_numel = int(x.numel()), int(y.numel())
        macs, fan, valid = conv_macs_and_fanout(mod, in_numel, out_numel)
        if rec is None:
            rec = SynapseRecord(name=name, module_type=type(mod).__name__,
                                weight_shape=tuple(int(v) for v in mod.weight.shape),
                                stride=getattr(mod, "stride", ()), padding=getattr(mod, "padding", ()),
                                dilation=getattr(mod, "dilation", ()), groups=int(getattr(mod, "groups", 1)),
                                fanout_avg=fan, derivation_valid=valid,
                                binary_unmatched_on=self.count_binary_unmatched)
            self.synapses[name] = rec
        rec.calls += 1
        rec.in_numel += in_numel
        rec.out_numel += out_numel
        rec.macs += int(macs)
        xd = x.detach()
        nonbin_t = ((xd != 0) & (xd != 1)).sum(dtype=torch.float64)
        nonzero_t = (xd != 0).sum(dtype=torch.float64)
        _acc(rec.acc, "nonbinary", nonbin_t)
        _acc(rec.acc, "nonzero", nonzero_t)
        src = self._lookup_spike_source(x)  # storage identity, no host sync
        if src is None:
            # 0/1 but no locus: mask, saturated rate, or broken attribution
            _acc(rec.acc, "unmatched_binary",
                 ((nonbin_t == 0) & (nonzero_t > 0)).to(torch.float64))
            if self.count_binary_unmatched:
                self._note_binary_unmatched(rec, mod, xd, y, nonbin_t, nonzero_t)
            return  # rate-driven: dense macs only
        # rare, one sync is fine
        if float(nonbin_t.item()) != 0.0:
            note = "%s shares storage with locus %s but its input is not 0/1, not attributed" % (name, src)
            if note not in self.notes:
                self.notes.append(note)
            return
        spikes_t = xd.sum(dtype=torch.float64)
        exact = exact_conv2d_sops(mod, xd) if isinstance(mod, nn.Conv2d) else None
        rec.spike_driven_calls += 1
        _acc(rec.acc, "in_spikes", spikes_t)
        if fan is not None:
            _acc(rec.acc, "sops_fanout", spikes_t * float(fan))
        if exact is not None:
            _acc(rec.acc, "sops_exact", exact)
            _acc(rec.attributed_to, src, exact)
            lrec = self.loci.get(src)
            if lrec is not None:
                _acc(lrec.drives, name, exact)
        else:
            note = ("no exact sops for %s (%s, groups=%d), fan-out form only"
                    % (name, type(mod).__name__, int(getattr(mod, "groups", 1))))
            if note not in self.notes:
                self.notes.append(note)

    def _note_binary_unmatched(self, rec: SynapseRecord, mod: nn.Module, xd: torch.Tensor,
                               y: torch.Tensor, nonbin_t: torch.Tensor, nonzero_t: torch.Tensor) -> None:
        # host sync per call, hence off by default
        if not bool(((nonbin_t == 0) & (nonzero_t > 0)).item()):
            return
        counts = exact_binary_input_sops(mod, xd, tuple(int(v) for v in y.shape[-2:]))
        if counts is None:
            rec.binary_unmatched_unavailable += 1
            return
        ones_t, nzw_t = counts
        rec.binary_unmatched_calls += 1
        _acc(rec.acc, "sops_ones_binary_unmatched", ones_t)
        _acc(rec.acc, "sops_nzw_binary_unmatched", nzw_t)

    def report(self) -> Dict:
        if not self._ever_enabled:
            raise RuntimeError("report() on a counter that was never enabled")
        if int(self.forward_calls) == 0:
            # wiring bug
            raise RuntimeError("report() after zero forward passes")
        n = max(int(self.forward_calls), 1)
        loci = {k: v.as_dict() for k, v in sorted(self.loci.items())}
        syn = {k: v.as_dict() for k, v in sorted(self.synapses.items())}
        for d in loci.values():
            d["spikes_per_inference"] = float(d["spikes"]) / float(n)
        for d in syn.values():
            d["macs_dense_per_inference"] = float(d["macs_dense"]) / float(n)
            d["sops_exact_per_inference"] = float(d["sops_exact_ones_kernel"]) / float(n)
        total_spikes = sum(int(d["spikes"]) for d in loci.values())
        total_sops = sum(int(d["sops_exact_ones_kernel"]) for d in syn.values())
        spike_paths = {k for k, d in syn.items() if d["input_was_spikes"]}
        total_macs_rate = sum(int(d["macs_dense"]) for k, d in syn.items() if k not in spike_paths)
        total_macs_on_spike_layers = sum(int(d["macs_dense"]) for k, d in syn.items() if k in spike_paths)

        def _borderless(k: str) -> bool:
            d = syn[k]
            pad = d["padding"]
            pad = pad if isinstance(pad, list) else [pad]
            try:
                zero_pad = all(int(v) == 0 for v in pad)
            except (TypeError, ValueError):
                zero_pad = False                      # TODO string padding ('same'/'valid') isn't asserted
            return tuple(d["weight_shape"][2:]) == (1, 1) and zero_pad

        # 1x1 unpadded: exact == fan-out
        control = {
            "spike_driven_layers": sorted(spike_paths),
            "spike_driven_layers_with_nonbinary_input": sorted(
                k for k in spike_paths if syn[k]["input_nonbinary_elements"] > 0),
            "binary_nonzero_input_matched_to_no_locus": {
                k: int(d["binary_nonzero_calls_matched_to_no_locus"]) for k, d in syn.items()
                if d["binary_nonzero_calls_matched_to_no_locus"] > 0},
            "layers_never_fed_a_nonbinary_element": sorted(
                k for k, d in syn.items()
                if k not in spike_paths and d["input_nonbinary_elements"] == 0
                and d["input_nonzero_elements"] > 0),
            "loci_whose_spikes_reach_no_synapse": sorted(
                k for k, d in loci.items() if d["sops_exact_total"] == 0),
            "borderless_agree": sorted(
                k for k in spike_paths if _borderless(k)),
            "borderless_disagree": sorted(
                k for k in spike_paths if _borderless(k)
                and int(syn[k]["sops_exact_ones_kernel"]) != int(round(syn[k]["sops_from_avg_fanout"]))),
        }
        totals = {
            "spikes_all_loci": int(total_spikes),
            "spikes_all_loci_per_inference": float(total_spikes) / float(n),
            "sops_exact_spike_driven": int(total_sops),
            "sops_exact_spike_driven_per_inference": float(total_sops) / float(n),
            "macs_dense_on_rate_driven_layers": int(total_macs_rate),
            "macs_dense_on_rate_driven_layers_per_inference": float(total_macs_rate) / float(n),
            "macs_dense_on_layers_fed_by_spikes": int(total_macs_on_spike_layers),
        }
        if self.count_binary_unmatched:
            # only layers that were 0/1 on every call
            ones_k, nzw_k = "sops_exact_ones_kernel_binary_unmatched", "sops_exact_nonzero_weights_binary_unmatched"
            for d in syn.values():
                d[ones_k + "_per_inference"] = float(d[ones_k]) / float(n)
                d[nzw_k + "_per_inference"] = float(d[nzw_k]) / float(n)
            # listed only where a call was counted, a layer with none adds zero either way
            summed = sorted(k for k, d in syn.items() if d["input_binary_on_every_call"]
                            and int(d["binary_unmatched_calls_counted_exactly"]) > 0)
            t_ones = sum(int(syn[k][ones_k]) for k in summed)
            t_nzw = sum(int(syn[k][nzw_k]) for k in summed)
            totals[ones_k] = int(t_ones)
            totals[ones_k + "_per_inference"] = float(t_ones) / float(n)
            totals[nzw_k] = int(t_nzw)
            totals[nzw_k + "_per_inference"] = float(t_nzw) / float(n)
            totals["binary_unmatched_layers_in_total"] = summed
            totals["binary_unmatched_layers_excluded_for_nonbinary_calls"] = sorted(
                k for k, d in syn.items() if not d["input_binary_on_every_call"] and int(d[ones_k]) > 0)
            totals["binary_unmatched_layers_with_exact_unavailable"] = sorted(
                k for k, d in syn.items() if int(d["binary_unmatched_calls_exact_unavailable"]) > 0)
        return {
            "enabled": True,
            "forward_calls": int(self.forward_calls),
            "outer_loop_steps_total": int(self.outer_loop_steps),
            "outer_loop_steps_per_inference": float(self.outer_loop_steps) / float(n),
            "loci": loci,
            "synapse_layers": syn,
            "totals": totals,
            "positive_controls": control,
        }


# hooks only, no forward is patched
class SpikeOpProbe:

    def __init__(self, net: nn.Module, enabled: bool = False, count_binary_unmatched: bool = False):
        self.net = net
        self.counter = OpCounter(enabled=enabled, count_binary_unmatched=count_binary_unmatched)
        self.enabled = bool(enabled)
        self._handles: List = []
        self.discovery: Dict[str, List[str]] = {"spike_train_loci": [], "per_step_loci": [],
                                                "module_input_loci": [], "synapse_layers": [],
                                                "excluded_inner_lif": []}

    def _discover(self):
        named = dict(self.net.named_modules())
        # in-loop pyramidal lif, whole inner-window train
        train_loci = [(p, m) for p, m in named.items() if hasattr(m, "_last_spike_train")]
        # their inner snn.Leaky sees the same spikes again: exclude it or every in-loop spike doubles
        excluded = set()
        for p, m in train_loci:
            for cp, _cm in m.named_modules():
                if cp:
                    # root locus: bare child name, ".lif" matches nothing and double counts
                    excluded.add((p + "." + cp) if p else cp)
        step_loci = [(p, m) for p, m in named.items()
                     if _LEAKY_TYPES and isinstance(m, _LEAKY_TYPES) and p not in excluded]
        # the bridge's train has no emitting module, take it as conv_in's input
        input_loci = []
        for p, m in named.items():
            if hasattr(m, "bridge") and hasattr(m, "conv_in") and isinstance(m.conv_in, nn.Module):
                input_loci.append(((p + ".conv_in") if p else "conv_in",
                                   (p + ":input_bridge") if p else "input_bridge", m.conv_in))
        syn = [(p, m) for p, m in named.items()
               if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) and hasattr(m, "weight")]
        # the eval code drops info['steps']; input_layer runs once per outer step, so count its calls
        step_counter = None
        for p, m in named.items():
            if p.endswith("input_layer") and hasattr(m, "neuron") and hasattr(m, "li"):
                step_counter = (p, m)
                break
        self.discovery["spike_train_loci"] = [p for p, _ in train_loci]
        self.discovery["per_step_loci"] = [p for p, _ in step_loci]
        self.discovery["module_input_loci"] = [n for _p, n, _m in input_loci]
        self.discovery["synapse_layers"] = [p for p, _ in syn]
        self.discovery["excluded_inner_lif"] = sorted(
            excluded & {p for p, m in named.items() if _LEAKY_TYPES and isinstance(m, _LEAKY_TYPES)})
        # nested loci would count the same spikes twice
        locus_paths = [p for p, _ in train_loci] + [p for p, _ in step_loci]
        for i, a in enumerate(locus_paths):
            for b in locus_paths[i + 1:]:
                hi, lo = (a, b) if len(a) < len(b) else (b, a)
                if lo == hi or lo.startswith(hi + ".") or hi == "":
                    raise RuntimeError("loci %r and %r overlap" % (a, b))
        return train_loci, step_loci, input_loci, syn, step_counter

    def attach(self) -> "SpikeOpProbe":
        if not self.enabled:
            return self
        c = self.counter
        train_loci, step_loci, input_loci, syn, step_counter = self._discover()

        self._handles.append(self.net.register_forward_pre_hook(lambda _m, _a: c.new_forward()))
        if step_counter is not None:
            self._handles.append(step_counter[1].register_forward_pre_hook(
                lambda _m, _a: c.note_outer_step()))

        for path, mod in train_loci:
            def h_train(m, _a, _o, path=path):
                st = getattr(m, "_last_spike_train", None)
                if st is not None:
                    c.note_spikes(path, path, st, "spike_train_attr", "leading_T")
            self._handles.append(mod.register_forward_hook(h_train))

        for path, mod in step_loci:
            def h_step(_m, _a, out, path=path):
                spk = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(spk, torch.Tensor):
                    c.note_spikes(path, path, spk, "module_output", "per_step")
            self._handles.append(mod.register_forward_hook(h_step))

        input_locus_paths = {conv_path: locus for conv_path, locus, _m in input_loci}

        for path, mod in syn:
            locus_name = input_locus_paths.get(path)

            def h_syn(m, args, out, path=path, locus_name=locus_name):
                x = args[0] if args else None
                y = out[0] if isinstance(out, (tuple, list)) else out
                if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                    return
                if locus_name is not None:
                    c.note_spikes(locus_name, path, x, "module_input", "per_step")
                c.note_synapse(path, m, x, y)
            self._handles.append(mod.register_forward_hook(h_syn))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def report(self) -> Dict:
        rep = self.counter.report()
        rep["discovery"] = dict(self.discovery)
        return rep

    def readout_cross_check(self, sub_info: Dict, tol: float = 1e-6) -> Dict:
        # vs sub_info['firing_rate'], last pass only, so one forward
        # tol ~ float32 (theirs f32 mean, ours f64)
        key = next((k for k in self.counter.loci if k.endswith("readout_lif")), None)
        if key is None:
            return {"available": False, "reason": "no readout lif locus"}
        rec = self.counter.loci[key]
        if not rec.slots:
            return {"available": False, "reason": "readout locus saw no events"}
        mine = _get(rec.acc, "spikes") / float(rec.slots)
        theirs = sub_info.get("firing_rate")
        if theirs is None:
            return {"available": False, "reason": "no firing_rate in sub_info (log_sparsity off)"}
        return {"available": True, "locus": key, "counter_rate": mine,
                "substrate_reported_firing_rate": float(theirs),
                "abs_difference": abs(mine - float(theirs)),
                "agrees_within_tol": bool(abs(mine - float(theirs)) <= tol), "tol": float(tol),
                "forward_calls": int(self.counter.forward_calls)}

    def __enter__(self) -> "SpikeOpProbe":
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.detach()


def probe(net: nn.Module, enabled: bool = False, count_binary_unmatched: bool = False) -> SpikeOpProbe:
    return SpikeOpProbe(net, enabled=enabled, count_binary_unmatched=count_binary_unmatched)
