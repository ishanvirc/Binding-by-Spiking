# pyr activation for the loop: relu, or lif rate over t_sub steps (vip/som stay rates)
# U[n+1] = beta U[n] + I[n] - S[n] theta, defaults from Hu 2021
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as snn
    from snntorch import surrogate as _surrogate
    _HAVE_SNNTORCH = True
except Exception:  # pragma: no cover
    snn = None
    _surrogate = None
    _HAVE_SNNTORCH = False


@dataclass(frozen=True)
class SpikingLoopConfig:
    # separate from the frozen substrate's SubstrateConfig. reset by subtraction (Eshraghian 2023 app. A)

    lif_tau_mem: float = 0.25  # == snntorch beta
    lif_v_threshold: float = 0.5
    lif_reset: str = "subtract"  # rate-linear; the substrate uses "zero"
    lif_v_reset: float = 0.0  # only for reset="zero"
    lif_n_steps: int = 6  # t_sub, the inner rate window
    lif_surrogate: str = "atan"
    # substrate uses snntorch's default alpha (~2); here it's the grad width, so set it
    lif_surrogate_slope: float = 1.0  # Hu 2021 a = 1

    @property
    def coding_regime(self) -> str:
        return "rate-coded-spiking"

    @classmethod
    def from_resolved(cls, resolved: dict) -> "SpikingLoopConfig":
        # flat resolved-config dict; unknown keys ignored, missing ones keep the defaults
        return cls(
            lif_tau_mem=float(resolved.get("tau_m", cls.lif_tau_mem)),
            lif_v_threshold=float(resolved.get("vth", cls.lif_v_threshold)),
            lif_reset=str(resolved.get("reset", cls.lif_reset)),
            lif_v_reset=float(resolved.get("v_reset", cls.lif_v_reset)),
            lif_n_steps=int(resolved.get("nsteps", cls.lif_n_steps)),
            lif_surrogate=str(resolved.get("surrogate_grad", cls.lif_surrogate)),
            lif_surrogate_slope=float(resolved.get("surrogate_slope", cls.lif_surrogate_slope)),
        )


class LoopNeuron(nn.Module):

    coding_regime: str = "rate-abstraction"

    def forward(self, pre: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class RateReLUNeuron(LoopNeuron):
    # no params, buffers or rng, so old ckpts load unchanged

    coding_regime = "rate-abstraction"

    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        return F.relu(pre)


class LIFNeuron(LoopNeuron):
    # rate = spike count / t_sub, mem reset every outer step. grad only via atan surrogate, no bptt

    coding_regime = "rate-coded-spiking"

    def __init__(self, cfg: SpikingLoopConfig = SpikingLoopConfig()):
        super().__init__()
        if not _HAVE_SNNTORCH:  # pragma: no cover
            raise ImportError("LIFNeuron needs snntorch")
        self.cfg = cfg
        self.t_sub = int(cfg.lif_n_steps)
        if cfg.lif_surrogate != "atan":
            raise ValueError(f"lif_surrogate {cfg.lif_surrogate!r} not supported, use atan")
        spike_grad = _surrogate.atan(alpha=float(cfg.lif_surrogate_slope))
        self.lif = snn.Leaky(beta=float(cfg.lif_tau_mem), threshold=float(cfg.lif_v_threshold),
                             spike_grad=spike_grad, reset_mechanism=str(cfg.lif_reset),
                             init_hidden=False)
        self._last_spike_train: torch.Tensor | None = None  # diagnostics only, not a buffer

    def forward(self, pre: torch.Tensor) -> torch.Tensor:
        current = F.relu(pre)
        mem = torch.zeros_like(current)
        spikes = []
        for _ in range(self.t_sub):
            spk, mem = self.lif(current, mem)
            spikes.append(spk)
        spike_train = torch.stack(spikes, dim=0)
        self._last_spike_train = spike_train.detach()
        rate = spike_train.sum(dim=0) / float(self.t_sub)
        return rate


def make_loop_neuron(coding_regime: str = "rate-abstraction",
                     spiking_cfg: SpikingLoopConfig | None = None) -> LoopNeuron:
    # one per layer so each lif has its own membrane
    if coding_regime in ("rate-abstraction", "relu", None):
        return RateReLUNeuron()
    if coding_regime in ("rate-coded-spiking", "lif"):
        return LIFNeuron(spiking_cfg if spiking_cfg is not None else SpikingLoopConfig())
    raise ValueError(f"unknown coding_regime {coding_regime!r}")
