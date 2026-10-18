# spike <-> rate at the substrate seam. rate = #spikes / (#neurons * T_sub), encode is delta-sigma, no rng
# rates are quantized to 1/T_sub
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


def to_rate(spike_train: torch.Tensor, t_sub: int) -> torch.Tensor:
    # (T_sub, ...) 0/1 -> (...) rate
    if spike_train.shape[0] < t_sub:
        raise ValueError(f"spike_train has {spike_train.shape[0]} steps < t_sub={t_sub}")
    return spike_train[:t_sub].sum(dim=0) / float(t_sub)


def to_spike(rate: torch.Tensor, t_sub: int) -> torch.Tensor:
    # floor(r*T_sub) or +1 spikes, evenly spread; round trip within 1/T_sub
    r = rate.clamp(0.0, 1.0)
    acc = torch.zeros_like(r)
    spikes = []
    for _ in range(t_sub):
        acc = acc + r
        spk = (acc >= 1.0).to(r.dtype)
        acc = acc - spk  # carry the remainder
        spikes.append(spk)
    return torch.stack(spikes, dim=0)  # (T_sub, ...)


@dataclass
class SpikeRateBridge:
    t_sub: int = 6  # Hu 2021 T = 6

    @property
    def quantization_floor(self) -> float:
        return 1.0 / float(self.t_sub)

    def to_rate(self, spike_train: torch.Tensor) -> torch.Tensor:
        return to_rate(spike_train, self.t_sub)

    def to_spike(self, rate: torch.Tensor) -> torch.Tensor:
        return to_spike(rate, self.t_sub)

    @torch.no_grad()
    def roundtrip_error(self, rate: torch.Tensor) -> Dict[str, float]:
        rate = rate.clamp(0.0, 1.0)
        recon = self.to_rate(self.to_spike(rate))
        err = (recon - rate).abs()
        return {"max_abs_err": float(err.max().item()),
                "mean_abs_err": float(err.mean().item()),
                "quantization_floor": self.quantization_floor,
                "within_floor": bool(err.max().item() <= self.quantization_floor + 1e-6)}

    @torch.no_grad()
    def rate_margin_logger(self, rate_map: torch.Tensor, background: float = 0.0) -> Dict[str, float]:
        margin = (rate_map - background).clamp(min=0.0)
        active = margin > 0.0
        n_active = int(active.sum().item())
        if n_active == 0:
            return {"n_active": 0, "frac_below_floor": float("nan"),
                    "median_margin": float("nan"), "min_margin": float("nan"),
                    "quantization_floor": self.quantization_floor}
        am = margin[active]
        below = (am < self.quantization_floor).float().mean().item()
        return {"n_active": n_active,
                "frac_below_floor": float(below),
                "median_margin": float(am.median().item()),
                "min_margin": float(am.min().item()),
                "max_margin": float(am.max().item()),
                "quantization_floor": self.quantization_floor}
