# Q readout, one unit per pixel (Mollard eqs 12-13, ref repo OutputLayer)
# 1x1 skip from input + K=2*grid-1 masked skips from hidden layers
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class OutputLayer(nn.Module):

    def __init__(self, channels_per_layer: Sequence[int], grid: int, rf_size_list: Sequence[int]):
        super().__init__()
        self.grid = grid
        self.rf_size_list = list(rf_size_list)
        k = 2 * grid - 1  # ref: K_size = 2*grid_size - 1
        self.skip = nn.ModuleList()
        for l, c_in in enumerate(channels_per_layer):
            rf = self.rf_size_list[l]
            if l == 0:
                self.skip.append(nn.Conv2d(c_in, 1, kernel_size=1, stride=rf, padding="same", bias=False))
            elif l == 1:
                self.skip.append(nn.Conv2d(c_in, 1, kernel_size=k, stride=rf, padding="same", bias=False))
            else:  # upsample from the coarse tier
                pad = int(0.5 * (k - rf))
                self.skip.append(nn.ConvTranspose2d(c_in, 1, kernel_size=k, stride=rf, padding=pad, bias=False))
        # init as the ref initialize_feedforward_weights, one draw per (out,in):
        # l=0 U[0.001,0.002) at the 1x1 centre, l>=1 U[0,0.001) inside the centred rf window
        for l in range(len(self.skip)):
            w = torch.zeros_like(self.skip[l].weight)
            rf = self.rf_size_list[l]
            if l == 0:
                w[:, :, 0, 0] = 0.001 + 0.001 * torch.rand(w.shape[:2])
            else:
                lo = grid - (rf // 2) - 1
                hi = grid + (rf // 2)
                w[:, :, lo:hi, lo:hi] = (0.001 * torch.rand(w.shape[:2]))[:, :, None, None]
            self.skip[l].weight = nn.Parameter(w)
        # local-rf masks (1/50 in a window round the centre), l>=1. buffers, not a list: a list keeps
        # stale cpu tensors after .to(device) and the update dies on cuda. non-persistent, out of state_dict
        for l in range(1, len(channels_per_layer)):
            w = self.skip[l].weight
            m = torch.zeros_like(w)
            rf = self.rf_size_list[l]
            lo = grid - (rf // 2) - 1
            hi = grid + (rf // 2)
            m[:, :, lo:hi, lo:hi] = 1.0 / 50.0
            self.register_buffer(f"_skip_mask_{l}", m, persistent=False)

    def forward(self, pyramidal: Sequence[torch.Tensor]) -> torch.Tensor:
        q = self.skip[0](pyramidal[0])
        for l in range(1, len(pyramidal)):
            q = q + self.skip[l](pyramidal[l])
        return q

    @torch.no_grad()
    def select_action(self, q: torch.Tensor, epsilon: float = 0.0) -> int:
        # greedy with prob 1-eps, else boltzmann
        flat = q.flatten()
        if epsilon <= 0.0 or torch.rand(()).item() >= epsilon:
            return int(torch.argmax(flat).item())
        p = torch.softmax(flat - flat.max(), dim=0)
        return int(torch.multinomial(p, 1).item())

    def update_layer(self, q_selected: torch.Tensor, beta: float, delta: float) -> None:
        # upstream activity is the selected Q, so the trace is plain dQ_a/dW.
        from .model import _update_weight  # hack: circular, model imports OutputLayer

        _update_weight(self.skip[0], q_selected, None, beta, delta,
                       average=False, layer_type="output", grid=self.grid)
        for l in range(1, len(self.skip)):
            _update_weight(self.skip[l], q_selected, None, beta, delta, getattr(self, f"_skip_mask_{l}"),
                           rf=self.rf_size_list[l], average=True, layer_type="output", grid=self.grid)
