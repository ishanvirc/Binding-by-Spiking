# side-car VIP/SOM/Pyr loop (Mollard 2026), gates precomputed, stimulus drive injected
# same body as Stage1RateRNN.forward, parity.py checks it
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from mvbasnn.rate_loop.model import Stage1RateRNN


class SideCarLoop(nn.Module):

    def __init__(self, input_layer: nn.Module, hidden1: nn.Module, hidden2: nn.Module,
                 output_layer: nn.Module, channels, grid: int, scales, t_max: int,
                 min_iters: int = 6):
        super().__init__()
        self.input_layer = input_layer
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.output_layer = output_layer
        self.channels = tuple(channels)
        self.grid = int(grid)
        self.scales = tuple(scales)
        self.t_max = int(t_max)
        self.min_iters = int(min_iters)
        # None: adaptive settle (norm halt or t_max). int K: exactly K steps, norm halt off (fixed-compute control)
        self.fixed_iters = None
        # diagnostics only. stateless_*: regenerate horiz each step (2-pass, horiz=0 first) instead of carrying it; horiz_off: horiz=0
        self.stateless_y1 = False
        self.stateless_y2 = False
        self.horiz_off = False

    @staticmethod
    def _assert_carry_free_neuron(layer: nn.Module, name: str) -> None:
        # layer is called twice per step
        neuron = getattr(layer, "neuron", None)
        for attr in ("mem", "rate", "_agc_ema_state"):
            if getattr(neuron, attr, None) is not None:
                raise RuntimeError(
                    "%s carries .%s across calls, can't regenerate" % (name, attr))

    @classmethod
    def from_stage1(cls, net: Stage1RateRNN) -> "SideCarLoop":
        # shares the stage-1 layers, so parity is exact
        return cls(net.input_layer, net.hidden1, net.hidden2, net.output_layer,
                   net.channels, net.grid, net.scales, net.t_max, net.min_iters)

    def forward(self, gates: Dict[int, torch.Tensor], stimulus_drive: torch.Tensor,
                record: bool = False, conv_penalty: bool = False, conv_window: int = 5,
                cell: "nn.Module" = None, cell_locus: str = "input_seam", y1_seed: torch.Tensor = None,
                competition: "nn.Module" = None,
                init_y0: torch.Tensor = None, init_y1: torch.Tensor = None, init_y2: torch.Tensor = None):
        # stimulus_drive (B,c0,g,g): rgb in stage-1, MS-ResNet rates in 2A
        # L_conv = mean ||dY1||^2 over last conv_window steps
        b = stimulus_drive.shape[0]
        dev = stimulus_drive.device
        g = self.grid
        c0, c1, c2 = self.channels
        # init_y*: None -> zeros. pass a settled state to continue from it (move the cue, does the old binding hold)
        y0 = torch.zeros(b, c0, g, g, device=dev) if init_y0 is None else init_y0.detach().to(dev)
        y1 = torch.zeros(b, c1, g, g, device=dev) if init_y1 is None else init_y1.detach().to(dev)
        y2 = torch.zeros(b, c2, g // 3, g // 3, device=dev) if init_y2 is None else init_y2.detach().to(dev)
        i = 0
        norm = float("inf")
        flag = True  # force >= min_iters
        fixed = self.fixed_iters
        norms: List[float] = []
        traj = []
        conv_terms: List[torch.Tensor] = []  # differentiable ||dY1||^2, only if conv_penalty
        while ((fixed is None) and ((i < self.t_max and norm > 0.0) or flag)) or ((fixed is not None) and (i < fixed)):
            prev_y1 = y1
            # g_a: input_seam old Y1 (phi saturates it), ff2_drive Y1(t-1), apical_fb FB^1(Y2(t-1))
            use_input_seam = (cell is not None and cell_locus == "input_seam")
            use_ff2 = (cell is not None and cell_locus == "ff2_drive")
            use_apical_fb = (cell is not None and cell_locus == "apical_fb")
            drive_t = cell(stimulus_drive, y1) if use_input_seam else stimulus_drive
            y0, _, _ = self.input_layer(y1, drive_t)  # old Y1
            if use_ff2:
                y1_new, _, _ = self.hidden1(gates[self.scales[0]], lower_ymod=y0, upper_y=y2,
                                            horiz=prev_y1, cell=cell, cell_apical=prev_y1, y_seed=y1_seed,
                                            competition=competition)  # competition is hidden1 only
            elif use_apical_fb:
                fb_ap = self.hidden1.fb(y2) if self.hidden1.has_feedback else torch.zeros_like(y0[:, :1])
                y1_new, _, _ = self.hidden1(gates[self.scales[0]], lower_ymod=y0, upper_y=y2,
                                            horiz=prev_y1, cell=cell, cell_apical=fb_ap, y_seed=y1_seed,
                                            competition=competition)
            else:
                if self.stateless_y1:
                    self._assert_carry_free_neuron(self.hidden1, "hidden1")
                    y1_ff, _, _ = self.hidden1(gates[self.scales[0]], lower_ymod=y0,
                                               upper_y=y2, horiz=torch.zeros_like(prev_y1),
                                               y_seed=y1_seed, competition=competition)
                    horiz_in = y1_ff
                elif self.horiz_off:
                    horiz_in = torch.zeros_like(prev_y1)
                else:
                    horiz_in = prev_y1
                y1_new, _, _ = self.hidden1(gates[self.scales[0]], lower_ymod=y0,
                                            upper_y=y2, horiz=horiz_in, y_seed=y1_seed,
                                            competition=competition)
            if self.stateless_y2:
                self._assert_carry_free_neuron(self.hidden2, "hidden2")
                y2_ff, _, _ = self.hidden2(gates[self.scales[1]], lower_ymod=y1_new,
                                           upper_y=None, horiz=torch.zeros_like(y2))
                y2, _, _ = self.hidden2(gates[self.scales[1]], lower_ymod=y1_new,
                                        upper_y=None, horiz=y2_ff)  # regenerated, not carried
            else:
                y2, _, _ = self.hidden2(gates[self.scales[1]], lower_ymod=y1_new,
                                        upper_y=None, horiz=y2)  # no competition in hidden2
            y1 = y1_new
            norm = float((y1 - prev_y1).norm().item())
            norms.append(norm)
            if conv_penalty:
                conv_terms.append(((y1 - prev_y1) ** 2).sum())
            if record:
                traj.append((y0.detach().clone(), y1.detach().clone(), y2.detach().clone()))
            i += 1
            if i == self.min_iters:
                flag = False
        q = self.output_layer([y0, y1, y2])
        info = {"steps": i, "converged": norm == 0.0, "conv_norms": norms, "Y": (y0, y1, y2)}
        if record:
            info["traj"] = traj
        if conv_penalty:
            kk = min(int(conv_window), len(conv_terms))
            info["L_conv"] = (torch.stack(conv_terms[-kk:]).mean() if conv_terms
                              else (stimulus_drive.sum() * 0.0))  # graph-connected zero
        return q, info
