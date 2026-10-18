"""stage-2A net: MS-ResNet substrate (inner clock T_sub) -> frozen FF gates -> side-car loop (outer clock T_loop).
substrate runs once per stimulus, the loop runs on its rates. same (q, info) contract as Stage1RateRNN."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from mvbasnn.rate_loop.model import Stage1RateRNN, FFScaleSelect
from .ms_resnet import MSResNetFrontEnd
from .recurrent_loop import SideCarLoop


class Stage2ANet(nn.Module):
    def __init__(self, ff: FFScaleSelect, substrate: MSResNetFrontEnd, sidecar: SideCarLoop,
                 cell: nn.Module = None, cell_locus: str = "input_seam"):
        super().__init__()
        self.ff = ff
        self.substrate = substrate
        self.sidecar = sidecar
        # cell kept off the side-car so its parity check holds while training. input_seam | ff2_drive
        self.cell = cell
        self.cell_locus = cell_locus

    @classmethod
    def from_stage1(cls, net: Stage1RateRNN, substrate: MSResNetFrontEnd,
                    cell: nn.Module = None, cell_locus: str = "input_seam") -> "Stage2ANet":
        return cls(net.ff, substrate, SideCarLoop.from_stage1(net), cell=cell, cell_locus=cell_locus)

    @property
    def output_layer(self):
        # so select_action works on either backend
        return self.sidecar.output_layer

    def forward(self, stimulus: torch.Tensor, record: bool = False,
                conv_penalty: bool = False, conv_window: int = 5):
        # conv_penalty -> info['L_conv']
        rgb01 = stimulus.clamp(0.0, 1.0)  # a rate is a per-step firing prob
        rgb_rate, sub_info = self.substrate(rgb01)  # inner T_sub, spike -> rate
        gates = self.ff(rgb_rate)
        q, info = self.sidecar(gates, stimulus_drive=rgb_rate, record=record,
                               conv_penalty=conv_penalty, conv_window=conv_window,
                               cell=self.cell, cell_locus=self.cell_locus)  # outer T_loop
        info["substrate"] = sub_info
        return q, info
