# MS-ResNet membrane-shortcut substrate (Hu 2021), iterative LIF as in snnTorch. rate-encodes the static stimulus
# over T_sub steps; the rate loop reads the output and never re-enters it.
# Hu 2021: V_th 0.5, V_reset 0, tau_mem 0.25 (snnTorch beta), T 6
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate

from mvbasnn.common.config import DEFAULT, SubstrateConfig
from .spike_rate_bridge import SpikeRateBridge


def _identity_conv1x1(channels: int) -> nn.Conv2d:
    conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, bias=False)
    w = torch.zeros_like(conv.weight)
    for c in range(channels):
        w[c, c, 0, 0] = 1.0
    conv.weight = nn.Parameter(w)
    return conv


class MembraneShortcutBlock(nn.Module):
    # the shortcut carries the continuous input I, one LIF at the top of the branch, then two convs.
    # the LIF membrane is the only state across the T_sub window; call once per timestep

    def __init__(self, channels: int, hidden: int, cfg: SubstrateConfig = DEFAULT.substrate,
                 gamma2: float = 0.0):
        super().__init__()
        self.lif = snn.Leaky(beta=cfg.tau_mem, threshold=cfg.v_th,
                             spike_grad=surrogate.atan(), reset_mechanism="zero",
                             init_hidden=False)
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(hidden, channels, kernel_size=3, stride=1, padding=1, bias=False)
        # gamma2 scales the branch's last conv (Hu 2021 init trick). 0: branch is 0 and the block is the identity
        if gamma2 == 0.0:
            self.conv2.weight = nn.Parameter(torch.zeros_like(self.conv2.weight))
        else:
            nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
            with torch.no_grad():
                self.conv2.weight.mul_(gamma2)
        self.mem = None

    def reset_state(self) -> None:
        self.mem = None

    def forward(self, I: torch.Tensor) -> torch.Tensor:
        if self.mem is None:
            self.mem = torch.zeros_like(I)
        spk, self.mem = self.lif(I, self.mem)
        F = self.conv2(self.conv1(spk))
        return I + F  # membrane shortcut


class MSResNetFrontEnd(nn.Module):
    # runs the substrate once over T_sub steps, returns the per-unit firing rate in [0,1], same shape as the rgb
    # input. at gamma2=0 the output tracks the input within the 1/T_sub quantization floor

    def __init__(self, channels: int = 3, hidden: int = 8, n_blocks: int = 1,
                 cfg: SubstrateConfig = DEFAULT.substrate, gamma2: float = 0.0):
        super().__init__()
        self.cfg = cfg
        self.t_sub = cfg.t_sub
        self.gamma2 = gamma2
        self.bridge = SpikeRateBridge(t_sub=cfg.t_sub)
        self.conv_in = _identity_conv1x1(channels)
        self.blocks = nn.ModuleList(
            [MembraneShortcutBlock(channels, hidden, cfg, gamma2=gamma2) for _ in range(n_blocks)])
        self.conv_out = _identity_conv1x1(channels)
        self.readout_lif = snn.Leaky(beta=cfg.tau_mem, threshold=cfg.v_th,
                                     spike_grad=surrogate.atan(), reset_mechanism="zero",
                                     init_hidden=False)

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def is_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.parameters())

    def forward(self, stimulus_rgb: torch.Tensor, log_sparsity: bool = True,
                sfa: "object" = None, sfa_scale: float = 1.0
                ) -> Tuple[torch.Tensor, Dict]:
        # stimulus_rgb (B,3,H,W) in [0,1] -> (rate (B,3,H,W), sub_info). the input spike encoding is deterministic.
        # sfa: optional adaptation stage on the rate readout, before the loop; sfa_scale=0 makes its gain 1
        for blk in self.blocks:
            blk.reset_state()
        mem_out = None
        spikes_in = self.bridge.to_spike(stimulus_rgb)  # (T_sub,B,3,H,W)
        spk_out: List[torch.Tensor] = []
        for t in range(self.t_sub):
            I = self.conv_in(spikes_in[t])
            for blk in self.blocks:
                I = blk(I)
            cur = self.conv_out(I)
            if mem_out is None:
                mem_out = torch.zeros_like(cur)
            spk, mem_out = self.readout_lif(cur, mem_out)
            spk_out.append(spk)
        spk_train = torch.stack(spk_out, dim=0)  # (T_sub,B,3,H,W)
        rate = self.bridge.to_rate(spk_train)  # (B,3,H,W)
        if sfa is not None:
            rate = sfa(rate, s_scale=sfa_scale)
        sub_info: Dict = {"t_sub": self.t_sub,
                          "quantization_floor": self.bridge.quantization_floor}
        if log_sparsity:
            sub_info["firing_rate"] = float(spk_train.mean().item())  # #spikes/(#neurons*T_sub)
            sub_info["rate_margin"] = self.bridge.rate_margin_logger(rate)
        return rate, sub_info


def stimulus_to_rgb01(stimulus_chw: torch.Tensor) -> torch.Tensor:
    return stimulus_chw.clamp(0.0, 1.0)
