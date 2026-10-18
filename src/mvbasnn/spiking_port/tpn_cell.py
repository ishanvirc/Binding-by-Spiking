# two-compartment cell, h = g_b*(1 + f(g_a)) + gamma(g_b)*beta(g_a), after Schmid & Neumann 2026
# gamma = g_b/(g_b+c) fixed Naka-Rushton, h(0, g_a) = 0 so apical can't drive
# don't learn gamma, it leaks at g_b ~ 0
from __future__ import annotations

import torch
import torch.nn as nn


class GatedAsymmetricCell(nn.Module):
    # c_nr: the Naka-Rushton c, sized to the basal drive. mode 'symmetric' (h = g_b + f + beta, apical can drive)
    # and 'identity' (h = g_b) are the controls; identity=True is the old spelling. k: apical kernel, 1 = per pixel

    def __init__(self, c_b: int, c_a: int, c_nr: float = 2.0, identity: bool = False,
                 mode: str = "asymmetric", k: int = 1):
        super().__init__()
        self.c_b = int(c_b)
        self.c_a = int(c_a)
        self.c_nr = float(c_nr)
        self.mode = "identity" if identity else str(mode)
        assert self.mode in ("asymmetric", "symmetric", "identity"), f"bad mode {self.mode}"
        self.identity = (self.mode == "identity")
        self.k = int(k)
        if self.mode != "identity":
            # no bias, so f(0) = beta(0) = 0
            self.f_map = nn.Conv2d(c_a, c_b, kernel_size=k, padding=k // 2, bias=False)
            self.beta_map = nn.Conv2d(c_a, c_b, kernel_size=k, padding=k // 2, bias=False)
            nn.init.zeros_(self.f_map.weight)  # zero init, the cell starts at the identity
            nn.init.zeros_(self.beta_map.weight)

    def gamma(self, g_b: torch.Tensor) -> torch.Tensor:
        gb = torch.relu(g_b)
        return gb / (gb + self.c_nr)

    def forward(self, g_b: torch.Tensor, g_a: torch.Tensor, ablate_beta: bool = False) -> torch.Tensor:
        # ablate_beta drops the additive leg (relay vs integration: does the lift survive and scale with g_b)
        if self.mode == "identity":
            return g_b
        f = self.f_map(g_a)
        beta = torch.zeros_like(f) if ablate_beta else self.beta_map(g_a)
        if self.mode == "symmetric":
            return g_b + f + beta
        return g_b * (1.0 + f) + self.gamma(g_b) * beta


# self test: the asymmetry has to hold for any trained apical maps, not just at zero init
# python -m mvbasnn.spiking_port.tpn_cell
def _self_test() -> bool:
    torch.manual_seed(0)
    c_b, c_a, h = 3, 8, 12
    cell = GatedAsymmetricCell(c_b, c_a, c_nr=2.0)
    nn.init.normal_(cell.f_map.weight, std=0.5)  # random non-zero f/beta, stands in for a trained cell
    nn.init.normal_(cell.beta_map.weight, std=0.5)
    g_a = torch.randn(4, c_a, h, h)

    ok = True
    # g_b == 0 -> h == 0 for any g_a
    h0 = cell(torch.zeros(4, c_b, h, h), g_a)
    a1 = h0.abs().max().item() < 1e-7
    ok &= a1
    print("  (1) max|h(g_b=0)| = %.3e  %s" % (h0.abs().max().item(), "ok" if a1 else "FAIL"))

    g0 = cell.gamma(torch.zeros(1)).item()
    a2 = abs(g0) < 1e-9
    ok &= a2
    print("  (2) gamma(0) = %.3e  %s" % (g0, "ok" if a2 else "FAIL"))

    # g_a = 0 -> h == g_b
    g_b = torch.rand(4, c_b, h, h) + 0.1
    h_off = cell(g_b, torch.zeros_like(g_a))
    a3 = (h_off - g_b).abs().max().item() < 1e-6
    ok &= a3
    print("  (3) apical off, max|h - g_b| = %.3e  %s" % ((h_off - g_b).abs().max().item(), "ok" if a3 else "FAIL"))

    # identity control: h == g_b always
    lif = GatedAsymmetricCell(c_b, c_a, identity=True)
    a4 = (lif(g_b, g_a) - g_b).abs().max().item() < 1e-9
    ok &= a4
    print("  (4) identity h == g_b  %s" % ("ok" if a4 else "FAIL"))

    # gamma(g_b)/g_b strictly decreasing
    gb = torch.tensor([1.0, 3.0, 10.0, 40.0, 100.0])
    ratio = (cell.gamma(gb) / gb).tolist()
    a5 = all(ratio[i] > ratio[i + 1] for i in range(len(ratio) - 1))
    ok &= a5
    print("  (5) gamma/g_b = %s decreasing  %s" % ([round(r, 4) for r in ratio], "ok" if a5 else "FAIL"))

    # with basal present the apical does something
    contrib = (cell(g_b, g_a) - g_b).abs().mean().item()
    a6 = contrib > 1e-3
    ok &= a6
    print("  (6) mean|h - g_b| with basal = %.4f  %s" % (contrib, "ok" if a6 else "FAIL"))

    # symmetric mode: apical can drive, h(g_b=0) != 0
    sym = GatedAsymmetricCell(c_b, c_a, c_nr=2.0, mode="symmetric")
    nn.init.normal_(sym.f_map.weight, std=0.5)
    nn.init.normal_(sym.beta_map.weight, std=0.5)
    sh0 = sym(torch.zeros(4, c_b, h, h), g_a).abs().max().item()
    a7 = sh0 > 1e-3
    ok &= a7
    print("  (7) symmetric max|h(g_b=0)| = %.3e  %s" % (sh0, "ok" if a7 else "FAIL"))

    # ablate_beta: h = g_b*(1+f), still 0 at g_b = 0 but different from the full cell
    h_abl0 = cell(torch.zeros(4, c_b, h, h), g_a, ablate_beta=True).abs().max().item()
    h_abl = cell(g_b, g_a, ablate_beta=True)
    diff_from_full = (h_abl - cell(g_b, g_a)).abs().mean().item()
    a8 = (h_abl0 < 1e-7) and (diff_from_full > 1e-4)
    ok &= a8
    print("  (8) beta ablation max|h_abl(g_b=0)| = %.3e, mean|h_abl - h_full| = %.4f  %s"
          % (h_abl0, diff_from_full, "ok" if a8 else "FAIL"))
    return ok


if __name__ == "__main__":
    print("tpn cell self test")
    passed = _self_test()
    print("all ok" if passed else "FAIL")
