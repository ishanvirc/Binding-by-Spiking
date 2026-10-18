# relearnn trainer, port of the ref repo (recurrent_network.py, layers.py)
# not bptt: converge under no_grad, then 3 passes so grad reaches back one step. w += beta*delta*trace, no optim
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

REPO_BETA = 0.02  # ref recurrent_network.py
REPO_EXPLOIT_PROB = 0.95  # eps 0.05


def _detach_reattach(xs: List[torch.Tensor]) -> List[torch.Tensor]:
    # fresh leaves, cuts the graph back to one step
    out = []
    for x in xs:
        d = x.detach().clone()
        d.requires_grad_(True)
        out.append(d)
    return out


def _grad(out: torch.Tensor, inp: torch.Tensor, go):
    return torch.autograd.grad(out, inp, grad_outputs=go, retain_graph=True, allow_unused=True)[0]


def _add(a, b):
    # None as zero (allow_unused legs)
    if a is None:
        return b
    if b is None:
        return a
    return a + b


class RELEARNNTrainer:

    def __init__(self, model, beta: float = REPO_BETA, exploit_prob: float = REPO_EXPLOIT_PROB):
        self.m = model
        self.beta = beta
        self.exploit_prob = exploit_prob
        # set by run(), used by compute_gradients()/learn()
        self.P = self.VIP = self.SOM = None
        self.prev_P = self.prev_VIP = self.prev_SOM = None
        self.prev_prev_P = None
        self.q = None
        self.action = None

    # layers: input 0, hidden1 1, hidden2 2
    def _pass(self, lower_src: List[torch.Tensor], uh_src: List[torch.Tensor],
              gates, stimulus, lower_from_src: bool, cell=None, cell_locus: str = "input_seam", y1_seed=None,
              competition=None):
        # one pass up. upper/horiz from uh_src, lower from lower_src or the layer just computed
        m = self.m
        m_scales = m.scales
        use_input_seam = (cell is not None and cell_locus == "input_seam")
        use_ff2 = (cell is not None and cell_locus == "ff2_drive")
        use_apical_fb = (cell is not None and cell_locus == "apical_fb")
        drive = cell(stimulus, uh_src[1]) if use_input_seam else stimulus
        y0, v0, s0 = m.input_layer(uh_src[1], drive)
        lower1 = lower_src[0] if lower_from_src else y0
        if use_ff2:  # apical = Y^1
            y1, v1, s1 = m.hidden1(gates[m_scales[0]], lower_ymod=lower1, upper_y=uh_src[2],
                                   horiz=uh_src[1], cell=cell, cell_apical=uh_src[1], y_seed=y1_seed,
                                   competition=competition)
        elif use_apical_fb:  # apical = top-down fb
            fb_ap = m.hidden1.fb(uh_src[2]) if m.hidden1.has_feedback else torch.zeros_like(lower1[:, :1])
            y1, v1, s1 = m.hidden1(gates[m_scales[0]], lower_ymod=lower1, upper_y=uh_src[2],
                                   horiz=uh_src[1], cell=cell, cell_apical=fb_ap, y_seed=y1_seed,
                                   competition=competition)
        else:
            y1, v1, s1 = m.hidden1(gates[m_scales[0]], lower_ymod=lower1, upper_y=uh_src[2], horiz=uh_src[1],
                                   y_seed=y1_seed, competition=competition)
        lower2 = lower_src[1] if lower_from_src else y1
        y2, v2, s2 = m.hidden2(gates[m_scales[1]], lower_ymod=lower2, upper_y=None, horiz=uh_src[2])
        return [y0, y1, y2], [v0, v1, v2], [s0, s1, s2]

    def run(self, stimulus: torch.Tensor, explore: bool = True,
            cell=None, cell_locus: str = "input_seam", y1_seed=None, competition=None):
        # converge detached, build prev_prev -> prev -> detach -> final, read Q, pick an action
        m = self.m
        gates = m.ff(stimulus)
        g, dev = m.grid, stimulus.device
        c0, c1, c2 = m.channels
        b = stimulus.shape[0]
        use_input_seam = (cell is not None and cell_locus == "input_seam")
        use_ff2 = (cell is not None and cell_locus == "ff2_drive")
        use_apical_fb = (cell is not None and cell_locus == "apical_fb")

        with torch.no_grad():
            y0 = torch.zeros(b, c0, g, g, device=dev)
            y1 = torch.zeros(b, c1, g, g, device=dev)
            y2 = torch.zeros(b, c2, g // 3, g // 3, device=dev)
            i = 0
            norm = float("inf")
            flag = True
            while (i < m.t_max and norm > 0.0) or flag:
                prev = y1
                drive_t = cell(stimulus, y1) if use_input_seam else stimulus
                y0, _, _ = m.input_layer(y1, drive_t)
                if use_ff2:  # apical = Y^1(t-1)
                    y1n, _, _ = m.hidden1(gates[m.scales[0]], lower_ymod=y0, upper_y=y2, horiz=prev,
                                          cell=cell, cell_apical=prev, y_seed=y1_seed, competition=competition)
                elif use_apical_fb:  # apical = fb(Y^2(t-1))
                    fb_ap = m.hidden1.fb(y2) if m.hidden1.has_feedback else torch.zeros_like(y0[:, :1])
                    y1n, _, _ = m.hidden1(gates[m.scales[0]], lower_ymod=y0, upper_y=y2, horiz=prev,
                                          cell=cell, cell_apical=fb_ap, y_seed=y1_seed, competition=competition)
                else:
                    y1n, _, _ = m.hidden1(gates[m.scales[0]], lower_ymod=y0, upper_y=y2, horiz=prev,
                                          y_seed=y1_seed, competition=competition)
                y2, _, _ = m.hidden2(gates[m.scales[1]], lower_ymod=y1n, upper_y=None, horiz=y2)
                y1 = y1n
                norm = float((y1 - prev).norm().item())
                i += 1
                if i == m.min_iters:
                    flag = False
            converged = [y0, y1, y2]

        # prev_prev: everything from the converged state
        self.prev_prev_P, prev_prev_VIP, _ = self._pass(converged, converged, gates, stimulus,
                                                        lower_from_src=True, cell=cell, cell_locus=cell_locus,
                                                        y1_seed=y1_seed, competition=competition)
        # prev: lower just computed, upper/horiz = prev_prev
        self.prev_P, self.prev_VIP, self.prev_SOM = self._pass(None, self.prev_prev_P, gates, stimulus,
                                                               lower_from_src=False, cell=cell, cell_locus=cell_locus,
                                                               y1_seed=y1_seed, competition=competition)
        # final: upper/horiz = prev detached, so credit stops one step back
        det = _detach_reattach(self.prev_P)
        self.P, self.VIP, self.SOM = self._pass(None, det, gates, stimulus, lower_from_src=False,
                                                cell=cell, cell_locus=cell_locus,
                                                y1_seed=y1_seed, competition=competition)

        self.q = m.output_layer([self.P[0], self.P[1], self.P[2]])  # (b,1,g,g)
        flat = self.q.reshape(-1)
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                self.action = int(torch.multinomial(p, 1).item())
        else:
            self.action = int(torch.argmax(flat).item())
        return self.q, self.action

    def compute_gradients(self):
        # 7 rounds of activity-gradient propagation over the final/prev/prev_prev graphs, as in the ref
        P, VIP, SOM = self.P, self.VIP, self.SOM
        n = len(P)
        q_a = self.q.reshape(-1)[self.action]
        init_gP = list(torch.autograd.grad(q_a, P, retain_graph=True, allow_unused=True))
        init_gV = list(torch.autograd.grad(q_a, VIP, retain_graph=True, allow_unused=True))
        init_gS = list(torch.autograd.grad(q_a, SOM, retain_graph=True, allow_unused=True))
        gP, gV, gS = list(init_gP), list(init_gV), list(init_gS)
        for _ in range(7):
            for layer in range(n - 1, -1, -1):
                gV[layer] = _add(_grad(SOM[layer], VIP[layer], gS[layer]), init_gV[layer])  # vip <- som
                gS[layer] = _add(_grad(P[layer], SOM[layer], gP[layer]), init_gS[layer])  # som <- pyr
                if layer != 0:  # pyr <- the two vip fb legs
                    fb = _add(_grad(self.prev_VIP[layer], self.prev_prev_P[layer], gV[layer]),
                              _grad(self.prev_VIP[layer - 1], self.prev_prev_P[layer], gV[layer - 1]))
                    gP[layer] = fb
                if layer != n - 1:  # pyr <- ff from above
                    ff = _grad(P[layer + 1], P[layer], gP[layer + 1])
                    gP[layer] = ff if layer == 0 else _add(gP[layer], ff)
                gP[layer] = _add(gP[layer], init_gP[layer])  # + direct
        return gP, gV, gS

    def learn(self, reward: float) -> float:
        with torch.no_grad():
            q_a = float(self.q.reshape(-1)[self.action].item())
        delta = float(reward) - q_a
        gP, gV, gS = self.compute_gradients()
        # [pyr, som, vip]
        self.m.input_layer.update_layer([self.P[0], self.SOM[0], self.VIP[0]],
                                         [gP[0], gS[0], gV[0]], self.beta, delta)
        self.m.hidden1.update_layer([self.P[1], self.SOM[1], self.VIP[1]],
                                    [gP[1], gS[1], gV[1]], self.beta, delta)
        self.m.hidden2.update_layer([self.P[2], self.SOM[2], self.VIP[2]],
                                    [gP[2], gS[2], gV[2]], self.beta, delta)
        self.m.output_layer.update_layer(self.q.reshape(-1)[self.action], self.beta, delta)  # upstream = selected Q
        return delta
