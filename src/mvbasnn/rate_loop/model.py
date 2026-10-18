# rate-rnn loop of Mollard, Bohte & Roelfsema 2026, plain torch
# inits + relearnn update follow samimol/multiscale_tracing
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mvbasnn.common.config import DEFAULT, LoopConfig, ScaleConfig
from .loop_neuron import LoopNeuron, RateReLUNeuron
from .readout import OutputLayer


def phi(x: torch.Tensor, gain: float = DEFAULT.loop.gate_gain) -> torch.Tensor:
    # Eq.8, |100x| / sqrt(1 + (100x)^2), a near-step in [0,1). activity only spreads where the ff is on
    gx = gain * x
    return torch.abs(gx) / torch.sqrt(1.0 + gx * gx)


def theta(x: torch.Tensor, clip_max: float = DEFAULT.loop.theta_clip_max) -> torch.Tensor:
    # Eq.5, x below 1 else 1
    return torch.clamp(x, max=clip_max)


# ff scale-selection group (Eqs 1-3), pretrained then frozen. one small net per scale on the shared X0:
#   X0      = relu(FF0 * X)                          1x1, shared
#   Xint^l  = relu(FFint^l * X0)                     KxK stride 1, 20 maps, K = 3^(l-1)
#   X^l     = relu(sigmoid(FF^l * Xint^l) - 0.7)     KxK stride K, 1 channel, gates the loop via phi(X^l)
# l in {1,2}: K = (1,3), resolutions (36, 12), pyramidal tiers C = (1,6)
class FFScaleSelect(nn.Module):

    def __init__(self, scale: ScaleConfig = DEFAULT.scale, in_channels: int = 3,
                 int_kernel_min: int = 0):
        super().__init__()
        self.scales: Tuple[int, ...] = tuple(scale.scales)
        self.sigma_threshold = scale.sigma_threshold
        self.n_maps = scale.ff_feature_maps
        # ff0 weights U[0,1) like the ref. with the default signed+biased init relu(FF0 x) is 0 on
        # single-channel curve pixels and the ff never learns. the ref hardcodes 3 input channels
        self.ff0 = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, bias=False)
        self.ff0.weight = nn.Parameter(torch.rand(self.ff0.weight.shape))
        self.ff_int = nn.ModuleDict()  # Eq.2
        self.ff_out = nn.ModuleDict()  # Eq.3
        # int_kernel_min widens the Eq.2 aperture only. K=1 can't bridge the 2px gap between cells (oriented render),
        # 3 does at elem_px=5. 0 = old module, same rng draws, old ckpts load
        self.int_kernel_min = int(int_kernel_min)
        if self.int_kernel_min and self.int_kernel_min % 2 == 0:
            raise ValueError("int_kernel_min must be odd, got %d"
                             % self.int_kernel_min)
        for l in self.scales:
            k = 3 ** (l - 1)
            ki = max(k, self.int_kernel_min)
            self.ff_int[str(l)] = nn.Conv2d(1, self.n_maps, kernel_size=ki, stride=1, padding=ki // 2)
            self.ff_out[str(l)] = nn.Conv2d(self.n_maps, 1, kernel_size=k, stride=k)

    def forward(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        # (B,3,H,W) -> {l: X^l (B,1,H_l,W_l)}
        x0 = F.relu(self.ff0(x))  # Eq.1
        out: Dict[int, torch.Tensor] = {}
        for l in self.scales:
            x_int = F.relu(self.ff_int[str(l)](x0))  # Eq.2
            x_l = F.relu(torch.sigmoid(self.ff_out[str(l)](x_int)) - self.sigma_threshold)  # Eq.3
            out[l] = x_l
        return out

    def raw_logits(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        # pre-sigmoid logits per scale, for the bce pretrain
        x0 = F.relu(self.ff0(x))
        out: Dict[int, torch.Tensor] = {}
        for l in self.scales:
            x_int = F.relu(self.ff_int[str(l)](x0))
            out[l] = self.ff_out[str(l)](x_int)
        return out

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def is_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.parameters())


def rgb_to_input(stimulus_rgb) -> torch.Tensor:
    import numpy as np

    arr = np.asarray(stimulus_rgb, dtype="float32")
    if arr.ndim == 3:  # (H,W,3) -> (1,3,H,W)
        arr = arr[None]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


# loop, after samimol/multiscale_tracing recurrent_network.py / layers.py. rates only, no membrane ode
_INIT_RANGE = 0.1  # ref CustomLayer.initialisation_range


def make_mask(weight: torch.Tensor) -> torch.Tensor:
    # 1 where the init weight is nonzero; relearnn masks the trace with it, so no new connections
    m = weight.detach().clone()
    m[m != 0] = 1.0
    return m


def _per_ff2_scalar(shape2, lo: float, hi: float) -> torch.Tensor:
    # one scalar per (out,in) pair, broadcast over space, as in the ref
    return lo + (hi - lo) * torch.rand(shape2)


def _init_inhibitory(conv: nn.Module) -> None:
    # LI0 (ref initialize_inhibitory_weights): centre self-connection on the diagonal channels, negative bias
    w = torch.zeros_like(conv.weight)
    cc = w.shape[-1] // 2
    for f in range(w.shape[0]):
        if f < w.shape[1]:
            w[f, f, cc, cc] = 1.0
    conv.weight = nn.Parameter(w)
    if conv.bias is not None:  # -1 - 0.1*rand per channel
        conv.bias = nn.Parameter(-1.0 - _INIT_RANGE * torch.rand(conv.bias.shape))


def _init_feedback(conv: nn.Module, change_scale: bool) -> None:
    # fb / horizontal (ref initialize_feedback_weights). change_scale: one U[0.5,0.6) scalar per (f,f2),
    # full spatial; else the plus cross, each arm U[0.1,0.2). no bias
    w = torch.zeros_like(conv.weight)
    if change_scale:
        w[:, :, :, :] = _per_ff2_scalar(w.shape[:2], 0.5, 0.6)[:, :, None, None]
    else:
        for (i, j) in ((0, 1), (1, 0), (1, 2), (2, 1)):  # top, left, right, bottom; centre and corners stay 0
            if i < w.shape[-2] and j < w.shape[-1]:
                w[:, :, i, j] = _per_ff2_scalar(w.shape[:2], 0.1, 0.2)
    conv.weight = nn.Parameter(w)
    if conv.bias is not None:
        conv.bias = nn.Parameter(torch.zeros(conv.bias.shape))


def _init_feedforward(conv: nn.Module, change_scale: bool) -> None:
    # FF_2 (ref initialize_feedforward_weights, one_to_one): U[1,1.1) per (f,f2), full spatial if
    # change_scale else at the kernel centre. bias 1
    w = torch.zeros_like(conv.weight)
    if change_scale:
        w[:, :, :, :] = _per_ff2_scalar(w.shape[:2], 1.0, 1.1)[:, :, None, None]
    else:
        cc = w.shape[-1] // 2
        w[:, :, cc, cc] = _per_ff2_scalar(w.shape[:2], 1.0, 1.1)
    conv.weight = nn.Parameter(w)
    if conv.bias is not None:
        conv.bias = nn.Parameter(torch.ones(conv.bias.shape))


# relearnn update (ref CustomLayer.update_weight / average_traces), in place, not an optimizer step
# w += beta*delta*trace, delta = global rpe
def _average_traces(traces: torch.Tensor, mask: torch.Tensor, layer_type: str,
                    grid: int = None, rf: int = 1) -> torch.Tensor:
    # spatial weight sharing of the trace: non-output layers take the spatial mean, the output layer
    # averages over the centred rf window
    traces = traces * mask
    if layer_type != "output":
        m = traces.mean(dim=(2, 3), keepdim=True)
        return m.expand_as(traces).clone()
    sel = torch.zeros(traces.shape[-2], traces.shape[-1], dtype=torch.bool)
    lo = grid - rf // 2 - 1
    hi = grid + rf // 2
    sel[lo:hi, lo:hi] = True
    m = traces[:, :, sel].mean(dim=2)  # [out, in]
    traces[:, :, sel] = m[:, :, None]
    return traces


def _update_weight(conv: nn.Module, upper: torch.Tensor, z, beta: float, delta: float,
                   mask: torch.Tensor = None, average: bool = True, rf: int = 1,
                   inhib: bool = False, change_scale: bool = False,
                   layer_type: str = "hidden", grid: int = None) -> None:
    with torch.no_grad():
        if conv.bias is not None:
            grads = torch.autograd.grad(upper, [conv.weight, conv.bias], grad_outputs=z,
                                        retain_graph=True, allow_unused=True)
            db = grads[1]
            if db is not None:
                db = torch.clamp(db, max=1.0)
        else:
            grads = torch.autograd.grad(upper, conv.weight, grad_outputs=z,
                                        retain_graph=True, allow_unused=True)
            db = None
        dw = grads[0]
        if not inhib:
            if dw is None:
                return
            dw = torch.clamp(dw, max=1.0)
            if (layer_type == "output" and average) or change_scale:
                dw = _average_traces(dw, mask, layer_type, grid, rf)
            elif mask is not None:
                dw = dw * mask
            conv.weight.copy_(conv.weight + beta * delta * dw)
        else:  # inhibitory: bias only
            if db is not None:
                conv.bias.copy_(conv.bias + beta * delta * db)


# input layer 'blackboard' (ref layers.py InputLayer):
#   Eq.4  VIP^0(t) = theta(FB^0 * Y^1(t-1))
#   Eq.6  SOM^0(t) = relu(1 - VIP^0(t))
#   Eq.7  Y^0(t)   = relu(phi(X) . (-LI0 * SOM^0(t)))     phi on the raw input
class InputLayer(nn.Module):

    def __init__(self, c_in: int, c_hidden1: int, k: int = 3, neuron: LoopNeuron = None):
        super().__init__()
        self.fb = nn.Conv2d(c_hidden1, c_in, k, stride=1, padding="same", bias=False)  # FB^0
        self.li = nn.Conv2d(c_in, c_in, k, stride=1, padding="same", bias=True)  # LI0
        _init_feedback(self.fb, change_scale=False)
        _init_inhibitory(self.li)
        # neuron built after the weight inits so the init rng order doesn't change
        self.neuron = neuron if neuron is not None else RateReLUNeuron()
        # not in state_dict
        self.register_buffer("feedback_mask", make_mask(self.fb.weight), persistent=False)
        self.register_buffer("inhibition_mask", make_mask(self.li.weight), persistent=False)

    def forward(self, upper_y: torch.Tensor, stimulus: torch.Tensor):
        vip = theta(self.fb(upper_y))  # Eq.4
        som = F.relu(1.0 - vip)  # Eq.6
        y0 = self.neuron((-self.li(som)) * phi(stimulus))  # Eq.7
        return y0, vip, som

    def update_layer(self, upper, z, beta: float, delta: float) -> None:
        # upper/z = [pyramidal, som, vip]
        _update_weight(self.fb, upper[2], z[2], beta, delta, self.feedback_mask, layer_type="input")
        _update_weight(self.li, upper[0], z[0], beta, delta, self.inhibition_mask,
                       inhib=True, layer_type="input")


# group competition on hidden1
def _gaussian_kernel1d(sigma: float, radius: int) -> torch.Tensor:
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    return k / k.sum()


def _sep_gaussian(x: torch.Tensor, k1d: torch.Tensor) -> torch.Tensor:
    # separable blur on [B,1,H,W], zero pad
    r = (k1d.numel() - 1) // 2
    kh = k1d.view(1, 1, -1, 1)
    kw = k1d.view(1, 1, 1, -1)
    x = F.conv2d(x, kh, padding=(r, 0))
    x = F.conv2d(x, kw, padding=(0, r))
    return x


# P = Y^1(t-1), m = phi(X^1). fixed kernels, hidden1 only
#   A, into vip (Eq.9):  beta_c * m * G_exc(m * P)                  m-gated, can't jump to a distractor
#   B, out of Eq.11:     gamma_c * m * relu(G_surr(P) - G_cent(P))  DoG, centre keeps the winner
class Competition(nn.Module):

    def __init__(self, sigma_exc: float, sigma_surr: float, sigma_cent: float,
                 beta_c: float, gamma_c: float, radius_mult: float = 3.0):
        super().__init__()
        self.beta_c = float(beta_c)
        self.gamma_c = float(gamma_c)
        self.register_buffer("k_exc",
                             _gaussian_kernel1d(sigma_exc, max(1, int(math.ceil(radius_mult * sigma_exc)))),
                             persistent=False)
        self.register_buffer("k_surr",
                             _gaussian_kernel1d(sigma_surr, max(1, int(math.ceil(radius_mult * sigma_surr)))),
                             persistent=False)
        self.register_buffer("k_cent",
                             _gaussian_kernel1d(sigma_cent, max(1, int(math.ceil(radius_mult * sigma_cent)))),
                             persistent=False)

    def forward(self, P: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        E = m * _sep_gaussian(m * P, self.k_exc)  # term A
        vip_term = self.beta_c * E
        L = F.relu(_sep_gaussian(P, self.k_surr) - _sep_gaussian(P, self.k_cent))  # DoG
        y_term = self.gamma_c * m * L  # term B
        return vip_term, y_term


# hidden layer disinhibitory unit (ref layers.py HiddenLayer):
#   Eq.9   VIP^l(t) = theta(H^l * Y^l(t-1) [+ FB^l * Y^{l+1}(t-1)])
#   Eq.10  SOM^l(t) = relu(1 - VIP^l(t))
#   Eq.11  Y^l(t)   = relu(phi(X^l) . (FF_2^l * Y^{l-1}(t) - SOM^l(t)))
# current_y = frozen ff feature X^l (the gate), lower_ymod = Y^{l-1} (the drive).
# change_scale_ff -> FF_2 downsamples (KxK stride K), else 1x1 stride 1
class HiddenLayer(nn.Module):

    def __init__(self, c_lower: int, c_out: int, c_higher: int, change_scale_ff: bool,
                 has_feedback: bool, change_scale_fb: bool = True, k: int = 3,
                 neuron: LoopNeuron = None):
        super().__init__()
        self.has_feedback = has_feedback
        self.change_scale_ff = change_scale_ff
        self.change_scale_fb = change_scale_fb
        if change_scale_ff:
            self.ff = nn.Conv2d(c_lower, c_out, k, stride=k, bias=True)
        else:
            self.ff = nn.Conv2d(c_lower, c_out, 1, stride=1, padding="same", bias=True)
        if has_feedback:
            self.fb = nn.ConvTranspose2d(c_higher, c_out, k, stride=k, padding=0, bias=False)
        self.h = nn.Conv2d(c_out, c_out, 3, stride=1, padding="same", bias=False)  # H^l
        # ff one_to_one; fb full spatial when change_scale_fb (the ref's first hidden layer); h plus cross
        _init_feedforward(self.ff, change_scale=change_scale_ff)
        if has_feedback:
            _init_feedback(self.fb, change_scale=change_scale_fb)
        _init_feedback(self.h, change_scale=False)
        self.register_buffer("feedforward_mask", make_mask(self.ff.weight), persistent=False)
        if has_feedback:
            self.register_buffer("feedback_mask", make_mask(self.fb.weight), persistent=False)
        self.register_buffer("horizontal_mask", make_mask(self.h.weight), persistent=False)
        self.neuron = neuron if neuron is not None else RateReLUNeuron()
        self.orient_gate = False  # orientation-gated lateral spread, off by default
        self.orient_elem = 1  # geometry-scale block factor for theta/c
        self.orient_theta_ext = None  # stimulus-derived override, None -> estimate from m
        self.orient_c_ext = None

    def forward(self, current_y, lower_ymod, upper_y, horiz, cell=None, cell_apical=None,
                y_seed=None, competition=None):
        ff_input = self.ff(lower_ymod)  # the drive
        if cell is not None:  # optional two-compartment cell on the drive
            ff_input = cell(ff_input, cell_apical)
        m = phi(current_y)  # gate, early because term A needs it
        comp_vip = comp_y = None
        if competition is not None:  # hidden1 only
            comp_vip, comp_y = competition(horiz, m)
        h_lat = self._orient_h(horiz, m) if self.orient_gate else self.h(horiz)
        if self.has_feedback and upper_y is not None:
            vip_pre = self.fb(upper_y) + h_lat  # Eq.9
        else:
            vip_pre = h_lat  # top tier, no fb
        if comp_vip is not None:
            vip_pre = vip_pre + comp_vip  # term A
        vip = theta(vip_pre)
        som = F.relu(1.0 - vip)  # Eq.10
        pre = (ff_input - som) * m  # Eq.11
        if y_seed is not None:
            pre = pre + y_seed                                # additive, can revive a zero Y where phi*0 can't
        if comp_y is not None:
            pre = pre - comp_y  # term B
        y = self.neuron(pre)
        return y, vip, som

    @staticmethod
    def _presence_theta_c(P):
        # orientation from neighbour counts on presence P (B,1,H,W), theta 0=H 1=V
        # c_high: straight run on one axis (2px DASBE borders still count), else c_low
        def sh(x, dr, dc):  # y[r,c] = x[r-dr, c-dc], zero-padded
            H, W = x.shape[-2], x.shape[-1]
            y = F.pad(x, (max(dc, 0), max(-dc, 0), max(dr, 0), max(-dr, 0)))
            return y[..., max(-dr, 0):max(-dr, 0) + H, max(-dc, 0):max(-dc, 0) + W]
        Hn = sh(P, 0, 1) + sh(P, 0, -1)  # left + right
        Vn = sh(P, 1, 0) + sh(P, -1, 0)  # up + down
        th = (Vn > Hn).float()
        c_high = (((Hn >= 2) & (Vn <= 1)) | ((Vn >= 2) & (Hn <= 1))).float()
        return th, c_high

    def _orient_h(self, horiz, m):
        # c_high: only theta-axis arms from same-theta sources pass, else all 4. == self.h(horiz) if no c_high
        # theta/c on the max-pooled grid, fine grid too fragmented under oriented render
        def sh(x, dr, dc):
            H, W = x.shape[-2], x.shape[-1]
            y = F.pad(x, (max(dc, 0), max(-dc, 0), max(dr, 0), max(-dr, 0)))
            return y[..., max(-dr, 0):max(-dr, 0) + H, max(-dc, 0):max(-dc, 0) + W]
        Hc, Wc = m.shape[-2], m.shape[-1]
        P = (m.amax(dim=1, keepdim=True) > 0).float()  # compute-grid presence (B,1,Hc,Wc)
        elem = int(getattr(self, "orient_elem", 1) or 1)
        if elem > 1:
            th_g, c_g = self._presence_theta_c(F.max_pool2d(P, elem))
            th = F.interpolate(th_g, scale_factor=elem, mode="nearest")[..., :Hc, :Wc]
            c_high = F.interpolate(c_g, scale_factor=elem, mode="nearest")[..., :Hc, :Wc]
        else:
            th, c_high = self._presence_theta_c(P)
        if self.orient_theta_ext is not None:  # stimulus-derived override
            th = self.orient_theta_ext
            c_high = self.orient_c_ext
        w = self.h.weight  # (C_out, C_in, 3, 3) plus cross
        armw = lambda src, wij: torch.einsum('oi,bihw->bohw', wij, src)
        c_lf = armw(sh(horiz, 0, 1),  w[:, :, 1, 0])  # left neighbour, kernel (1,0)
        c_rt = armw(sh(horiz, 0, -1), w[:, :, 1, 2])  # right (1,2)
        c_up = armw(sh(horiz, 1, 0),  w[:, :, 0, 1])  # up (0,1)
        c_dn = armw(sh(horiz, -1, 0), w[:, :, 2, 1])  # down (2,1)
        is_H = (th < 0.5).float(); is_V = 1.0 - is_H
        c_low = 1.0 - c_high
        mg = lambda th_src: (th_src == th).float()  # theta(source) == theta(p)
        g_lf = c_low + c_high * is_H * mg(sh(th, 0, 1))
        g_rt = c_low + c_high * is_H * mg(sh(th, 0, -1))
        g_up = c_low + c_high * is_V * mg(sh(th, 1, 0))
        g_dn = c_low + c_high * is_V * mg(sh(th, -1, 0))
        return g_lf * c_lf + g_rt * c_rt + g_up * c_up + g_dn * c_dn

    def update_layer(self, upper, z, beta: float, delta: float) -> None:
        # ff: grad of Y wrt FF.W (z = grad_pyr); fb/h: grad of VIP wrt FB/H.W (z = grad_vip).
        # train_v is dead in the ref so ff, fb and h all train
        _update_weight(self.ff, upper[0], z[0], beta, delta, self.feedforward_mask,
                       change_scale=self.change_scale_ff, layer_type="hidden")
        if self.has_feedback:
            _update_weight(self.fb, upper[2], z[2], beta, delta, self.feedback_mask,
                           change_scale=self.change_scale_fb, layer_type="hidden")
        _update_weight(self.h, upper[2], z[2], beta, delta, self.horizontal_mask, layer_type="hidden")


# input layer + hidden1 at H + hidden2 at H/3 + readout, unrolled until Y^1 stops changing (>= 6, <= t_max steps)
class Stage1RateRNN(nn.Module):

    def __init__(self, ff: FFScaleSelect, cfg=DEFAULT, in_channels: int = 3,
                 neuron_factory=None):
        # neuron_factory: zero-arg callable giving a fresh LoopNeuron per pyramidal layer, None -> relu everywhere
        super().__init__()
        self.ff = ff
        self.neuron_factory = neuron_factory
        c1, c2 = cfg.scale.channels  # (1, 6)
        self.channels = (in_channels, c1, c2)
        # compute grid is grid*elem_px under the oriented render, the convs don't care
        self.grid = cfg.task.grid * (cfg.task.elem_px if cfg.task.render == "oriented" else 1)
        self.scales = tuple(cfg.scale.scales)
        def _mk():
            return neuron_factory() if neuron_factory is not None else None
        self.input_layer = InputLayer(in_channels, c1, neuron=_mk())
        self.hidden1 = HiddenLayer(in_channels, c1, c2, change_scale_ff=False, has_feedback=True,
                                   neuron=_mk())
        # hidden2 lower input is c1 (hidden1's output), not high_feature (ref bug at num_scales=2)
        self.hidden2 = HiddenLayer(c1, c2, c2, change_scale_ff=True, has_feedback=False, neuron=_mk())
        self.coding_regime = getattr(self.input_layer.neuron, "coding_regime", "rate-abstraction")
        rf_list = [1] + [3 ** i for i in range(len(self.scales))]  # [1, 1, 3]
        self.output_layer = OutputLayer(self.channels, self.grid, rf_list)
        self.t_max = cfg.loop.t_max
        self.min_iters = 6  # ref forces 6

    def forward(self, stimulus: torch.Tensor, record: bool = False):
        gates = self.ff(stimulus)
        b = stimulus.shape[0]
        dev = stimulus.device
        g = self.grid
        c0, c1, c2 = self.channels
        y0 = torch.zeros(b, c0, g, g, device=dev)
        y1 = torch.zeros(b, c1, g, g, device=dev)
        y2 = torch.zeros(b, c2, g // 3, g // 3, device=dev)
        i = 0
        norm = float("inf")
        flag = True  # force >= min_iters
        norms = []
        traj = []
        while (i < self.t_max and norm > 0.0) or flag:
            prev_y1 = y1
            y0, _, _ = self.input_layer(y1, stimulus)  # old y1
            y1_new, _, _ = self.hidden1(gates[self.scales[0]], lower_ymod=y0,
                                        upper_y=y2, horiz=prev_y1)  # old y2, old y1
            y2, _, _ = self.hidden2(gates[self.scales[1]], lower_ymod=y1_new,
                                    upper_y=None, horiz=y2)  # new y1, old y2
            y1 = y1_new
            norm = float((y1 - prev_y1).norm().item())
            norms.append(norm)
            if record:  # per-step Y for the latency metric
                traj.append((y0.detach().clone(), y1.detach().clone(), y2.detach().clone()))
            i += 1
            if i == self.min_iters:
                flag = False
        q = self.output_layer([y0, y1, y2])
        info = {"steps": i, "converged": norm == 0.0, "conv_norms": norms, "Y": (y0, y1, y2)}
        if record:
            info["traj"] = traj
        return q, info


def _demo() -> None:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng

    torch.manual_seed(0)
    ff = FFScaleSelect()
    ff.freeze()
    net = Stage1RateRNN(ff)
    stim = rgb_to_input(render_rgb(make_curve_stimulus(make_rng(0), length=7)))
    q, info = net(stim)
    import math
    finite = bool(torch.isfinite(q).all())
    print("Q %s finite %s steps %d converged %s" % (tuple(q.shape), finite, info['steps'], info['converged']))
    print("  conv norms", [round(n, 4) for n in info['conv_norms']])
    print("  Y0 %s Y1 %s Y2 %s" % (tuple(info['Y'][0].shape), tuple(info['Y'][1].shape), tuple(info['Y'][2].shape)))
    print("  greedy action", net.output_layer.select_action(q))
    assert finite and q.shape[-1] == net.grid, "forward structure broken"
    print("ok (untrained, gates ~0)")


if __name__ == "__main__":
    _demo()
