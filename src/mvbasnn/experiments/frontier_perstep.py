# -*- coding: utf-8 -*-
"""the target curve's tip followed at every outer iteration until the halt, at the plane's points.
hooks on hidden1's seams over both curves plus a MARGIN px border, reduced per scene on the device."""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys
import json
import time
import argparse
import dataclasses as dc
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

from mvbasnn.rate_loop.loop_neuron import SpikingLoopConfig  # noqa: E402
from mvbasnn.rate_loop.model import rgb_to_input, phi  # noqa: E402
from mvbasnn.spiking_port.spiking_unit import LIFNeuronGain  # noqa: E402
from mvbasnn.experiments.carrier_exchange import (  # noqa: E402
    build_transplant_net, ELEM, HELDOUT_SEED_BASE)
from mvbasnn.experiments.floor_and_repairs import (  # noqa: E402
    floor_analytic, block_and_ring_masks, block_slice, _block_max)
from mvbasnn.experiments.frontier_drive import (  # noqa: E402
    load_plane_points, DEFAULT_LABELS, PLANE_DEFAULT, INSTRUMENT_FIELDS, WIN, TIE, LOSS,
    EXIT_REPRODUCTION_MISMATCH, _clean, _json_default, _q_list)
from mvbasnn.tasks.curve_tracing import (render, active_render, active_elem_px,  # noqa: E402
                                         argmax_to_geometry, make_accuracy_set)

OUT_DEFAULT = str(_HERE.parents[2] / "results" / "frontier_perstep.json")

CARRIER_M = 0.5  # m >= 0.5 iff |X| >= 0.00577 (phi is a near-step, gain 100)
MARGIN = 3  # px beside the element blocks, chebyshev
TOL_I1, TOL_I2, TOL_I3, TOL_I4_EDGE, TOL_I5 = 1e-5, 1e-6, 1e-5, 1e-4, 1e-4
VON_NEUMANN = ((-1, 0), (1, 0), (0, -1), (0, 1))
BIG = 1_000_000
NS_MAX, Q_MAX, K_MAX = 4, 24, 6
QUANTS = (0.10, 0.50, 0.90)
LAG_AFTER, LAG_BEFORE = 20, 5
M_EDGES = (0.0, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)
KEY_T = 1024  # (trial, t) key stride, t never exceeds the loop cap

# per-iteration table. row t: receivers at t and their senders at t-1; row 0 has no tip
ITER_COLS = (
    ["trial", "t", "D", "f", "f_any", "fD_any", "n_act_CT", "n_act_BT", "n_act_CD", "n_act_BD", "n_act_U",
     "uadv", "eadv",
     "n_tip_send"] + ["tip_send_k%d" % j for j in range(1, K_MAX + 1)] +
    ["tip_send_rho_q50", "tip_send_F", "tip_send_A", "tip_send_L", "tip_send_VIP", "tip_send_SOM",
     "s_tip", "core_only",
     "n_rec", "n_rec_fire"] + ["rec_ns%d" % j for j in range(1, NS_MAX + 1)] +
    ["rec_Q_q50", "rec_Q_max", "rec_rho_q10", "rec_rho_q50", "rec_rho_q90",
     "rec_F", "rec_A", "rec_L", "rec_VIP", "rec_SOM", "rec_b", "rec_lam", "rec_vipsat",
     "lead_u", "lead_d", "lead_ns", "lead_Q", "lead_s", "lead_rho", "lead_bn", "lead_b", "lead_bF",
     "lead_bA", "lead_lam", "lead_vipsat", "lead_m", "lead_eps", "lead_k",
     "s_pre_fire", "fl_u", "fl_ns", "fl_Q", "fl_rho", "fl_bn", "fl_b", "fl_eps", "fl_vipsat",
     "nD_rec", "D_rec_rho_q50", "D_rec_F", "D_rec_A", "D_rec_L", "nD_send", "D_send_kmax",
     "tip_ahead", "send_repeat", "n_act_TM", "n_act_DM", "n_act_outU"] +
    ["ceT%d" % j for j in range(7)] + ["ceD%d" % j for j in range(7)]
)
IC = {c: i for i, c in enumerate(ITER_COLS)}
ITER_FLOAT = {c for c in ITER_COLS if any(c.startswith(p) for p in (
    "tip_send_rho", "tip_send_F", "tip_send_A", "tip_send_L", "tip_send_VIP", "tip_send_SOM",
    "rec_Q_q50", "rec_rho", "rec_F", "rec_A", "rec_L", "rec_VIP", "rec_SOM", "rec_b", "rec_lam",
    "lead_rho", "lead_bn", "lead_b", "lead_bF", "lead_bA", "lead_lam", "lead_m", "lead_eps",
    "fl_rho", "fl_bn", "fl_b", "fl_eps", "D_rec_"))}

# tip receiver rows, pooled per arm for the profiles
REC_COLS = ("trial", "t", "rho", "F", "A", "L", "VIP", "SOM", "m", "b", "bF", "bA", "lam", "vipsat",
            "ns", "Q", "s", "k")
RX = {c: i for i, c in enumerate(REC_COLS)}

# first spike table, target carriers that ever have an active neighbour
FS_COLS = ("trial", "row", "col", "elem", "d", "m", "t_first", "k", "rho", "bn", "bF", "bA", "lam",
           "vipsat", "ns", "s", "Q", "tip_at_halt", "eps", "in_core")
FC = {c: i for i, c in enumerate(FS_COLS)}

SCALARS = ("I1_n", "I1_viol", "I1_max", "I2_viol", "I2_max", "I2_som_bad", "I3_n_int", "I3_viol_int",
           "I3_max_int", "I3_n_rec", "I3_viol_rec", "I3_max_rec", "I4_n", "I4_mis", "I4_mis_off_edge",
           "I5_n", "I5_viol", "I5_max",
           "t_L", "n_kchg_W", "fixed_point_U", "silent_then_fire_d2", "n_act_BT_any", "n_act_BT_any_m_lt_half",
           "connected", "stall_tp", "k0_size", "k0_kmin", "k0_kmax", "n_CT", "n_CD", "k0_out_cue")
SC = {c: i for i, c in enumerate(SCALARS)}


# staircase, k >= j iff rho >= r_j. bisection on the V_th = 1 update, i = rho * i_min
def staircase_edges(beta: float, t_sub: int, kmax: int = K_MAX) -> List[float]:
    i_min = (1.0 - beta) / (1.0 - beta ** t_sub) if beta < 1.0 else 1.0 / t_sub

    def spikes(rho: float) -> int:
        i = rho * i_min
        u, s, n = 0.0, 0, 0
        for _ in range(t_sub):
            u = beta * u + i - s
            s = 1 if u > 1.0 else 0
            n += s
        return n

    edges = []
    for j in range(1, kmax + 1):
        lo, hi = 0.0, 1.0
        while spikes(hi) < j:
            hi *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if spikes(mid) >= j:
                hi = mid
            else:
                lo = mid
        edges.append(hi)
    return edges


def _chebyshev_within(mask: np.ndarray, k: int) -> np.ndarray:
    # capped chebyshev distance, 0..k, k + 1 beyond
    dist = np.full(mask.shape, k + 1, dtype=np.int64)
    cur = mask.copy()
    dist[cur] = 0
    for step in range(1, k + 1):
        nxt = cur.copy()
        nxt[1:, :] |= cur[:-1, :]
        nxt[:-1, :] |= cur[1:, :]
        cur = nxt.copy()
        cur[:, 1:] |= nxt[:, :-1]
        cur[:, :-1] |= nxt[:, 1:]
        dist[cur & (dist > step)] = step
    return dist


class Geometry:
    # host-side index arrays of one scene

    def __init__(self, s, hw: int, elem: int, margin: int = MARGIN):
        bt = np.zeros((hw, hw), dtype=bool)
        bd = np.zeros((hw, hw), dtype=bool)
        elt = np.full((hw, hw), -1, dtype=np.int64)
        eld = np.full((hw, hw), -1, dtype=np.int64)
        for band, el, path in ((bt, elt, s.target_path), (bd, eld, s.distractor_path)):
            for j, cell in enumerate(path):
                rs, cs = block_slice(cell, elem)
                band[rs, cs] = True
                el[rs, cs] = j
        if (bt & bd).any():
            raise SystemExit("target and distractor blocks overlap")
        dT = _chebyshev_within(bt, margin)
        dD = _chebyshev_within(bd, margin)
        umask = (dT <= margin) | (dD <= margin)
        flat = np.flatnonzero(umask.reshape(-1))  # row-major order
        n = flat.size
        self.n = n
        self.off, self.out = n, n + 1  # sentinels: off the map, outside U
        self.rows, self.cols = np.divmod(flat, hw)
        self.flat = flat.astype(np.int64)
        self.BT = bt.reshape(-1)[flat]
        self.BD = bd.reshape(-1)[flat]
        self.elT = elt.reshape(-1)[flat]
        self.elD = eld.reshape(-1)[flat]
        dTu, dDu = dT.reshape(-1)[flat], dD.reshape(-1)[flat]
        band = self.BT | self.BD
        self.TM = ~band & (dTu <= margin) & (dTu < dDu)  # margin units nearer the target
        self.DM = ~band & (dDu <= margin) & (dDu < dTu)  # margin units nearer the distractor
        pos = np.full(hw * hw, -1, dtype=np.int64)
        pos[flat] = np.arange(n)
        nb = np.empty((n, 4), dtype=np.int64)
        for j, (d_r, d_c) in enumerate(VON_NEUMANN):
            rr, cc = self.rows + d_r, self.cols + d_c
            onmap = (rr >= 0) & (rr < hw) & (cc >= 0) & (cc < hw)
            p = np.where(onmap, pos[np.clip(rr, 0, hw - 1) * hw + np.clip(cc, 0, hw - 1)], -1)
            nb[:, j] = np.where(~onmap, self.off, np.where(p >= 0, p, self.out))
        self.nb = nb
        self.interior = (nb != self.out).all(axis=1)
        self.len_t = len(s.target_path)
        self.len_d = len(s.distractor_path)
        if max(self.len_t, self.len_d) > 7:
            raise SystemExit("curve longer than 7 elements, the tables hold 7")


def bfs_distance(nodes: np.ndarray, sources: np.ndarray, nb: np.ndarray) -> np.ndarray:
    n = nodes.shape[0]
    d = np.full(n, BIG, dtype=np.int64)
    q = deque()
    for u in np.flatnonzero(sources & nodes):
        d[u] = 0
        q.append(int(u))
    while q:
        u = q.popleft()
        for v in nb[u]:
            if v < n and nodes[v] and d[v] == BIG:
                d[v] = d[u] + 1
                q.append(int(v))
    return d


class SeamRecorder:
    # hooks at the seams of hidden1. the maps at U stay on the device; NA is the active count of the full map

    KEYS = ("P", "Y", "L", "F", "A", "VIP", "SOM")

    def __init__(self, hidden1, neuron):
        self.idx: Optional[torch.Tensor] = None
        self.hw2: int = 0
        self.lists: Dict[str, List[torch.Tensor]] = {k: [] for k in self.KEYS + ("NA",)}
        self.m: Optional[torch.Tensor] = None
        self.gate_src = None
        self.n_gate_changed = 0
        self.last: Dict[str, torch.Tensor] = {}
        self.handles = [
            neuron.register_forward_hook(self._neuron),
            hidden1.h.register_forward_hook(self._lateral),
            hidden1.ff.register_forward_hook(self._ff),
            hidden1.fb.register_forward_hook(self._fb),
            hidden1.register_forward_hook(self._layer),
        ]

    def begin(self, idx: torch.Tensor, hw: int) -> None:
        self.idx = idx
        self.hw2 = hw * hw
        for v in self.lists.values():
            v.clear()
        self.m = None
        self.gate_src = None
        self.last = {}

    def remove(self) -> None:
        for h in self.handles:
            h.remove()

    def _g(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach()
        if x.numel() != self.hw2:
            raise RuntimeError("seam map has %d elements, expected %d"
                               % (x.numel(), self.hw2))
        return x.reshape(-1).index_select(0, self.idx).float()

    def _neuron(self, _mod, inp, out):
        p = inp[0]
        self.lists["P"].append(self._g(p))
        self.lists["Y"].append(self._g(out))
        self.lists["NA"].append((out.detach() > 0).sum())
        self.last["pre"] = p.detach()
        self.last["y1"] = out.detach()

    def _lateral(self, _mod, _inp, out):
        self.lists["L"].append(self._g(out))
        self.last["h"] = out.detach()

    def _ff(self, _mod, _inp, out):
        self.lists["F"].append(self._g(out))

    def _fb(self, _mod, _inp, out):
        self.lists["A"].append(self._g(out))

    def _layer(self, _mod, inp, out):
        _y, vip, som = out
        self.lists["VIP"].append(self._g(vip))
        self.lists["SOM"].append(self._g(som))
        cur = inp[0]
        if self.m is None:
            self.gate_src = cur
            self.m = self._g(phi(cur.detach()))       # the model's own gate on its own input
        elif cur is not self.gate_src and not torch.equal(cur, self.gate_src):
            self.n_gate_changed += 1

    def aligned(self) -> bool:
        n = {len(v) for v in self.lists.values()}
        return len(n) == 1 and next(iter(n)) > 0

    def stacks(self) -> Dict[str, torch.Tensor]:
        st = {k: torch.stack(v) for k, v in self.lists.items()}
        st["m"] = self.m
        for v in self.lists.values():
            v.clear()
        return st


# per-scene reduction on the device. masked mean / quantiles along dim 1, nan where the mask is empty
def _mmean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mf = mask.to(x.dtype)
    return (x * mf).sum(1) / mf.sum(1)


def _mq(x: torch.Tensor, mask: torch.Tensor, qs) -> torch.Tensor:
    v = torch.where(mask, x, torch.full_like(x, float("nan")))
    return torch.nanquantile(v, torch.tensor(qs, dtype=x.dtype, device=x.device), dim=1)


def _gat(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return x.gather(1, idx[:, None]).squeeze(1)


@torch.no_grad()
def reduce_scene(S: Dict[str, torch.Tensor], geo: Geometry, cst: Dict) -> Dict:
    P, Y, L, Fv, A, VIP, SOM = (S[k] for k in SeamRecorder.KEYS)
    m = S["m"]
    T, U = P.shape
    dev = P.device
    if T < 2:
        raise RuntimeError("trial ran %d iterations, the loop minimum is 6" % T)
    t_sub = cst["t_sub"]
    K = torch.round(Y * float(t_sub)).to(torch.int64)
    act = K >= 1

    # host: core, carriers, distance along the curve (one small transfer)
    hm = torch.stack([K[0].to(m.dtype), m]).cpu().numpy()
    k0_host, m_host = hm[0], hm[1]
    K0 = geo.BT & (k0_host >= 1)
    CT = geo.BT & (m_host >= CARRIER_M)
    CD = geo.BD & (m_host >= CARRIER_M)
    d_host = bfs_distance(CT | K0, K0, geo.nb)

    def tt(a, dt):
        return torch.as_tensor(a, dtype=dt, device=dev)

    CTd, CDd, K0d, BTd, BDd = (tt(x, torch.bool) for x in (CT, CD, K0, geo.BT, geo.BD))
    d = tt(d_host, torch.int64)
    elT, elD = tt(geo.elT, torch.int64), tt(geo.elD, torch.int64)
    nb = tt(geo.nb, torch.int64)
    interior = tt(geo.interior, torch.bool)
    W = cst["w_vn"].to(dev)
    tix = torch.arange(T, device=dev)
    nan = float("nan")

    Kp = torch.cat([K, K.new_zeros(T, 2)], 1)
    Yp = torch.cat([Y, Y.new_zeros(T, 2)], 1)
    Knb = Kp[:, nb]  # (T, U, 4)
    actnb = Knb >= 1

    def nb_any(X: torch.Tensor) -> torch.Tensor:
        # u has a neighbour set in X; symmetric, so also "u neighbours some unit of X"
        Xp = torch.cat([X, X.new_zeros(X.shape[0], 2)], 1)
        return Xp[:, nb].any(-1)

    # drive in floor units. with c = gain*m/floor: rho = relu(c(F-1+A) + c*L) while A + L <= 1; above 1 VIP saturates
    rho = cst["gain"] * F.relu(P) / cst["fl"]  # I / floor, I = gain * relu(pre)
    c = cst["gain"] * m / cst["fl"]
    bn = Fv - 1.0 + A  # non-lateral baseline, pre units
    b = c * bn
    bF = c * (Fv - 1.0)
    bA = c * A
    lam = c * L
    vipsat = (A + L) > 1.0
    eps = c * cst["w_min"] / 12.0

    # identities
    dI1 = (P - (Fv - SOM) * m).abs()
    dI2 = (VIP - torch.clamp(A + L, max=1.0)).abs()
    som_bad = SOM != F.relu(1.0 - VIP)
    Lexp = torch.zeros_like(L)
    Lexp[1:] = (Yp[:-1][:, nb] * W).sum(-1)
    dI3 = (L - Lexp).abs()
    rho64 = rho.double().unsqueeze(-1)
    edges = cst["edges"].to(dev)
    kexp = (rho64 >= edges).sum(-1)
    mis = kexp != K
    near = ((rho64 - edges).abs() <= TOL_I4_EDGE * edges).any(-1)
    split = torch.where(vipsat, c * F.relu(Fv), F.relu(b + lam))
    dI5 = (rho - split).abs()

    # fronts
    finite = d < BIG
    CTf = CTd & finite
    Dt = torch.where(act & CTf[None], d[None], d.new_full((), -1)).max(1).values
    prevD = torch.cat([Dt.new_full((1,), -2), torch.cummax(Dt, 0).values[:-1]])
    uadv = Dt > prevD
    uadv[0] = False
    nT, nD = geo.len_t, geo.len_d
    OT = F.one_hot(elT.clamp(min=0), 7).to(P.dtype) * (CTd & (elT >= 0))[:, None].to(P.dtype)
    OD = F.one_hot(elD.clamp(min=0), 7).to(P.dtype) * (CDd & (elD >= 0))[:, None].to(P.dtype)
    ceT = act.to(P.dtype) @ OT  # (T, 7) active carriers per target element
    ceD = act.to(P.dtype) @ OD
    occT, occD = ceT[:, :nT] > 0, ceD[:, :nD] > 0
    jT, jD = torch.arange(nT, device=dev), torch.arange(nD, device=dev)
    f_any = torch.where(occT, jT, -1).max(1).values
    f = torch.cumprod(occT.to(torch.int64), 1).sum(1) - 1
    fD_any = torch.where(occD, jD, -1).max(1).values
    prevf = torch.cat([f.new_full((1,), -2), torch.cummax(f, 0).values[:-1]])
    eadv = f > prevf
    eadv[0] = False
    first_el_T = torch.where(occT.any(0), occT.to(P.dtype).argmax(0), -1)
    first_el_D = torch.where(occD.any(0), occD.to(P.dtype).argmax(0), -1)

    # the tip: receivers at t, senders at index t - 1
    actp, Kpr, actnbp, Knbp = act[:-1], K[:-1], actnb[:-1], Knb[:-1]
    dp = torch.cat([d, d.new_full((2,), BIG)])
    dnb = dp[nb]
    pred = actnbp & (dnb < BIG)[None] & ((dnb + 1) == d[:, None])[None]
    V = CTf[None] & ~actp & pred.any(-1)
    maxdV = torch.where(V, d[None], d.new_full((), -1)).max(1).values
    R = V & (d[None] == maxdV[:, None])
    ns = actnbp.sum(-1)
    Qs = Knbp.sum(-1)
    ss = Knbp.max(-1).values
    tip_ahead = (V.any(1)) & (maxdV == Dt[:-1] + 1)  # the tip lies one step beyond the front
    Smask = actp & nb_any(R)
    s_tip = torch.where(Smask, Kpr, 0).max(1).values
    n_tip_send = Smask.sum(1)
    core_only = (n_tip_send > 0) & ~(Smask & ~K0d[None]).any(1)
    send_khist = (F.one_hot(Kpr.clamp(0, K_MAX), K_MAX + 1) * Smask[..., None]).sum(1)
    fire = act[1:]
    Rfire = R & fire
    n_rec, n_rec_fire = R.sum(1), Rfire.sum(1)
    has = n_rec > 0
    rho1, b1, bF1, bA1, lam1, bn1 = rho[1:], b[1:], bF[1:], bA[1:], lam[1:], bn[1:]
    vs1 = vipsat[1:]
    ninf = torch.full_like(rho1, float("-inf"))
    lead = torch.where(R, rho1, ninf).argmax(1)
    Sfire = actp & nb_any(Rfire)
    s_pre_fire = torch.where(Sfire, Kpr, 0).max(1).values
    hasf = n_rec_fire > 0
    flead = torch.where(Rfire, rho1, ninf).argmax(1)
    VD = CDd[None] & ~actp & actnbp.any(-1)
    SD = actp & nb_any(VD)
    send_repeat = torch.zeros(T - 1, dtype=torch.bool, device=dev)  # row t: y1_{t-1} == y1_{t-2} on U
    if T > 2:
        send_repeat[1:] = (Y[1:-1] == Y[:-2]).all(1)
    TMd, DMd = tt(geo.TM, torch.bool), tt(geo.DM, torch.bool)
    n_act_U = act.sum(1)
    n_act_outU = S["NA"].to(torch.int64) - n_act_U

    def fz(x, ok):
        return torch.where(ok, x.to(P.dtype), torch.full_like(x, nan, dtype=P.dtype))

    def iz(x, ok):
        return torch.where(ok, x.to(P.dtype), torch.full_like(x, -1, dtype=P.dtype))

    rq = _mq(rho1, R, QUANTS)
    cols_tip = {
        "n_tip_send": n_tip_send,
        "tip_send_rho_q50": _mq(rho[:-1], Smask, (0.5,))[0],
        "tip_send_F": _mmean(Fv[:-1], Smask), "tip_send_A": _mmean(A[:-1], Smask),
        "tip_send_L": _mmean(L[:-1], Smask), "tip_send_VIP": _mmean(VIP[:-1], Smask),
        "tip_send_SOM": _mmean(SOM[:-1], Smask),
        "s_tip": s_tip, "core_only": core_only,
        "n_rec": n_rec, "n_rec_fire": n_rec_fire,
        "rec_Q_q50": _mq(Qs.to(P.dtype), R, (0.5,))[0],
        "rec_Q_max": torch.where(R, Qs, -1).max(1).values,
        "rec_rho_q10": rq[0], "rec_rho_q50": rq[1], "rec_rho_q90": rq[2],
        "rec_F": _mmean(Fv[1:], R), "rec_A": _mmean(A[1:], R), "rec_L": _mmean(L[1:], R),
        "rec_VIP": _mmean(VIP[1:], R), "rec_SOM": _mmean(SOM[1:], R), "rec_b": _mmean(b1, R),
        "rec_lam": _mmean(lam1, R), "rec_vipsat": (R & vs1).sum(1),
        "lead_u": iz(lead, has), "lead_d": iz(d[lead], has), "lead_ns": iz(_gat(ns, lead), has),
        "lead_Q": iz(_gat(Qs, lead), has), "lead_s": iz(_gat(ss, lead), has),
        "lead_rho": fz(_gat(rho1, lead), has), "lead_bn": fz(_gat(bn1, lead), has),
        "lead_b": fz(_gat(b1, lead), has), "lead_bF": fz(_gat(bF1, lead), has),
        "lead_bA": fz(_gat(bA1, lead), has), "lead_lam": fz(_gat(lam1, lead), has),
        "lead_vipsat": iz(_gat(vs1, lead), has), "lead_m": fz(m[lead], has),
        "lead_eps": fz(eps[lead], has), "lead_k": iz(_gat(K[1:], lead), has),
        "s_pre_fire": s_pre_fire,
        "fl_u": iz(flead, hasf), "fl_ns": iz(_gat(ns, flead), hasf), "fl_Q": iz(_gat(Qs, flead), hasf),
        "fl_rho": fz(_gat(rho1, flead), hasf), "fl_bn": fz(_gat(bn1, flead), hasf),
        "fl_b": fz(_gat(b1, flead), hasf), "fl_eps": fz(eps[flead], hasf),
        "fl_vipsat": iz(_gat(vs1, flead), hasf),
        "nD_rec": VD.sum(1), "D_rec_rho_q50": _mq(rho1, VD, (0.5,))[0],
        "D_rec_F": _mmean(Fv[1:], VD), "D_rec_A": _mmean(A[1:], VD), "D_rec_L": _mmean(L[1:], VD),
        "nD_send": SD.sum(1), "D_send_kmax": torch.where(SD, Kpr, 0).max(1).values,
        "tip_ahead": tip_ahead, "send_repeat": send_repeat,
    }
    for j in range(1, K_MAX + 1):
        cols_tip["tip_send_k%d" % j] = send_khist[:, j]
    nsh = (F.one_hot(ns.clamp(0, NS_MAX), NS_MAX + 1) * R[..., None]).sum(1)
    for j in range(1, NS_MAX + 1):
        cols_tip["rec_ns%d" % j] = nsh[:, j]

    tab = torch.full((T, len(ITER_COLS)), nan, dtype=P.dtype, device=dev)
    zero_tip = {"n_tip_send", "s_tip", "core_only", "n_rec", "n_rec_fire", "rec_vipsat", "s_pre_fire",
                "nD_rec", "nD_send", "D_send_kmax", "tip_ahead", "send_repeat"} \
        | {"tip_send_k%d" % j for j in range(1, K_MAX + 1)} \
        | {"rec_ns%d" % j for j in range(1, NS_MAX + 1)}
    for kname in zero_tip:
        tab[0, IC[kname]] = 0.0
    for kname in ("lead_u", "lead_d", "lead_ns", "lead_Q", "lead_s", "lead_vipsat", "lead_k", "fl_u",
                  "fl_ns", "fl_Q", "fl_vipsat", "rec_Q_max"):
        tab[0, IC[kname]] = -1.0
    for kname, v in cols_tip.items():
        tab[1:, IC[kname]] = v.to(P.dtype)
    tab[:, IC["t"]] = tix.to(P.dtype)
    tab[:, IC["D"]] = Dt.to(P.dtype)
    tab[:, IC["f"]] = f.to(P.dtype)
    tab[:, IC["f_any"]] = f_any.to(P.dtype)
    tab[:, IC["fD_any"]] = fD_any.to(P.dtype)
    tab[:, IC["n_act_CT"]] = (act & CTd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_BT"]] = (act & BTd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_CD"]] = (act & CDd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_BD"]] = (act & BDd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_U"]] = n_act_U.to(P.dtype)
    tab[:, IC["n_act_TM"]] = (act & TMd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_DM"]] = (act & DMd[None]).sum(1).to(P.dtype)
    tab[:, IC["n_act_outU"]] = n_act_outU.to(P.dtype)
    tab[:, IC["uadv"]] = uadv.to(P.dtype)
    tab[:, IC["eadv"]] = eadv.to(P.dtype)
    for j in range(7):
        tab[:, IC["ceT%d" % j]] = ceT[:, j]
        tab[:, IC["ceD%d" % j]] = ceD[:, j]

    # tip receiver rows
    ri, ru = R.nonzero(as_tuple=True)
    rec = torch.stack([
        torch.zeros_like(ri, dtype=P.dtype), (ri + 1).to(P.dtype), rho1[ri, ru], Fv[1:][ri, ru],
        A[1:][ri, ru], L[1:][ri, ru], VIP[1:][ri, ru], SOM[1:][ri, ru], m[ru], b1[ri, ru], bF1[ri, ru],
        bA1[ri, ru], lam1[ri, ru], vs1[ri, ru].to(P.dtype), ns[ri, ru].to(P.dtype),
        Qs[ri, ru].to(P.dtype), ss[ri, ru].to(P.dtype), K[1:][ri, ru].to(P.dtype)], 1)

    # first spike table
    in_fs = CTd & actnb.any(-1).any(0)
    hasfire = act.any(0)
    tf = torch.where(hasfire, act.to(P.dtype).argmax(0), torch.full_like(d, -1))
    tg = torch.where(hasfire, tf, torch.full_like(d, T - 1))
    tm1 = (tg - 1).clamp(min=0)
    ns_full, Q_full, s_full = actnb.sum(-1), Knb.sum(-1), Knb.max(-1).values
    pre_ok = tg >= 1

    def at_tg(X):
        return X.gather(0, tg[None]).squeeze(0)

    def at_tm1(X):
        return torch.where(pre_ok, X.gather(0, tm1[None]).squeeze(0), torch.full_like(tg, -1))

    tip_halt = R[T - 2]
    fu = in_fs.nonzero(as_tuple=True)[0]
    fs = torch.stack([
        torch.zeros_like(fu, dtype=P.dtype), tt(geo.rows, torch.int64)[fu].to(P.dtype),
        tt(geo.cols, torch.int64)[fu].to(P.dtype), elT[fu].to(P.dtype), d[fu].to(P.dtype), m[fu],
        tf[fu].to(P.dtype), at_tg(K)[fu].to(P.dtype), at_tg(rho)[fu], at_tg(bn)[fu], at_tg(bF)[fu],
        at_tg(bA)[fu], at_tg(lam)[fu], at_tg(vipsat)[fu].to(P.dtype), at_tm1(ns_full)[fu].to(P.dtype),
        at_tm1(s_full)[fu].to(P.dtype), at_tm1(Q_full)[fu].to(P.dtype), tip_halt[fu].to(P.dtype),
        eps[fu], K0d[fu].to(P.dtype)], 1)

    # scalars
    t_L = (uadv.to(torch.int64) * tix).max()
    kchg = ((K[1:] != K[:-1]) & Smask[T - 2][None]).any(1)
    n_kchg_W = (kchg & (tix[1:] > t_L)).sum()
    seen = ~act[1:] & (rho[1:] < 1.0) & actnbp.any(-1)
    first_seen = torch.where(seen.any(0), seen.to(P.dtype).argmax(0) + 1, torch.full_like(d, BIG))
    firing = act & (rho >= 1.0)
    last_fire = torch.where(firing.any(0), (firing.to(torch.int64) * tix[:, None]).max(0).values,
                            torch.full_like(d, -1))
    stf = (CTf & (d >= 2) & (first_seen < last_fire)).sum()
    everact = act.any(0)
    posL = (L > 0) & BTd[None]
    fnew = posL & (posL.to(torch.int64).cumsum(0) == 1)
    anyrow = fnew.any(1)
    stall_tp = torch.where(anyrow.any(), (anyrow.to(torch.int64) * tix).max(), torch.tensor(-1, device=dev))
    k0 = K[0][K0d]
    rmask = torch.zeros_like(act)
    rmask[1:] = R | VD
    sc = torch.stack([
        torch.tensor(float(T * U), device=dev, dtype=torch.float64),
        (dI1 > TOL_I1).sum().double(), dI1.max().double(),
        (dI2 > TOL_I2).sum().double(), dI2.max().double(), som_bad.sum().double(),
        (interior.sum() * T).double(), ((dI3 > TOL_I3) & interior[None]).sum().double(),
        torch.where(interior[None], dI3, torch.zeros_like(dI3)).max().double(),
        rmask.sum().double(), ((dI3 > TOL_I3) & rmask).sum().double(),
        torch.where(rmask, dI3, torch.zeros_like(dI3)).max().double(),
        torch.tensor(float(T * U), device=dev, dtype=torch.float64), mis.sum().double(),
        (mis & ~near).sum().double(),
        torch.tensor(float(T * U), device=dev, dtype=torch.float64), (dI5 > TOL_I5).sum().double(),
        dI5.max().double(),
        t_L.double(), n_kchg_W.double(), (Y[-1] == Y[-2]).all().double(), stf.double(),
        (everact & BTd).sum().double(), (everact & BTd & (m < CARRIER_M)).sum().double(),
        (CTf & (elT == nT - 1)).any().double(), stall_tp.double(),
        torch.tensor(float(k0.numel()), device=dev, dtype=torch.float64),
        (k0.min() if k0.numel() else torch.tensor(-1, device=dev)).double(),
        (k0.max() if k0.numel() else torch.tensor(-1, device=dev)).double(),
        CTd.sum().double(), CDd.sum().double(), (K0d & (elT != 0)).sum().double()])
    if sc.numel() != len(SCALARS):
        raise RuntimeError("scalar vector has %d entries for %d names" % (sc.numel(), len(SCALARS)))

    out = {
        "tab": tab.cpu().numpy(), "rec": rec.cpu().numpy(), "fs": fs.cpu().numpy(),
        "sc": sc.cpu().numpy(),
        "first_el": torch.cat([first_el_T, first_el_D]).cpu().numpy(),
    }
    out["m_BT"] = m_host[geo.BT]
    return out


TRIAL_COLS = ("seed", "index", "outcome", "n_steps", "len", "t_L", "t_H", "reached_end", "stalled",
              "f_halt", "D_halt", "max_D", "n_unit_adv", "n_unit_adv_beyond_core", "n_elem_adv",
              "n_iter_ahead_of_gap", "stall_step_target_path", "capped", "fixed_point_U", "k0_size",
              "k0_kmin", "k0_kmax", "n_carrier_T", "n_carrier_D", "connected", "n_silent_then_fire_d2",
              "has_tip_H", "core_only_H", "s_H", "n_tip_send_H", "lead_row", "lead_col", "lead_d",
              "lead_ns", "lead_Q", "lead_s", "lead_rho", "lead_bn", "lead_b", "lead_bF", "lead_bA",
              "lead_lam", "lead_vipsat", "lead_m", "lead_eps", "lead_k", "n_sender_k_changes_W",
              "fD_any_halt", "n_struct_violations", "f_any_halt", "k0_out_cue", "act_CT_sum", "act_TM_sum",
              "act_outU_max", "tip_ahead_H")
TRIAL_FLOAT = {"lead_rho", "lead_bn", "lead_b", "lead_bF", "lead_bA", "lead_lam", "lead_m", "lead_eps"}


def trial_record(seed: int, idx: int, outcome: int, red: Dict, geo: Geometry, t_max: int) -> Tuple[Dict, Dict]:
    tab, sc = red["tab"], red["sc"]
    T = tab.shape[0]
    tH = T - 1
    Dc = tab[:, IC["D"]]
    fc = tab[:, IC["f"]]
    uad = tab[:, IC["uadv"]] > 0.5
    ead = tab[:, IC["eadv"]] > 0.5
    h = tab[tH]
    t_L = int(sc[SC["t_L"]])
    ue_t = np.flatnonzero(uad)
    ee_t = np.flatnonzero(ead)
    viol = 0
    if ue_t.size and (np.any(np.diff(Dc[ue_t]) <= 0) or int(ue_t[-1]) != t_L):
        viol += 1
    if not ue_t.size and t_L != 0:
        viol += 1
    if ee_t.size and np.any(np.diff(fc[ee_t]) <= 0):
        viol += 1
    if not (0 <= t_L <= tH):
        viol += 1
    beyond = uad & (tab[:, IC["n_rec"]] > 0) & (tab[:, IC["core_only"]] < 0.5)
    has_tip = h[IC["n_rec"]] > 0
    capped = int(T >= t_max)
    if not capped and sc[SC["fixed_point_U"]] < 0.5:
        viol += 1
    lu = int(h[IC["lead_u"]])
    r = {
        "seed": seed, "index": idx, "outcome": outcome, "n_steps": T, "len": geo.len_t,
        "t_L": t_L, "t_H": tH, "reached_end": int(fc[tH] == geo.len_t - 1),
        "stalled": int(fc[tH] < geo.len_t - 1), "f_halt": int(fc[tH]), "D_halt": int(Dc[tH]),
        "max_D": int(Dc.max()), "n_unit_adv": int(uad.sum()), "n_unit_adv_beyond_core": int(beyond.sum()),
        "n_elem_adv": int(ead.sum()),
        "n_iter_ahead_of_gap": int((tab[:, IC["f_any"]] > fc).sum()),
        "stall_step_target_path": int(sc[SC["stall_tp"]]), "capped": capped,
        "fixed_point_U": int(sc[SC["fixed_point_U"]]), "k0_size": int(sc[SC["k0_size"]]),
        "k0_kmin": int(sc[SC["k0_kmin"]]), "k0_kmax": int(sc[SC["k0_kmax"]]),
        "n_carrier_T": int(sc[SC["n_CT"]]), "n_carrier_D": int(sc[SC["n_CD"]]),
        "connected": int(sc[SC["connected"]]), "n_silent_then_fire_d2": int(sc[SC["silent_then_fire_d2"]]),
        "has_tip_H": int(has_tip), "core_only_H": int(h[IC["core_only"]] > 0.5),
        "s_H": int(h[IC["s_tip"]]), "n_tip_send_H": int(h[IC["n_tip_send"]]),
        "lead_row": int(geo.rows[lu]) if has_tip else -1, "lead_col": int(geo.cols[lu]) if has_tip else -1,
        "n_sender_k_changes_W": int(sc[SC["n_kchg_W"]]), "fD_any_halt": int(h[IC["fD_any"]]),
        "n_struct_violations": viol, "f_any_halt": int(h[IC["f_any"]]), "k0_out_cue": int(sc[SC["k0_out_cue"]]),
        "act_CT_sum": int(tab[:, IC["n_act_CT"]].sum()), "act_TM_sum": int(tab[:, IC["n_act_TM"]].sum()),
        "act_outU_max": int(tab[:, IC["n_act_outU"]].max()), "tip_ahead_H": int(h[IC["tip_ahead"]] > 0.5),
    }
    for k in ("lead_d", "lead_ns", "lead_Q", "lead_s", "lead_vipsat", "lead_k"):
        r[k] = int(h[IC[k]])
    for k in ("lead_rho", "lead_bn", "lead_b", "lead_bF", "lead_bA", "lead_lam", "lead_m", "lead_eps"):
        r[k] = float(h[IC[k]])
    ev = {"uadv": np.stack([ue_t, Dc[ue_t]], 1).astype(np.int16) if ue_t.size else np.zeros((0, 2), np.int16),
          "eadv": np.stack([ee_t, fc[ee_t]], 1).astype(np.int16) if ee_t.size else np.zeros((0, 2), np.int16)}
    return r, ev


# pooled counts from the per-iteration tables
def _bclass(bn: np.ndarray, eps_raw: np.ndarray, vs: np.ndarray) -> np.ndarray:
    # 0 |b| < eps, 1 b <= -eps, 2 b >= eps, 3 vip saturated
    out = np.where(np.abs(bn) < eps_raw, 0, np.where(bn <= -eps_raw, 1, 2))
    return np.where(vs > 0.5, 3, out)


def advance_counts(tabs: List[np.ndarray], reached: List[int], w_min: float) -> Dict:
    # unit advances (new max of D) at t >= 1 by tip class; beyond the core also s_pre and the
    # firing lead's n_s, Q and b class
    def empty():
        return {"n_unit_adv": 0, "no_tip": 0, "core_only": 0, "beyond_core": 0,
                "s_pre_hist": [0] * (K_MAX + 1), "fl_ns_hist": [0] * (NS_MAX + 1),
                "fl_Q_hist": [0] * (Q_MAX + 1), "fl_bclass_hist": [0, 0, 0, 0]}
    out = {"all": empty(), "reached_end": empty(), "stalled": empty()}
    eps_raw = w_min / 12.0
    for tab, re in zip(tabs, reached):
        uad = tab[1:, IC["uadv"]] > 0.5
        if not uad.any():
            continue
        rows = tab[1:][uad]
        has = rows[:, IC["n_rec"]] > 0
        co = rows[:, IC["core_only"]] > 0.5
        bey = rows[has & ~co]
        for key in ("all", "reached_end" if re else "stalled"):
            o = out[key]
            o["n_unit_adv"] += int(uad.sum())
            o["no_tip"] += int((~has).sum())
            o["core_only"] += int((has & co).sum())
            o["beyond_core"] += int(bey.shape[0])
            sp = bey[:, IC["s_pre_fire"]].astype(np.int64)
            for v in np.clip(sp, 0, K_MAX):
                o["s_pre_hist"][int(v)] += 1
            fired = bey[sp >= 1]
            for v in np.clip(fired[:, IC["fl_ns"]].astype(np.int64), 0, NS_MAX):
                o["fl_ns_hist"][int(v)] += 1
            for v in np.clip(fired[:, IC["fl_Q"]].astype(np.int64), 0, Q_MAX):
                o["fl_Q_hist"][int(v)] += 1
            bc = _bclass(fired[:, IC["fl_bn"]], eps_raw, fired[:, IC["fl_vipsat"]])
            for v in bc:
                o["fl_bclass_hist"][int(v)] += 1
    return out


def tip_advance_counts(tabs: List[np.ndarray]) -> Dict:
    # (trial, t) pairs with a tip not core-only: advance at t by s_tip(t-1), by lead n_s (1, 2, >=3), by Q
    # tables are [value][advanced 0/1], by_lead_ns is [n_s][s][advanced]
    by_s = [[0, 0] for _ in range(K_MAX + 1)]
    by_ns = [[[0, 0] for _ in range(K_MAX + 1)] for _ in range(3)]
    by_Q = [[0, 0] for _ in range(Q_MAX + 1)]
    by_s_strict = [[0, 0] for _ in range(K_MAX + 1)]
    n = n_behind = n_repeat = 0
    for tab in tabs:
        rows = tab[1:]
        ok = (rows[:, IC["n_rec"]] > 0) & (rows[:, IC["core_only"]] < 0.5)
        rows = rows[ok]
        n += rows.shape[0]
        adv = (rows[:, IC["n_rec_fire"]] > 0).astype(np.int64)
        s = np.clip(rows[:, IC["s_tip"]].astype(np.int64), 0, K_MAX)
        nsl = np.clip(rows[:, IC["lead_ns"]].astype(np.int64), 1, 3) - 1
        q = np.clip(rows[:, IC["lead_Q"]].astype(np.int64), 0, Q_MAX)
        ahead = rows[:, IC["tip_ahead"]] > 0.5
        rep = rows[:, IC["send_repeat"]] > 0.5
        n_behind += int((~ahead).sum())
        n_repeat += int(rep.sum())
        for a, sv, nv, qv, ah, rp in zip(adv, s, nsl, q, ahead, rep):
            by_s[sv][a] += 1
            by_ns[nv][sv][a] += 1
            by_Q[qv][a] += 1
            if ah and not rp:
                by_s_strict[sv][a] += 1
    # strict: tip ahead of the front, sender state not repeated
    return {"n_pairs": n, "by_s": by_s, "by_lead_ns": by_ns, "by_lead_Q": by_Q,
            "n_pairs_tip_behind_front": n_behind, "n_pairs_sender_state_repeated": n_repeat,
            "by_s_tip_ahead_state_new": by_s_strict}


def first_spike_counts(fss: List[np.ndarray]) -> Dict:
    # first spikes at t >= 1 outside the core, max sender spike count at t-1 (0 = no active neighbour)
    h = [0] * (K_MAX + 1)
    n_never = n_t0 = 0
    for fs in fss:
        if not fs.size:
            continue
        tf = fs[:, FC["t_first"]].astype(np.int64)
        core = fs[:, FC["in_core"]] > 0.5
        n_never += int((tf < 0).sum())
        n_t0 += int(((tf == 0) | (core & (tf > 0))).sum())
        keep = (tf > 0) & ~core
        for v in np.clip(fs[keep, FC["s"]].astype(np.int64), 0, K_MAX):
            h[int(v)] += 1
    return {"s_hist": h, "n_never_fired": n_never, "n_fired_at_t0_or_core": n_t0}


# profiles
def _qs(x: np.ndarray) -> List[Optional[float]]:
    x = x[np.isfinite(x)]
    if not x.size:
        return [None, None, None]
    return [float(v) for v in np.quantile(x, QUANTS)]


def _mean(x: np.ndarray) -> Optional[float]:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def profile_row(it: np.ndarray, rr: np.ndarray) -> Dict:
    out = {"n_trial_iters": int(it.shape[0]),
           "n_trials": int(np.unique(it[:, IC["trial"]]).size) if it.size else 0,
           "n_with_tip": int((it[:, IC["n_rec"]] > 0).sum()),
           "n_core_only": int((it[:, IC["core_only"]] > 0.5).sum()),
           "n_tip_send": int(np.nansum(it[:, IC["n_tip_send"]])),
           "tip_send_k_hist": [0] + [int(np.nansum(it[:, IC["tip_send_k%d" % j]])) for j in range(1, K_MAX + 1)],
           "n_rec": int(rr.shape[0]), "n_rec_fire": int((rr[:, RX["k"]] >= 1).sum()) if rr.size else 0,
           "n_s_hist": [int(v) for v in np.bincount(np.clip(rr[:, RX["ns"]].astype(np.int64), 0, NS_MAX),
                                                     minlength=NS_MAX + 1)] if rr.size else [0] * (NS_MAX + 1),
           "Q_hist": [int(v) for v in np.bincount(np.clip(rr[:, RX["Q"]].astype(np.int64), 0, Q_MAX),
                                                   minlength=Q_MAX + 1)] if rr.size else [0] * (Q_MAX + 1),
           "rho_q10_q50_q90": _qs(rr[:, RX["rho"]]) if rr.size else [None, None, None],
           "vipsat": int((rr[:, RX["vipsat"]] > 0.5).sum()) if rr.size else 0,
           "distractor_active_carriers": int(np.nansum(it[:, IC["n_act_CD"]])),
           "distractor_receivers": int(np.nansum(it[:, IC["nD_rec"]]))}
    out["means"] = {k: (_mean(rr[:, RX[k]]) if rr.size else None)
                    for k in ("F", "A", "L", "VIP", "SOM", "m", "b", "bF", "bA", "lam")}
    return out


def build_profiles(tabs: List[np.ndarray], recs: List[np.ndarray], trials: List[Dict]) -> Dict:
    it = np.concatenate(tabs, 0)
    rr = np.concatenate(recs, 0) if recs else np.zeros((0, len(REC_COLS)), np.float32)
    ikey = it[:, IC["trial"]].astype(np.int64) * KEY_T + it[:, IC["t"]].astype(np.int64)
    rkey = rr[:, RX["trial"]].astype(np.int64) * KEY_T + rr[:, RX["t"]].astype(np.int64)
    by_t = []
    t_it = it[:, IC["t"]].astype(np.int64)
    t_rr = rr[:, RX["t"]].astype(np.int64)
    for t in range(int(t_it.max()) + 1):
        row = profile_row(it[t_it == t], rr[t_rr == t])
        row["t"] = t
        by_t.append(row)

    def sel_rows(keys: np.ndarray) -> Dict:
        return profile_row(it[np.isin(ikey, keys)], rr[np.isin(rkey, keys)])

    after = []
    for lag in range(LAG_AFTER + 1):
        keys = np.array([g * KEY_T + tr["t_L"] + lag for g, tr in enumerate(trials)
                         if tr["stalled"] and tr["t_L"] + lag <= tr["t_H"]], dtype=np.int64)
        row = sel_rows(keys)
        row["lag"] = lag
        after.append(row)
    adv_t = []
    for g, tab in enumerate(tabs):
        ok = (tab[:, IC["uadv"]] > 0.5) & (tab[:, IC["n_rec"]] > 0) & (tab[:, IC["core_only"]] < 0.5)
        adv_t += [(g, int(t)) for t in np.flatnonzero(ok)]
    before = []
    for lag in range(-LAG_BEFORE, 1):
        keys = np.array([g * KEY_T + t + lag for g, t in adv_t if t + lag >= 1], dtype=np.int64)
        row = sel_rows(keys)
        row["lag"] = lag
        before.append(row)
    # one list per field, one entry per row
    return {"by_t": _columnar(by_t), "after_last_advance_stalled": _columnar(after),
            "before_advance_beyond_core": _columnar(before)}


@torch.no_grad()
def measure_arm_perstep(seed: int, n: int, device: str, *, cfg: SpikingLoopConfig, gain: float,
                        fl: float, edges: List[float]) -> Dict:
    # one point, one seed, scored as measure_arm scores it
    net = build_transplant_net(seed, device)
    loop = net.sidecar
    loop.stateless_y1 = False
    loop.stateless_y2 = False
    loop.horiz_off = False
    neuron = LIFNeuronGain(cfg, current_gain=float(gain))
    loop.hidden1.neuron = neuron.to(device)
    if loop.hidden1.orient_gate is not False or getattr(net, "cell", None) is not None \
            or getattr(loop, "fixed_iters", None) is not None or not loop.hidden1.has_feedback:
        raise SystemExit("loop not on its default path (orient gate, cell, fixed iters or feedback)")
    t_sub = int(cfg.lif_n_steps)
    w4 = loop.hidden1.h.weight.detach()
    if tuple(w4.shape) != (1, 1, 3, 3):
        raise SystemExit("hidden1.h kernel shape %s, expected (1, 1, 3, 3)" % (tuple(w4.shape),))
    w = w4[0, 0].float().cpu()
    off_cross = float(w[1, 1].abs() + w[0, 0].abs() + w[0, 2].abs() + w[2, 0].abs() + w[2, 2].abs())
    w_vn = torch.tensor([float(w[1 + d_r, 1 + d_c]) for d_r, d_c in VON_NEUMANN], dtype=torch.float32)
    cst = {"t_sub": t_sub, "gain": float(gain), "fl": float(fl), "w_vn": w_vn,
           "w_min": float(w_vn.min()), "edges": torch.tensor(edges, dtype=torch.float64)}
    t_max = int(loop.t_max)
    rec = SeamRecorder(loop.hidden1, neuron)

    trials: List[Dict] = []
    tabs: List[np.ndarray] = []
    recs: List[np.ndarray] = []
    fss: List[np.ndarray] = []
    events: List[Dict] = []
    first_el: List[np.ndarray] = []
    m_bt: List[np.ndarray] = []
    ident = {k: 0.0 for k in SCALARS if k.startswith("I")}
    act_bt = {"n_act_BT_any": 0, "n_act_BT_any_m_lt_half": 0}
    glob_hit = 0
    rest_hit = 0.0
    strict = ties = 0
    n_pre_pos: List[int] = []
    cue_active: List[int] = []
    ring_active: List[int] = []
    ring_hlat_abs: List[float] = []
    ring_hlat_zero: List[int] = []
    no_capture = misaligned = 0
    same_pass = {"index": [], "n_steps": [], "outcome": [], "stall_step_target_path": []}

    stims, _ = make_accuracy_set(n=n, two_tier_solvable=True, seed=HELDOUT_SEED_BASE + seed)
    try:
        with active_render("oriented", ELEM):
            elem = active_elem_px()
            hw = int(loop.grid)
            for idx, s in enumerate(stims):
                geo = Geometry(s, hw, elem)
                rec.begin(torch.as_tensor(geo.flat, device=device), hw)
                q, info = net(rgb_to_input(render(s)).to(device))
                gs = q.shape[-1]
                sel = argmax_to_geometry(int(q.reshape(-1).argmax().item()), gs, elem)
                tgt, dst, cue = tuple(s.target_end), tuple(s.distractor_end), tuple(s.cue)
                glob_hit += int(sel == tgt)
                bt, bd = _block_max(q, tgt, elem), _block_max(q, dst, elem)
                if bt > bd:
                    rest_hit += 1.0; strict += 1; outcome = WIN
                elif bt == bd:
                    rest_hit += 0.5; ties += 1; outcome = TIE
                else:
                    outcome = LOSS

                if "pre" not in rec.last:
                    no_capture += 1
                    continue
                # last-step fields, measure_arm's expressions on host copies
                pre_l = rec.last["pre"].reshape(hw, hw).float().cpu()
                y1_l = rec.last["y1"].reshape(hw, hw).float().cpu()
                hl_l = rec.last["h"].reshape(hw, hw).float().cpu() if "h" in rec.last else torch.zeros_like(y1_l)
                drive_l = float(gain) * torch.clamp(pre_l, min=0.0)
                n_pre_pos.append(int((drive_l > 0).sum().item()))
                blk, ring = block_and_ring_masks(cue, hw, elem)
                cue_active.append(int((y1_l[blk] > 0).sum().item()))
                ring_active.append(int((y1_l[ring] > 0).sum().item()))
                ring_hlat_abs.append(float(hl_l[ring].abs().mean().item()))
                ring_hlat_zero.append(int((hl_l[ring] == 0).all().item()))

                if not rec.aligned() or len(rec.lists["P"]) != int(info["steps"]):
                    misaligned += 1
                    trials.append({"seed": seed, "index": idx, "outcome": outcome, "misaligned": True,
                                   "n_steps": len(rec.lists["P"])})
                    continue
                red = reduce_scene(rec.stacks(), geo, cst)
                g = len(tabs)                       # index among this seed's analysed trials
                tr, ev = trial_record(seed, idx, outcome, red, geo, t_max)
                trials.append(tr)
                red["tab"][:, IC["trial"]] = g
                red["rec"][:, RX["trial"]] = g
                red["fs"][:, FC["trial"]] = g
                tabs.append(red["tab"])
                recs.append(red["rec"])
                fss.append(red["fs"])
                events.append(ev)
                fe = np.full(14, -2, dtype=np.int16)
                fe[:geo.len_t] = red["first_el"][:geo.len_t]
                fe[7:7 + geo.len_d] = red["first_el"][geo.len_t:]
                first_el.append(fe)
                m_bt.append(red["m_BT"])
                for k in ident:
                    v = float(red["sc"][SC[k]])
                    ident[k] = max(ident[k], v) if k.endswith("_max") else ident[k] + v
                for k in act_bt:
                    act_bt[k] += int(red["sc"][SC[k]])
                same_pass["index"].append(idx)
                same_pass["n_steps"].append(tr["n_steps"])
                same_pass["outcome"].append(tr["outcome"])
                same_pass["stall_step_target_path"].append(tr["stall_step_target_path"])
    finally:
        rec.remove()
    ident["gate_input_changed_within_trial"] = rec.n_gate_changed

    m = len(stims)

    def _mn(v):
        v = [x for x in v if x == x]
        return round(sum(v) / len(v), 6) if v else None

    row = {
        "seed": seed, "n": m, "strict_wins": strict, "ties": ties,
        "global_argmax_acc": round(glob_hit / m, 4),
        "endpoint_restricted_acc": round(rest_hit / m, 4),
        "n_pre_positive_mean": _mn(n_pre_pos),
        "cue_block_active_px_mean": _mn(cue_active),
        "cue_ring_active_px_mean": _mn(ring_active),
        "cue_ring_h_lat_abs_mean": _mn(ring_hlat_abs),
        "cue_ring_frac_trials_h_lat_all_zero": _mn(ring_hlat_zero),
        "n_trials_no_capture": no_capture, "n_trials_misaligned": misaligned,
        "lateral_kernel": [[float(x) for x in r] for r in w.tolist()],
        "lateral_kernel_off_cross_abs_sum": off_cross,
        "floor": fl, "identities": ident, "active_B_T_units": act_bt, "loop_t_max": t_max,
    }
    return {"row": row, "trials": trials, "tabs": tabs, "recs": recs, "fss": fss, "events": events,
            "first_el": first_el, "m_bt": m_bt, "w_min": cst["w_min"], "same_pass": same_pass}


def _columns(trials: List[Dict]) -> Dict[str, list]:
    ok = [t for t in trials if not t.get("misaligned")]
    out = {}
    for c in TRIAL_COLS:
        if c in TRIAL_FLOAT:
            out[c] = [(round(float(t[c]), 7) if np.isfinite(t[c]) else None) for t in ok]
        else:
            out[c] = [int(t[c]) for t in ok]
    return out


def run_label(label: str, pt: Dict, seeds: List[int], n: int, device: str) -> Tuple[Dict, Dict, bool]:
    cfg = dc.replace(SpikingLoopConfig(), lif_tau_mem=float(pt["beta"]), lif_v_threshold=float(pt["v_th"]))
    fl = floor_analytic(cfg)
    if abs(fl - float(pt["floor_analytic"])) > 1e-12:
        raise SystemExit("%s: floor %r differs from the plane's %r" % (label, fl, pt["floor_analytic"]))
    gain = float(pt["gain"])
    i_cal = float(pt["calibration_drive_at_this_gain"])
    t_sub = int(cfg.lif_n_steps)
    edges = staircase_edges(float(pt["beta"]), t_sub)
    plane_by_seed = {int(r["seed"]): r for r in pt["per_seed"]}

    outs: List[Dict] = []
    per_seed: Dict[str, Dict] = {}
    repro_rows: List[Dict] = []
    stopped = False
    for sd in seeds:
        t0 = time.time()
        o = measure_arm_perstep(sd, n, device, cfg=cfg, gain=gain, fl=fl, edges=edges)
        dt = time.time() - t0
        row = o["row"]
        ref = plane_by_seed.get(sd)
        applicable = bool(ref is not None and int(ref["n"]) == int(row["n"]))
        rep = {"seed": sd, "applicable": applicable, "strict_wins": row["strict_wins"], "ties": row["ties"],
               "plane_strict_wins": ref["strict_wins"] if ref else None,
               "plane_ties": ref["ties"] if ref else None}
        if applicable:
            rep["match"] = bool(row["strict_wins"] == ref["strict_wins"] and row["ties"] == ref["ties"])
            rep["instrument"] = {f: {"this": row[f], "plane": ref.get(f), "equal": row[f] == ref.get(f)}
                                 for f in INSTRUMENT_FIELDS}
        else:
            rep["match"] = None
        repro_rows.append(rep)
        ok = [t for t in o["trials"] if not t.get("misaligned")]
        per_seed[str(sd)] = dict(row, seconds=round(dt, 2),
                                 plane_seconds=(ref.get("seconds") if ref else None),
                                 outer_steps_quantiles=_q_list([t["n_steps"] for t in o["trials"]]),
                                 n_stalled=int(sum(t["stalled"] for t in ok)),
                                 n_reached_end=int(sum(t["reached_end"] for t in ok)),
                                 reproduction=rep)
        outs.append(o)
        idn = row["identities"]
        print("  [%s seed %d] strict %d ties %d (plane %s / %s) %s | steps med %s | stalled %d reached %d | "
              "I1 %d I2 %d I3 %d/%d I4 mis %d off-edge %d | %.1fs (plane %ss)"
              % (label, sd, row["strict_wins"], row["ties"], rep["plane_strict_wins"], rep["plane_ties"],
                 {True: "MATCH", False: "MISMATCH", None: "n/a"}[rep["match"]],
                 (per_seed[str(sd)]["outer_steps_quantiles"] or {}).get("q50"),
                 per_seed[str(sd)]["n_stalled"], per_seed[str(sd)]["n_reached_end"],
                 idn["I1_viol"], idn["I2_viol"] + idn["I2_som_bad"], idn["I3_viol_int"], idn["I3_viol_rec"],
                 idn["I4_mis"], idn["I4_mis_off_edge"], dt, (ref or {}).get("seconds")), flush=True)
        if rep["match"] is False:
            stopped = True
            break

    # pool over seeds, renumber trials arm-wide
    trials, tabs, recs, fss, events, first_el, m_bt = [], [], [], [], [], [], []
    for o in outs:
        base = len(tabs)
        for tab in o["tabs"]:
            tab[:, IC["trial"]] += base
        for r_ in o["recs"]:
            r_[:, RX["trial"]] += base
        for f_ in o["fss"]:
            f_[:, FC["trial"]] += base
        trials += o["trials"]
        tabs += o["tabs"]
        recs += o["recs"]
        fss += o["fss"]
        events += o["events"]
        first_el += o["first_el"]
        m_bt += o["m_bt"]
    ok = [t for t in trials if not t.get("misaligned")]
    w_min = outs[0]["w_min"] if outs else float("nan")
    ident: Dict[str, float] = {}
    for o in outs:
        for k, v in o["row"]["identities"].items():
            ident[k] = max(ident.get(k, 0.0), v) if k.endswith("_max") else ident.get(k, 0.0) + v

    mb = np.concatenate(m_bt) if m_bt else np.zeros(0)
    e = np.asarray(M_EDGES)
    m_hist = np.bincount(np.clip(np.searchsorted(e, mb, side="right") - 1, 0, len(e) - 1),
                         minlength=len(e))[:len(e)]
    # bin i = [e_i, e_i+1), last bin closed at 1
    carrier = {
        "m_threshold": CARRIER_M,
        "m_hist_over_B_T": {"edges": list(M_EDGES), "counts": [int(v) for v in m_hist], "n_units": int(mb.size)},
        "n_active_B_T_units_any_t": int(sum(o["row"]["active_B_T_units"]["n_act_BT_any"] for o in outs)),
        "n_active_B_T_units_any_t_m_lt_threshold":
            int(sum(o["row"]["active_B_T_units"]["n_act_BT_any_m_lt_half"] for o in outs)),
        "n_trials_connected": int(sum(t["connected"] for t in ok)),
        "n_trials": len(ok),
        "margin_px": MARGIN,
        "unit_iterations_active_target_carriers": int(sum(t["act_CT_sum"] for t in ok)),
        "unit_iterations_active_target_margin": int(sum(t["act_TM_sum"] for t in ok)),
        "max_active_outside_gathered_set": int(max((t["act_outU_max"] for t in ok), default=0)),
        "n_trials_core_outside_cue_block": int(sum(1 for t in ok if t["k0_out_cue"] > 0)),
    }

    reached = [t["reached_end"] for t in ok]
    by_seed_idx: Dict[int, List[int]] = {}
    for g, t in enumerate(ok):
        by_seed_idx.setdefault(t["seed"], []).append(g)
    counts = {"advance_events": {"pooled": advance_counts(tabs, reached, w_min), "per_seed": {}},
              "tip_advance": {"pooled": tip_advance_counts(tabs), "per_seed": {}},
              "first_spike": {"pooled": first_spike_counts(fss), "per_seed": {}}}
    for sd, gl in by_seed_idx.items():
        counts["advance_events"]["per_seed"][str(sd)] = advance_counts([tabs[g] for g in gl],
                                                                       [reached[g] for g in gl], w_min)
        counts["tip_advance"]["per_seed"][str(sd)] = tip_advance_counts([tabs[g] for g in gl])
        counts["first_spike"]["per_seed"][str(sd)] = first_spike_counts([fss[g] for g in gl])

    applicable_all = all(r["applicable"] for r in repro_rows)
    arm = {
        "point": {"label": label, "source": pt["_source"], "beta": float(pt["beta"]), "v_th": float(pt["v_th"]),
                  "gain": gain, "ratio_nominal": float(pt["ratio_nominal"]), "plane_verdict": pt.get("verdict"),
                  "plane_strict_wins_total": pt.get("strict_wins_total"), "plane_ties_total": pt.get("ties_total"),
                  "calibration_drive_at_this_gain": i_cal, "floor_analytic": fl, "t_sub": t_sub,
                  "staircase_r1_to_r6": edges, "w_min": w_min, "eps_raw": w_min / 12.0},
        "lateral_kernel_per_seed": {str(o["row"]["seed"]): o["row"]["lateral_kernel"] for o in outs},
        "per_seed": per_seed,
        "reproduction": {"applicable": applicable_all,
                         "pass": (all(r["match"] for r in repro_rows) and not stopped) if applicable_all else None,
                         "per_seed": repro_rows},
        "seconds_total": round(sum(v["seconds"] for v in per_seed.values()), 2),
        "plane_seconds_total": round(sum((v["plane_seconds"] or 0.0) for v in per_seed.values()), 2),
        "identities": ident,
        "carrier": carrier,
        "n_trials": len(trials), "n_trials_analysed": len(ok),
        "per_trial_same_pass": {str(o["row"]["seed"]): o["same_pass"] for o in outs},
        "trials": _columns(trials),
        "counts": counts,
        "profiles": build_profiles(tabs, recs, ok) if tabs else {},
    }
    arm["seconds_over_plane"] = (round(arm["seconds_total"] / arm["plane_seconds_total"], 4)
                                 if arm["plane_seconds_total"] else None)
    heavy = {"tabs": tabs, "fss": fss, "events": events, "first_el": first_el, "trials": ok}
    return arm, heavy, stopped


# bracket rows: the failing point's stalled receiver, followed at the passing point
PAIR_COLS = ("seed", "index", "F_core_only", "F_s", "F_ns", "F_Q", "F_bn", "F_rho", "F_vipsat",
             "P_reached_end", "P_in_table", "P_t_first", "P_s", "P_ns", "P_Q", "P_bn", "P_rho", "P_k",
             "P_vipsat")


def pair_row(hF: Dict, hP: Dict) -> Dict:
    # lead receiver at F's halt, matched by row/col to its first spike at P. bn in pre units, floors differ
    p_by = {(t["seed"], t["index"]): g for g, t in enumerate(hP["trials"])}
    cols: Dict[str, list] = {c: [] for c in PAIR_COLS}
    n_missing = 0
    for tF in hF["trials"]:
        if not (tF["stalled"] and tF["has_tip_H"]):
            continue
        gP = p_by.get((tF["seed"], tF["index"]))
        if gP is None:
            n_missing += 1
            continue
        tP = hP["trials"][gP]
        fs = hP["fss"][gP]
        hit = fs[(fs[:, FC["row"]] == tF["lead_row"]) & (fs[:, FC["col"]] == tF["lead_col"])] if fs.size else fs
        row = {"seed": tF["seed"], "index": tF["index"], "F_core_only": tF["core_only_H"],
               "F_s": tF["lead_s"], "F_ns": tF["lead_ns"], "F_Q": tF["lead_Q"], "F_bn": tF["lead_bn"],
               "F_rho": tF["lead_rho"], "F_vipsat": tF["lead_vipsat"], "P_reached_end": tP["reached_end"],
               "P_in_table": int(hit.shape[0] > 0)}
        if hit.shape[0]:
            h = hit[0]
            row.update({"P_t_first": int(h[FC["t_first"]]), "P_s": int(h[FC["s"]]), "P_ns": int(h[FC["ns"]]),
                        "P_Q": int(h[FC["Q"]]), "P_bn": float(h[FC["bn"]]), "P_rho": float(h[FC["rho"]]),
                        "P_k": int(h[FC["k"]]), "P_vipsat": int(h[FC["vipsat"]])})
        else:
            row.update({"P_t_first": -1, "P_s": -1, "P_ns": -1, "P_Q": -1, "P_bn": None, "P_rho": None,
                        "P_k": -1, "P_vipsat": -1})
        for c in PAIR_COLS:
            v = row[c]
            cols[c].append(round(v, 7) if isinstance(v, float) else v)
    return {"columns": cols, "n_pairs": len(cols["seed"]), "n_failing_trials_without_partner": n_missing}


ROUNDED_KEYS = ("trials", "profiles", "columns")  # the bulky sections; point / reproduction fields stay exact


def _round7(x):
    # 7 significant digits, about what float32 carries
    if isinstance(x, dict):
        return {k: _round7(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round7(v) for v in x]
    if isinstance(x, float):
        return float("%.7g" % x)
    return x


def _round_sections(x):
    if isinstance(x, dict):
        return {k: (_round7(v) if k in ROUNDED_KEYS else _round_sections(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_sections(v) for v in x]
    return x


def _columnar(rows: List[Dict]) -> Dict[str, list]:
    if not rows:
        return {}
    out: Dict[str, list] = {k: [] for k in rows[0]}
    for r in rows:
        for k in out:
            out[k].append(r[k])
    if "means" in out:
        means = out.pop("means")
        for k in means[0]:
            out["mean_" + k] = [mm[k] for mm in means]
    return out


def _write_json(path: str, doc: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(_round_sections(_clean(doc)), fh, separators=(",", ":"), allow_nan=False,
                  default=_json_default)
    os.replace(tmp, path)


def _write_npz(path: str, heavy: Dict[str, Dict]) -> None:
    i_cols = [c for c in ITER_COLS if c not in ITER_FLOAT]
    f_cols = [c for c in ITER_COLS if c in ITER_FLOAT]
    fs_f = {"m", "rho", "bn", "bF", "bA", "lam", "eps"}
    fs_i_cols = [c for c in FS_COLS if c not in fs_f]
    fs_f_cols = [c for c in FS_COLS if c in fs_f]
    arrays = {"iter_i16_cols": np.array(i_cols), "iter_f32_cols": np.array(f_cols),
              "fs_i16_cols": np.array(fs_i_cols), "fs_f32_cols": np.array(fs_f_cols),
              "trial_cols": np.array(TRIAL_COLS), "event_cols": np.array(["trial", "t", "value"]),
              "first_active_cols": np.array(["target_elem_%d" % j for j in range(7)] +
                                            ["distractor_elem_%d" % j for j in range(7)])}

    def i16(x):
        return np.nan_to_num(x, nan=-1.0).astype(np.int16)

    for label, h in heavy.items():
        if not h["tabs"]:
            continue
        it = np.concatenate(h["tabs"], 0)
        arrays[label + "__iter_i16"] = i16(it[:, [IC[c] for c in i_cols]])
        arrays[label + "__iter_f32"] = it[:, [IC[c] for c in f_cols]].astype(np.float32)
        fs = np.concatenate(h["fss"], 0) if h["fss"] else np.zeros((0, len(FS_COLS)), np.float32)
        arrays[label + "__fs_i16"] = i16(fs[:, [FC[c] for c in fs_i_cols]])
        arrays[label + "__fs_f32"] = fs[:, [FC[c] for c in fs_f_cols]].astype(np.float32)
        for key in ("uadv", "eadv"):
            parts = [np.concatenate([np.full((ev[key].shape[0], 1), g, np.int16), ev[key]], 1)
                     for g, ev in enumerate(h["events"])]
            arrays[label + "__" + key] = (np.concatenate(parts, 0) if parts else np.zeros((0, 3), np.int16))
        arrays[label + "__first_active"] = np.stack(h["first_el"], 0)
        arrays[label + "__trials"] = np.array([[t[c] for c in TRIAL_COLS] for t in h["trials"]], dtype=np.float64)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def npz_path(out: str) -> str:
    return (out[:-5] if out.endswith(".json") else out) + ".trials.npz"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=",".join(DEFAULT_LABELS),
                    help="plane labels, comma separated")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plane", default=",".join(PLANE_DEFAULT),
                    help="plane json files, comma separated")
    ap.add_argument("--out", default=OUT_DEFAULT)
    a = ap.parse_args(argv)

    from mvbasnn.common.outpath import guard_default_out
    guard_default_out(ap, a)
    out_npz = npz_path(a.out)
    for p in (a.out, out_npz):
        if os.path.exists(p):
            raise SystemExit("%s exists, not overwriting" % p)
    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")

    labels = [x for x in a.labels.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    plane_paths = [x for x in a.plane.split(",") if x]
    pts = load_plane_points(plane_paths)
    missing = [l for l in labels if l not in pts]
    if missing:
        raise SystemExit("labels not in the plane files: %s" % missing)

    t0 = time.time()
    doc = {
        "config": {"labels": labels, "seeds": seeds, "n": a.n, "device": device,
                   "heldout_seed_base": HELDOUT_SEED_BASE, "elem": ELEM, "carrier_m_threshold": CARRIER_M,
                   "tolerances": {"I1": TOL_I1, "I2": TOL_I2, "I3": TOL_I3, "I4_edge_rel": TOL_I4_EDGE,
                                  "I5": TOL_I5},
                   "margin_px": MARGIN,
                   "quantiles": list(QUANTS), "lags_after_last_advance": LAG_AFTER,
                   "lags_before_advance": LAG_BEFORE, "m_edges": list(M_EDGES),
                   "plane_artifacts": [os.path.basename(p) for p in plane_paths],
                   "torch_version": torch.__version__,
                   "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                   "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                   "cuda_device": (torch.cuda.get_device_name(0) if device == "cuda" else None),
                   "iter_cols": list(ITER_COLS), "trial_cols": list(TRIAL_COLS), "pair_cols": list(PAIR_COLS),
                   "npz": os.path.basename(out_npz)},
        "arms": {},
        "pairs": {},
        "complete": False,
    }
    heavy: Dict[str, Dict] = {}
    mismatches: List[Dict] = []
    applicable = True
    stopped = False
    for label in labels:
        pt = pts[label]
        print("=== %s (beta %s, V_th %s, gain %s, r %s, plane %s %s/%s) ==="
              % (label, pt["beta"], pt["v_th"], pt["gain"], pt["ratio_nominal"], pt.get("verdict"),
                 pt.get("strict_wins_total"), pt.get("ties_total")), flush=True)
        arm, h, stopped = run_label(label, pt, seeds, a.n, device)
        doc["arms"][label] = arm
        heavy[label] = h
        applicable = applicable and arm["reproduction"]["applicable"]
        mismatches += [dict(r, label=label) for r in arm["reproduction"]["per_seed"] if r["match"] is False]
        if stopped:
            break

    # pair the fail and pass point of each beta row in this job
    by_beta: Dict[float, Dict[str, str]] = {}
    for label in doc["arms"]:
        p = doc["arms"][label]["point"]
        if p["plane_verdict"] in ("FAIL", "PASS") and not label.startswith("C_"):
            by_beta.setdefault(p["beta"], {})[p["plane_verdict"]] = label
    for beta, fp in sorted(by_beta.items()):
        if "FAIL" in fp and "PASS" in fp:
            pr = pair_row(heavy[fp["FAIL"]], heavy[fp["PASS"]])
            pr.update({"beta": beta, "F": fp["FAIL"], "P": fp["PASS"],
                       "r_F": doc["arms"][fp["FAIL"]]["point"]["ratio_nominal"],
                       "r_P": doc["arms"][fp["PASS"]]["point"]["ratio_nominal"],
                       "eps_raw": doc["arms"][fp["FAIL"]]["point"]["eps_raw"]})
            doc["pairs"]["%g" % beta] = pr

    doc["reproduction_gate"] = {"applicable": applicable, "pass": (not mismatches) if applicable else None,
                                "mismatches": mismatches}
    doc["complete"] = not stopped
    doc["seconds_total"] = round(sum(v["seconds_total"] for v in doc["arms"].values()), 2)
    doc["plane_seconds_total"] = round(sum(v["plane_seconds_total"] for v in doc["arms"].values()), 2)
    doc["seconds_over_plane"] = (round(doc["seconds_total"] / doc["plane_seconds_total"], 4)
                                 if doc["plane_seconds_total"] else None)
    _write_npz(out_npz, heavy)
    doc["npz_bytes"] = os.path.getsize(out_npz)
    doc["elapsed_seconds"] = round(time.time() - t0, 1)
    _write_json(a.out, doc)
    if stopped:
        print("reproduction mismatch, stopping; partial artifact %s" % a.out, flush=True)
        return EXIT_REPRODUCTION_MISMATCH
    print("reproduction gate: %s" % ({True: "PASS", False: "FAIL", None: "not applicable"}
                                     [doc["reproduction_gate"]["pass"]]), flush=True)
    print("wrote %s, %s (%d B npz, %.1fs)" % (a.out, out_npz, doc["npz_bytes"], doc["elapsed_seconds"]),
          flush=True)
    return 0 if doc["reproduction_gate"]["pass"] is not False else EXIT_REPRODUCTION_MISMATCH


if __name__ == "__main__":
    raise SystemExit(main())
