# ff scale-select pretrain + freeze. ref make_dataset_curve ported to l in {1,2}, 3x3 blocks, one curve each
# (whole-grid task data is ~1% positive, gate never opens)
from __future__ import annotations

import random as _random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import FFScaleSelect, Stage1RateRNN, rgb_to_input
from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
from mvbasnn.common.config import DEFAULT

REPO_LR = 1e-3
REPO_EPOCHS = 80
REPO_N_STIMULI = 50000
REPO_BATCH = 256
_FEAT = {0: 0, 1: 1, -1: 2}  # ref feat in {0,1,-1}, -1 = last channel


# port of the ref make_curves: 4-connected self-avoiding curve, 1d indices x + y*grid_size.
# direction 0/1 forces x/y steps. IndexError when stuck, caller retries
def _make_curve_block(curve_length: int, grid_size: int, direction=None) -> List[int]:
    mask = np.zeros((grid_size, grid_size))
    xs, ys = np.where(mask == 0)
    ind = np.random.randint(len(xs))
    first = xs[ind] + ys[ind] * grid_size
    mask[first % grid_size, first // grid_size] = 1
    curve = [int(first)]
    while len(curve) < curve_length:
        x_end = curve[-1] % grid_size
        y_end = curve[-1] // grid_size
        cons_x = [i for i in (x_end - 1, x_end + 1) if 0 <= i < grid_size]
        cons_y = [i for i in (y_end - 1, y_end + 1) if 0 <= i < grid_size]
        neighbors = [(cx, y_end) for cx in cons_x] + [(x_end, cy) for cy in cons_y]
        ndir = [0] * len(cons_x) + [1] * len(cons_y)
        poss = [(neighbors[i], ndir[i]) for i in range(len(neighbors)) if mask[neighbors[i]] == 0]
        choices = [p for (p, d) in poss] if direction is None else [p for (p, d) in poss if d == direction]
        nxt = _random.choice(choices)  # IndexError if empty
        curve.append(int(nxt[0] + nxt[1] * grid_size))
        for (p, d) in poss:
            mask[p[0], p[1]] = 1
    return curve


def make_ff_pretrain_data(n: int, grid: int = DEFAULT.task.grid, big_pixel: int = 3
                          ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    # inputs (n,3,grid,grid); labels {2: block-straight (n,1,grid/bp,grid/bp), 1: presence (n,1,grid,grid)}.
    # global np.random / random, like the ref
    bg = grid // big_pixel
    inputs = torch.zeros((n, 3, grid, grid))
    label2 = torch.zeros((n, 1, bg, bg))
    label1 = torch.zeros((n, 1, grid, grid))
    span = list(range(3, 3 * big_pixel - 2))  # bp=3 -> [3,4,5,6]
    for k in range(n):
        inp = torch.zeros((3, grid, grid))
        lab = torch.zeros((bg, bg))
        for i_init in range(0, grid, big_pixel):
            for j_init in range(0, grid, big_pixel):
                curvelength = int(np.random.choice([0] + span))
                if curvelength == 0:
                    continue
                prob = np.random.rand()
                direction = int(np.random.choice([0, 1]))
                kernel = torch.zeros((3, big_pixel, big_pixel))
                while True:
                    try:
                        if prob < 0.5 and curvelength in list(range(2, big_pixel + 1)):
                            curve1 = _make_curve_block(curvelength, big_pixel, direction=direction)
                        else:
                            curve1 = _make_curve_block(curvelength, big_pixel)
                            # ref small-grid case (bp 3): drop one point half the time
                            if (np.random.rand() < 0.5 and 2 < curvelength < big_pixel * 2
                                    and big_pixel == 3):
                                curve1.pop(_random.randrange(len(curve1)))
                        for i in range(1, len(curve1) - 1):  # body -> ch1
                            kernel[1, curve1[i] % big_pixel, curve1[i] // big_pixel] = 1
                        feat1 = int(np.random.choice([0, 1, -1]))  # start, random channel
                        kernel[_FEAT[feat1], curve1[0] % big_pixel, curve1[0] // big_pixel] = 1
                        rem = [0, 1, -1]
                        rem.remove(feat1)
                        feat2 = int(np.random.choice(rem))  # end, a different one
                        kernel[_FEAT[feat2], curve1[-1] % big_pixel, curve1[-1] // big_pixel] = 1
                        break
                    except IndexError:
                        pass
                c1 = np.asarray(curve1)
                if len(c1) > 1 and (np.all(np.abs(np.diff(c1)) == 1)
                                    or np.all(np.abs(np.diff(c1)) == big_pixel)):
                    lab[i_init // big_pixel, j_init // big_pixel] = 1.0  # block-straight
                inp[:, i_init:i_init + big_pixel, j_init:j_init + big_pixel] = kernel
        inputs[k] = inp
        label2[k, 0] = lab
        label1[k, 0] = (inp.sum(0) > 0).float()
    return inputs, {1: label1, 2: label2}


# labels on real task stimuli, to check the ff transfers
def _curve_mask(stim, grid: int) -> torch.Tensor:
    m = torch.zeros((grid, grid))
    for (r, c) in list(stim.target_path) + list(stim.distractor_path):
        m[r, c] = 1.0
    return m


def _label_l2_geom(mask: torch.Tensor, big_pixel: int = 3) -> torch.Tensor:
    # 1 iff the block's nonzero pixels form a horizontal or vertical line (ref labels_other)
    g = mask.shape[0]
    bg = g // big_pixel
    out = torch.zeros((1, bg, bg))
    for bi in range(bg):
        for bj in range(bg):
            block = mask[bi * big_pixel:(bi + 1) * big_pixel, bj * big_pixel:(bj + 1) * big_pixel]
            nz = torch.nonzero(block)
            if nz.shape[0] == 0:
                continue
            rows, cols = nz[:, 0], nz[:, 1]
            horiz = bool(torch.all(rows == rows[0]).item() and torch.all(torch.diff(cols) == 1).item())
            vert = bool(torch.all(cols == cols[0]).item() and torch.all(torch.diff(rows) == 1).item())
            if horiz or vert:
                out[0, bi, bj] = 1.0
    return out


def make_task_val_batch(rng: np.random.Generator, n: int, grid: int = DEFAULT.task.grid,
                        min_len: int = 3, max_len: int = 7) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    inputs, l1, l2 = [], [], []
    for _ in range(n):
        L = int(rng.integers(min_len, max_len + 1))
        stim = make_curve_stimulus(rng, length=L, grid=grid)
        inputs.append(rgb_to_input(render_rgb(stim)))
        m = _curve_mask(stim, grid)
        l1.append(m.unsqueeze(0))
        l2.append(_label_l2_geom(m, 3))
    return torch.cat(inputs, 0), {1: torch.stack(l1, 0), 2: torch.stack(l2, 0)}


def pretrain_ff(ff: FFScaleSelect, n_stimuli: int = REPO_N_STIMULI, epochs: int = REPO_EPOCHS,
                lr: float = REPO_LR, batch_size: int = REPO_BATCH, grid: int = DEFAULT.task.grid,
                do_freeze: bool = True, verbose: bool = True) -> Dict:
    # summed per-scale bce with logits, then freeze. defaults = ref train_feedforward_curve
    inputs, labels = make_ff_pretrain_data(n_stimuli, grid=grid, big_pixel=3)
    opt = torch.optim.Adam(ff.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()
    ff.train()
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(n_stimuli)
        ep_loss = 0.0
        for b in range(0, n_stimuli, batch_size):
            idx = perm[b:b + batch_size]
            logits = ff.raw_logits(inputs[idx])
            loss = sum(crit(logits[l], labels[l][idx]) for l in ff.scales)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        hist.append(ep_loss / max(1, n_stimuli // batch_size))
        if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            print("  ep %3d bce/batch %.5f" % (ep, hist[-1]))
    if do_freeze:
        ff.freeze()
    return {"loss_history": hist, "final_loss": hist[-1], "frozen": ff.is_frozen}


@torch.no_grad()
def gates_open_metric(ff: FFScaleSelect, rng: np.random.Generator, n: int = 200,
                      grid: int = DEFAULT.task.grid) -> Dict:
    # recall / false positive rate of phi(X^l) > 0 on curve pixels of whole-grid task stimuli
    ff.eval()
    x, labels = make_task_val_batch(rng, n, grid=grid)
    gates = ff(x)
    out = {}
    for l in ff.scales:
        g = (gates[l] > 0).float()
        lab = labels[l]
        out[l] = {"recall_on_target": float((g * lab).sum() / lab.sum().clamp(min=1)),
                  "false_positive_rate": float((g * (1 - lab)).sum() / (1 - lab).sum().clamp(min=1))}
    return out


def loop_eligibility_active(ff: FFScaleSelect, rng: np.random.Generator,
                            grid: int = DEFAULT.task.grid) -> Dict:
    # max |grad| on a few loop weights after one forward + dummy backward; ~0 means the gates are shut
    net = Stage1RateRNN(ff)
    stim = make_task_val_batch(rng, 1, grid=grid)[0]
    q, _ = net(stim)
    q.sum().backward()
    probe = {}
    for name, p in [("hidden1.ff", net.hidden1.ff.weight),
                    ("input_layer.fb", net.input_layer.fb.weight),
                    ("output.skip0", net.output_layer.skip[0].weight)]:
        probe[name] = float(p.grad.abs().max().item()) if p.grad is not None else 0.0
    return probe


def _smoke() -> None:
    from mvbasnn.common.seeding import make_rng

    torch.manual_seed(0)
    np.random.seed(0)
    _random.seed(0)
    ff = FFScaleSelect()

    # class balance (whole-grid would be ~1%)
    xb, lb = make_ff_pretrain_data(50, grid=36, big_pixel=3)
    print("positive fraction: l1 %.3f l2 %.3f" % (float(lb[1].mean()), float(lb[2].mean())))

    print("reduced pretrain n=2000 epochs=20 batch=64 (production 50000 / 80 / 256)")
    # small batch so n=2000 still gets enough updates
    res = pretrain_ff(ff, n_stimuli=2000, epochs=20, batch_size=64, verbose=True)
    print("  final bce/batch %.5f frozen %s" % (res['final_loss'], res['frozen']))

    gm = gates_open_metric(ff, make_rng(3), n=200)
    for l in ff.scales:
        print("  gate l=%d on task: recall %.3f fpr %.3f" % (l, gm[l]['recall_on_target'], gm[l]['false_positive_rate']))
    elig = loop_eligibility_active(ff, make_rng(9))
    print("  loop grad probe:", elig)

    assert res["frozen"], "ff not frozen after pretrain"
    assert gm[1]["recall_on_target"] > 0.5, "gate l=1 shut on most task curve pixels"
    assert elig["hidden1.ff"] > 0.0 or elig["input_layer.fb"] > 0.0, "loop path gets no gradient"
    print("ok")


if __name__ == "__main__":
    _smoke()
