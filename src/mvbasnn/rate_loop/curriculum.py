# length curriculum for the recurrent loop, ff frozen, relearnn vs bptt
# same task and seed for both arms
from __future__ import annotations
# repo-relative inputs, MVBA_REPO_ROOT overrides
def _repo(rel):
    import os as _os, pathlib as _pl
    root = _os.environ.get("MVBA_REPO_ROOT")
    if not root:
        for parent in _pl.Path(__file__).resolve().parents:
            if (parent / "pyproject.toml").is_file():
                root = parent
                break
    if root is None:
        raise RuntimeError("repo root not found; set MVBA_REPO_ROOT")
    return str(_pl.Path(root) / rel)

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import FFScaleSelect, Stage1RateRNN, rgb_to_input
from mvbasnn.rate_loop.train_relearnn import RELEARNNTrainer
from mvbasnn.rate_loop.train_bptt import BPTTTrainer
from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
from mvbasnn.metrics.accuracy import curve_tracing_accuracy
from mvbasnn.common.config import DEFAULT
from mvbasnn.common.seeding import make_rng

REWARD = 1.50 * 0.8  # 1.2, ref tasks.py final_reward * 0.8
ADVANCE_ACC = 0.85
MIN_TRIALS_PER_LEN = 2000
BUDGET = 55000
LENGTHS = (3, 4, 5, 6, 7)


def load_frozen_ff(path: str, in_channels: int = 3) -> FFScaleSelect:
    # aperture from ff_int weight shapes: only a kernel wider than 3**(l-1) counts. strict load
    sd = torch.load(path, map_location="cpu", weights_only=True)
    aperture = 0
    for _key, _v in sd.items():
        _parts = _key.split(".")
        if len(_parts) != 3 or _parts[0] != "ff_int" or _parts[2] != "weight":
            continue
        if not _parts[1].isdigit() or getattr(_v, "dim", lambda: 0)() != 4:
            continue
        _natural = 3 ** (int(_parts[1]) - 1)
        _stored = int(_v.shape[-1])
        if _stored > _natural:
            aperture = max(aperture, _stored)
    ff = FFScaleSelect(in_channels=in_channels, int_kernel_min=aperture)
    ff.load_state_dict(sd)
    ff.freeze()
    assert ff.is_frozen, "ff not frozen after load"
    return ff


def _target_flat(stim, grid: int) -> int:
    r, c = stim.target_end
    return int(r) * grid + int(c)  # row-major


@torch.no_grad()
def _greedy_action(net: Stage1RateRNN, stim: torch.Tensor) -> int:
    q, _ = net(stim)
    return int(q.reshape(-1).argmax().item())


@torch.no_grad()
def evaluate(net: Stage1RateRNN, rng: np.random.Generator, n: int, length: int,
             grid: int = DEFAULT.task.grid, return_ci: bool = False):
    sel, tgt = [], []
    for _ in range(n):
        s = make_curve_stimulus(rng, length, grid)
        flat = _greedy_action(net, rgb_to_input(render_rgb(s)))
        sel.append((flat // grid, flat % grid))
        tgt.append(s.target_end)
    return curve_tracing_accuracy(sel, tgt, return_ci=return_ci)


@torch.no_grad()
def l2_contribution(net: Stage1RateRNN, stim: torch.Tensor) -> Dict[str, float]:
    # how much hidden2 reaches Q through skip[2]
    q, info = net(stim)
    y2 = info["Y"][2]
    skip2 = net.output_layer.skip[2](y2)
    q_abs = float(q.abs().sum().item())
    return {"y2_norm": float(y2.norm().item()),
            "skip2_abs_sum": float(skip2.abs().sum().item()),
            "skip2_frac_of_Q": float(skip2.abs().sum().item() / max(q_abs, 1e-9))}


def bptt_grad_probe(net: Stage1RateRNN, stim: torch.Tensor, rfn: Callable[[int], float]) -> Dict[str, float]:
    # per-tier grad norms from one backward through the unroll, no step. vanishing/exploding watch
    net.zero_grad(set_to_none=True)
    q, _ = net(stim)
    flat = q.reshape(-1)
    a = int(flat.argmax().item())
    loss = 0.5 * (rfn(a) - flat[a]) ** 2
    loss.backward()
    out = {}
    for nm, p in [("h1.ff", net.hidden1.ff.weight), ("h2.ff", net.hidden2.ff.weight),
                  ("input.fb", net.input_layer.fb.weight)]:
        out[nm] = float(p.grad.norm().item()) if p.grad is not None else 0.0
    net.zero_grad(set_to_none=True)
    return out


def _ff_fingerprint(ff: FFScaleSelect) -> float:
    # l2 norm over all ff weights, must not move during training
    with torch.no_grad():
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in ff.parameters())).item())


def run_curriculum(kind: str, ff: FFScaleSelect, seed: int, grid: int = DEFAULT.task.grid,
                   lengths: Tuple[int, ...] = LENGTHS, advance_acc: float = ADVANCE_ACC,
                   min_trials_per_stage: int = MIN_TRIALS_PER_LEN, budget: int = BUDGET,
                   test_every: int = 500, test_n: int = 500, verbose: bool = True) -> Dict:
    # kind: relearnn | bptt. length ~ U[min_len, cur_max] per trial, as in ref 03_train_recurrent.py
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = make_rng(seed)
    net = Stage1RateRNN(ff)
    trainer = RELEARNNTrainer(net) if kind == "relearnn" else BPTTTrainer(net)

    min_len = lengths[0]
    ff_fp0 = _ff_fingerprint(ff)
    li = 0
    trials_at_stage = 0
    total = 0
    block_accs: List[float] = []
    grad_log: List[Dict[str, float]] = []
    trials_to_converge = None
    r5_held = True

    while total < budget and li < len(lengths):
        cur_max = lengths[li]
        length = int(rng.integers(min_len, cur_max + 1))
        s = make_curve_stimulus(rng, length, grid)
        stim = rgb_to_input(render_rgb(s))
        tgt = _target_flat(s, grid)
        rfn = lambda a, t=tgt: REWARD if a == t else 0.0

        if kind == "relearnn":
            _, action = trainer.run(stim, explore=True)
            trainer.learn(rfn(action))
        else:
            trainer.step(stim, rfn, explore=True)
        trials_at_stage += 1
        total += 1

        if total % test_every == 0:
            if not ff.is_frozen or _ff_fingerprint(ff) != ff_fp0:
                r5_held = False
                raise AssertionError(f"ff changed at trial {total}")
            acc = evaluate(net, make_rng(10_000 + li), test_n, cur_max, grid)
            block_accs.append(float(acc))
            if kind == "bptt":
                grad_log.append(bptt_grad_probe(net, stim, rfn))
            if verbose:
                print("  [%s] trial %6d len %d acc %.3f (%d at stage)" % (kind, total, cur_max, acc, trials_at_stage))
            if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                if li == len(lengths) - 1:
                    trials_to_converge = total
                    break
                li += 1
                trials_at_stage = 0

    final_acc, final_ci, n_eval = evaluate(net, make_rng(99_999), test_n, lengths[-1], grid, return_ci=True)
    return {"kind": kind, "net": net, "trials_to_converge": trials_to_converge,
            "final_acc": float(final_acc), "final_ci": final_ci, "n_eval": n_eval,
            "block_accs": block_accs, "grad_log": grad_log, "r5_held": r5_held,
            "ff_fingerprint_held": _ff_fingerprint(ff) == ff_fp0, "total_trials": total}


def _smoke() -> None:
    # tiny-budget wiring check, not convergence
    ff_path = _repo("results/checkpoints/scale_selection_group.pt")
    if not Path(ff_path).exists():
        print("skip, no %s" % ff_path)
        return
    ff = load_frozen_ff(ff_path)
    print("ff frozen:", ff.is_frozen)
    ff_w0 = ff.ff0.weight.detach().clone()

    res = run_curriculum("relearnn", ff, seed=0, budget=120, min_trials_per_stage=40,
                         test_every=40, test_n=25, verbose=True)
    ff_changed = float((ff.ff0.weight - ff_w0).abs().max().item())
    print("total %d final acc %.3f ci %s r5 %s ff change %g" % (
        res['total_trials'], res['final_acc'], tuple(round(x, 3) for x in res['final_ci']), res['r5_held'], ff_changed))

    s = make_curve_stimulus(make_rng(1), 7)
    l2 = l2_contribution(res["net"], rgb_to_input(render_rgb(s)))
    print("l2:", l2)

    assert ff.is_frozen and ff_changed == 0.0, "ff moved during training"
    assert res["n_eval"] == 25 and 0.0 <= res["final_acc"] <= 1.0, "eval wiring broken"
    print("ok")


if __name__ == "__main__":
    _smoke()
