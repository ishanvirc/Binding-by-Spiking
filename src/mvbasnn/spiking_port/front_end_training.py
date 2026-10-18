"""2B: substrate + loop jointly, FF frozen. frozen-loop variants below"""

from __future__ import annotations
# inputs resolve repo-relative; set MVBA_REPO_ROOT to override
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

# outputs default to results; MVBA_ARTIFACTS_DIR overrides
_REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = __import__("pathlib").Path(__import__("os").environ.get(
    "MVBA_ARTIFACTS_DIR", _REPO_ROOT / "results"))

import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import Stage1RateRNN, FFScaleSelect, rgb_to_input
from mvbasnn.spiking_port.ms_resnet import MSResNetFrontEnd
from mvbasnn.spiking_port.network import Stage2ANet
from mvbasnn.spiking_port.tpn_cell import GatedAsymmetricCell

REPO_EXPLOIT_PROB = 0.95  # eps = 0.05 (shared with the Stage-1 arms)
DEFAULT_LR = 1e-3

# tracked copy of the frozen FF; build_2b_net falls back to it, never to an untrained one
_DEFAULT_FF_PATH = str(Path(__file__).resolve().parents[3] / "results" / "checkpoints" / "scale_selection_group.pt")

# per-run nets, untracked
_SCRATCH = Path(".scratch_tmp")


def build_2b_net(stage1_path: Optional[str] = None,
                 ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                 gamma2: float = 0.1, hidden: int = 8, n_blocks: int = 1,
                 seed: int = 0, device: str = "cpu", freeze_loop: bool = False,
                 t_sub: int = 6) -> Stage2ANet:
    """frozen FF + loop behind an unfrozen gamma2-lifted substrate.
    stage1_path: FF + loop from that ckpt, loop trainable. None: FF from ff_path, fresh loop."""
    torch.manual_seed(seed)
    if stage1_path is not None:
        # never fall through to the fresh arm
        if not Path(stage1_path).exists():
            raise FileNotFoundError(
                "stage1_path=%r not found" % stage1_path)
        import hashlib
        _s1_md5 = hashlib.md5(Path(stage1_path).read_bytes()).hexdigest()
        print("stage1 %s md5=%s" % (stage1_path, _s1_md5), flush=True)
        net = Stage1RateRNN(FFScaleSelect())
        net.load_state_dict(torch.load(stage1_path, map_location="cpu", weights_only=True))
        _warm_ap = getattr(net.ff, "int_kernel_min", 0)
        print("ff from the stage1 ckpt (aperture=%d), ff_path ignored" % _warm_ap, flush=True)
        try:
            _ff_given = Path(str(ff_path)).resolve() != Path(_DEFAULT_FF_PATH).resolve()
        except OSError:
            _ff_given = str(ff_path) != str(_DEFAULT_FF_PATH)
        if _ff_given:
            print("warning: ff_path=%r ignored, stage1_path given" % (ff_path,), flush=True)
    else:
        from mvbasnn.rate_loop.curriculum import load_frozen_ff
        import hashlib
        _ffp = ff_path if Path(ff_path).exists() else _DEFAULT_FF_PATH
        if not Path(_ffp).exists():  # never an untrained FF
            raise FileNotFoundError(
                "frozen FF not found at %r nor %r; need the tracked results/checkpoints/scale_selection_group.pt" % (ff_path, _DEFAULT_FF_PATH))
        _ff_md5 = hashlib.md5(Path(_ffp).read_bytes()).hexdigest()
        print("ff %s md5=%s" % (_ffp, _ff_md5), flush=True)
        ff = load_frozen_ff(_ffp)
        net = Stage1RateRNN(ff)  # fresh loop
    net.ff.freeze()
    import dataclasses as _dc
    from mvbasnn.common.config import DEFAULT as _DEF
    sub_cfg = _dc.replace(_DEF.substrate, t_sub=int(t_sub))  # t_sub=6 leaves DEFAULT.substrate as is
    substrate = MSResNetFrontEnd(channels=3, hidden=hidden, n_blocks=n_blocks, cfg=sub_cfg, gamma2=gamma2)
    s2 = Stage2ANet.from_stage1(net, substrate).to(device)
    if freeze_loop:
        # substrate only; grad still flows through the frozen loop
        for p in s2.sidecar.parameters():
            p.requires_grad_(False)
    return s2


class Stage2BTrainer:
    """substrate + loop, BPTT over T_sub x T_loop, FF frozen"""

    def __init__(self, model: Stage2ANet, lr: float = DEFAULT_LR,
                 exploit_prob: float = REPO_EXPLOIT_PROB, grad_clip: Optional[float] = None):
        self.m = model
        self.exploit_prob = exploit_prob
        self.grad_clip = grad_clip
        trainable = [p for p in model.parameters() if p.requires_grad]
        self._trainable = trainable  # clip the same set we optimize
        self.opt = torch.optim.Adam(trainable, lr=lr)
        self.n_trainable = sum(p.numel() for p in trainable)
        self._sub_named = [(n, p) for (n, p) in model.substrate.named_parameters()
                           if p.requires_grad]

    def _select(self, flat: torch.Tensor, explore: bool) -> int:
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                return int(torch.multinomial(p, 1).item())
        return int(torch.argmax(flat).item())

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True) -> Dict:
        q, info = self.m(stimulus, record=False)
        flat = q.reshape(-1)
        action = self._select(flat, explore)
        q_a = flat[action]
        reward = float(reward_fn(action))
        loss = 0.5 * (reward - q_a) ** 2
        self.opt.zero_grad()
        loss.backward()
        # per-conv grad norm, the phi proxy across the shortcut (Hu 2021)
        sub_grad_norms = {n: (float(p.grad.norm().item()) if p.grad is not None else 0.0)
                          for (n, p) in self._sub_named}
        total_sub_grad = float(np.sqrt(sum(v * v for v in sub_grad_norms.values())))
        if self.grad_clip is not None:  # logged norm above is pre-clip
            torch.nn.utils.clip_grad_norm_(self._trainable, self.grad_clip)
        self.opt.step()
        sub_info = info.get("substrate", {})
        return {"loss": float(loss.item()), "action": action, "reward": reward,
                "q_a": float(q_a.detach().item()), "t_loop_steps": int(info["steps"]),
                "substrate_grad_norm_total": total_sub_grad,
                "substrate_grad_norms": sub_grad_norms,
                "firing_rate": sub_info.get("firing_rate"),
                "rate_margin": sub_info.get("rate_margin")}


def _target_flat(stim, grid: int) -> int:
    r, c = stim.target_end
    return int(r) * grid + int(c)


def _still_climbing(block_accs: List[float], window: int = 4, min_slope: float = 0.01) -> bool:
    # rose by >= min_slope over the last window tests
    if len(block_accs) < window + 1:
        return True  # too few points
    recent = block_accs[-window:]
    return (recent[-1] - recent[0]) >= min_slope


@torch.no_grad()
def _evaluate_2b(net, rng, n: int, length: int, grid: int, device: str, return_ci: bool = False):
    """greedy acc (+ wilson ci); argmax_to_geometry handles both render modes"""
    from mvbasnn.tasks.curve_tracing import (make_curve_stimulus, render, argmax_to_geometry,
                                             active_elem_px)
    from mvbasnn.metrics.accuracy import curve_tracing_accuracy
    sel, tgt = [], []
    for _ in range(n):
        s = make_curve_stimulus(rng, length, grid)
        q, _ = net(rgb_to_input(render(s)).to(device))
        flat = int(q.reshape(-1).argmax().item())
        sel.append(argmax_to_geometry(flat, q.shape[-1], active_elem_px())); tgt.append(s.target_end)
    return curve_tracing_accuracy(sel, tgt, return_ci=return_ci)


def run_curriculum_2b(stage1_path: Optional[str], gamma2: float, seed: int,
                      ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"), grid: Optional[int] = None,
                      lengths=(3, 4, 5, 6, 7), advance_acc: float = 0.85,
                      min_trials_per_stage: int = 2000, budget: int = 55000,
                      test_every: int = 500, test_n: int = 500, lr: float = 1e-3,
                      device: Optional[str] = None, verbose: bool = True,
                      freeze_loop: bool = False, hidden: int = 8, n_blocks: int = 1,
                      render_mode: str = "luminance", elem_px: int = 5,
                      grad_clip: Optional[float] = None) -> Dict:
    """one 2B arm: substrate + warm loop train jointly on the length curriculum, FF frozen.
    render_mode 'oriented': loop on the compute grid (grid*elem_px) with oriented_settle_tmax."""
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.tasks.curve_tracing import (make_curve_stimulus, render, argmax_to_geometry,
                                             active_elem_px, active_render)
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=freeze_loop, hidden=hidden, n_blocks=n_blocks)
    if render_mode == "oriented":  # oriented compute grid + settle budget
        net.sidecar.grid = grid * elem_px
        net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BTrainer(net, lr=lr, grad_clip=grad_clip)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.ff.parameters())).item())
    ff_fp0 = _ff_fp()

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; sub_grads: List[float] = []; conv2_max_traj: List[float] = []
    trials_to_converge = None; r5_held = True

    def _conv2_max() -> float:  # |conv2| max, 0 at the identity init
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))

    with active_render(render_mode, elem_px):
        while total < budget and li < len(lengths):
            cur_max = lengths[li]
            length = int(rng.integers(min_len, cur_max + 1))  # uniform mix min_len..cur_max
            s = make_curve_stimulus(rng, length, grid)
            stim = rgb_to_input(render(s)).to(device)
            rfn = (lambda a, s=s: REWARD if argmax_to_geometry(a, net.sidecar.grid, active_elem_px()) == s.target_end else 0.0)
            out = trainer.step(stim, rfn, explore=True)
            sub_grads.append(out["substrate_grad_norm_total"])
            trials_at_stage += 1; total += 1
            if total % test_every == 0:
                if not net.ff.is_frozen or _ff_fp() != ff_fp0:
                    r5_held = False
                    raise AssertionError(f"FF moved at trial {total}")
                acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
                block_accs.append(acc); conv2_max_traj.append(_conv2_max())
                if verbose:
                    print(f"  [2B g{gamma2} s{seed}] trial {total:6d} max-len {cur_max} acc {acc:.3f} "
                          f"(stage {trials_at_stage}) sub_grad {out['substrate_grad_norm_total']:.2e}")
                if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                    if li == len(lengths) - 1:
                        trials_to_converge = total; break
                    li += 1; trials_at_stage = 0
        final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                                   device, return_ci=True)
    return {"gamma2": gamma2, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "total_trials": total, "r5_held": r5_held,
            "conv2_max_traj": conv2_max_traj, "conv2_max_final": _conv2_max(),
            "still_climbing": _still_climbing(block_accs),
            "sub_grad_mean": float(np.mean(sub_grads)) if sub_grads else 0.0,
            "sub_grad_final": float(sub_grads[-1]) if sub_grads else 0.0}


@torch.no_grad()
def crit2_latency_2b(net, grid: Optional[int] = None) -> Dict:
    """bottleneck lat90, nanmean over units; all-dead at a gap -> evaluable=False"""
    from mvbasnn.rate_loop.training_verdict import _unit_timecourse, BOTTLENECK_CURVE_LEN, DENSE_GAPS
    from mvbasnn.tasks.curve_tracing import make_bottleneck_set, render_rgb
    from mvbasnn.metrics.bottleneck_latency import lat90, bottleneck_signature
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    dev = next(net.parameters()).device
    stims = make_bottleneck_set(gaps=DENSE_GAPS, curve_len=BOTTLENECK_CURVE_LEN, grid=grid)
    gaps, lat_before, lat_after = [], [], []
    dead_b, dead_a, nonconv, y1peak = [], [], [], []
    for s in stims:
        _, info = net(rgb_to_input(render_rgb(s)).to(dev), record=True)
        traj = info["traj"]
        lb = [lat90(_unit_timecourse(traj, u, grid)) for u in s.before_units]
        la = [lat90(_unit_timecourse(traj, u, grid)) for u in s.after_units]
        dead_b.append(float(np.mean([1.0 if np.isnan(x) else 0.0 for x in lb])) if lb else 1.0)
        dead_a.append(float(np.mean([1.0 if np.isnan(x) else 0.0 for x in la])) if la else 1.0)
        gaps.append(float(s.gap_px))
        lat_before.append(float(np.nanmean(lb)) if (lb and not all(np.isnan(lb))) else float("nan"))
        lat_after.append(float(np.nanmean(la)) if (la and not all(np.isnan(la))) else float("nan"))
        nonconv.append(0.0 if info.get("converged") else 1.0)
        y1peak.append(max((float(y1.max()) for (_a, y1, _b) in traj), default=0.0))
    evaluable = not (any(np.isnan(lat_before)) or any(np.isnan(lat_after)))
    out = {"gaps": gaps, "lat_before": lat_before, "lat_after": lat_after,
           "dead_before_frac": dead_b, "dead_after_frac": dead_a,
           "nonconvergent_frac": float(np.mean(nonconv)),
           "y1_peak_mean": float(np.mean(y1peak)), "evaluable": evaluable}
    if evaluable:
        out.update(bottleneck_signature(lat_before, lat_after, gaps))
    else:
        out.update({"passes": False, "ordering_holds": None, "selectivity_holds": None})
    return out


# iter-1: binding-preservation penalty, L = L_Q + lam * L_conv
def make_identity_ablated(net: Stage2ANet, hidden: int = 8, n_blocks: int = 1) -> Stage2ANet:
    # same FF + loop, trained substrate swapped for the gamma2=0 identity one
    id_sub = MSResNetFrontEnd(channels=3, hidden=hidden, n_blocks=n_blocks, gamma2=0.0)
    dev = next(net.parameters()).device
    return Stage2ANet(net.ff, id_sub, net.sidecar).to(dev)


class Stage2BBindingTrainer:
    """substrate only, L = L_Q + lam * L_conv, FF + loop frozen.
    L_conv = mean ||Y1(t) - Y1(t-1)||^2 over the last conv_window loop steps; lam=0 is plain q-learning."""

    def __init__(self, model: Stage2ANet, lam: float, lr: float = DEFAULT_LR,
                 conv_window: int = 5, exploit_prob: float = REPO_EXPLOIT_PROB):
        self.m = model
        self.lam = float(lam)
        self.conv_window = int(conv_window)
        self.exploit_prob = exploit_prob
        trainable = [p for p in model.parameters() if p.requires_grad]  # substrate only (FF+loop frozen)
        self.opt = torch.optim.Adam(trainable, lr=lr)
        self.n_trainable = sum(p.numel() for p in trainable)

    def _select(self, flat: torch.Tensor, explore: bool) -> int:
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                return int(torch.multinomial(p, 1).item())
        return int(torch.argmax(flat).item())

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True) -> Dict:
        q, info = self.m(stimulus, record=False, conv_penalty=True, conv_window=self.conv_window)
        flat = q.reshape(-1)
        action = self._select(flat, explore)
        q_a = flat[action]
        reward = float(reward_fn(action))
        l_q = 0.5 * (reward - q_a) ** 2
        l_conv = info["L_conv"]
        loss = l_q + self.lam * l_conv
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return {"loss": float(loss.item()), "l_q": float(l_q.item()), "l_conv": float(l_conv.item()),
                "action": action, "reward": reward, "q_a": float(q_a.detach().item()),
                "t_loop_steps": int(info["steps"])}


def run_curriculum_2b_binding(stage1_path: Optional[str], gamma2: float, lam: float, seed: int,
                              ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                              grid: Optional[int] = None, lengths=(3, 4, 5, 6, 7),
                              advance_acc: float = 0.85, min_trials_per_stage: int = 2000,
                              budget: int = 55000, test_every: int = 500, test_n: int = 500,
                              lr: float = 1e-3, conv_window: int = 5, device: Optional[str] = None,
                              verbose: bool = True, hidden: int = 8, n_blocks: int = 1) -> Dict:
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.rate_loop.curriculum import _target_flat as _tgt
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=True, hidden=hidden, n_blocks=n_blocks)
    trainer = Stage2BBindingTrainer(net, lam=lam, lr=lr, conv_window=conv_window)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp()

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; conv2_max_traj: List[float] = []
    l_conv_block: List[float] = []; l_conv_run: List[float] = []
    trials_to_converge = None; frozen_held = True
    while total < budget and li < len(lengths):
        cur_max = lengths[li]
        length = int(rng.integers(min_len, cur_max + 1))
        s = make_curve_stimulus(rng, length, grid)
        stim = rgb_to_input(render_rgb(s)).to(device)
        rfn = (lambda a, t=_tgt(s, grid): REWARD if a == t else 0.0)
        out = trainer.step(stim, rfn, explore=True)
        l_conv_run.append(out["l_conv"])
        trials_at_stage += 1; total += 1
        if total % test_every == 0:
            if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                frozen_held = False
                raise AssertionError(f"FF or loop moved at trial {total}")
            acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
            block_accs.append(acc); conv2_max_traj.append(_conv2_max())
            l_conv_block.append(float(np.mean(l_conv_run[-test_every:])))
            if verbose:
                print(f"  [iter1 g{gamma2} lam{lam} s{seed}] trial {total:6d} max-len {cur_max} "
                      f"acc {acc:.3f} l_conv {l_conv_block[-1]:.3e} conv2_max {conv2_max_traj[-1]:.3f}")
            if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                if li == len(lengths) - 1:
                    trials_to_converge = total; break
                li += 1; trials_at_stage = 0
    final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                               device, return_ci=True)
    return {"gamma2": gamma2, "lam": lam, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "conv2_max_traj": conv2_max_traj,
            "conv2_max_final": _conv2_max(),
            "l_conv_block": l_conv_block,
            "l_conv_final": float(l_conv_block[-1]) if l_conv_block else float("nan"),
            "total_trials": total, "frozen_held": frozen_held}


def _jsonable(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON-serializable: {type(o)}")


def run_iter1_sweep(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                    lams=(0.1, 1.0, 10.0), seeds=(0, 1, 2, 3, 4), gamma2: float = 0.1,
                    hidden: int = 8, n_blocks: int = 1, conv_window: int = 5,
                    budget: int = 55000, test_every: int = 500, test_n: int = 500,
                    lr: float = 1e-3, device: Optional[str] = None,
                    out_json: str = str(ARTIFACTS_DIR / "iter1_verdict.json"), verbose: bool = True) -> Dict:
    """iter-1: lam x seed, FF + loop frozen. held-out seeds are scored separately from the saved nets."""
    import json
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from mvbasnn.spiking_port.confirm_harness import (crit2_latency_2b as frozen_crit2, crit1_aggregate,
                                 crit2_aggregate, real_win_verdict, GO_BAR, FROZEN_BASELINE_SHA)
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid

    results = {
        "meta": {"stage1_path": stage1_path, "gamma2": gamma2, "hidden": hidden, "n_blocks": n_blocks,
                 "conv_window": conv_window, "budget": budget, "lams": list(lams), "seeds": list(seeds),
                 "GO_BAR": GO_BAR, "frozen_harness_baseline_sha": FROZEN_BASELINE_SHA, "device": device},
        "by_lam": {},
    }
    for lam in lams:
        per_seed = []
        for sd in seeds:
            r = run_curriculum_2b_binding(stage1_path=stage1_path, gamma2=gamma2, lam=lam, seed=sd,
                                          hidden=hidden, n_blocks=n_blocks, conv_window=conv_window,
                                          budget=budget, test_every=test_every, test_n=test_n,
                                          lr=lr, device=device, verbose=verbose)
            net = r["net"]
            _SCRATCH.mkdir(exist_ok=True); net_path = rf".scratch_tmp/2b_iter1_lam{lam}_seed{sd}.pt"
            torch.save(net.state_dict(), net_path)  # kept for held-out scoring
            c2 = frozen_crit2(net, placement_seed=None)
            abl = make_identity_ablated(net, hidden=hidden, n_blocks=n_blocks)
            abl_acc = float(_evaluate_2b(abl, make_rng(99_999), test_n, 7, grid, device))
            per_seed.append({"seed": sd, "net_path": net_path, "final_acc": r["final_acc"],
                             "final_ci": r["final_ci"], "block_accs": r["block_accs"],
                             "conv2_max_final": r["conv2_max_final"], "l_conv_final": r["l_conv_final"],
                             "trials_to_converge": r["trials_to_converge"], "frozen_held": r["frozen_held"],
                             "ablated_crit1_acc": abl_acc, "crit2": c2})
        c1agg = crit1_aggregate([{"final_acc": s["final_acc"], "block_accs": s["block_accs"]}
                                 for s in per_seed])
        c2agg = crit2_aggregate([s["crit2"] for s in per_seed])
        abl_max = max(s["ablated_crit1_acc"] for s in per_seed)  # worst case over seeds
        fa = {"ablated_crit1_acc": abl_max,
              "per_seed_ablated": [s["ablated_crit1_acc"] for s in per_seed]}
        verdict = real_win_verdict(  # no directional crit-2 on these arms
            c1agg, [False] * len(per_seed),
            {"conv2_max": max((s["conv2_max_final"] for s in per_seed), default=0.0),
             "task_support_mean_div": None, "parity_div_frac": None, "cosmetic_control_margin": None})
        results["by_lam"][str(lam)] = {"per_seed": per_seed, "crit1_agg": c1agg, "crit2_agg": c2agg,
                                       "feature_ablation": fa, "verdict": verdict}
        if verbose:
            print(f"[iter1 lam={lam}] crit1_pass={c1agg['crit1_pass']} "
                  f"(min={c1agg['per_seed_min_final']:.3f}) crit2_emerges={c2agg['crit2_emerges']} "
                  f"abl_max={abl_max:.3f} -> {verdict['label']}")
        if out_json:  # partial results survive a crash
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2, default=_jsonable)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print(f"wrote {out_json}")
    return results


# iter-2: pcgrad
class Stage2BPCGradTrainer:
    """when g_Q opposes g_conv (dot < 0) drop its component along g_conv; g_conv is never projected.
    update = proj(g_Q | g_conv) + beta * g_conv. substrate only."""

    NV_FLOOR = 1e-8                                 # below this g_conv is noise, don't project

    def __init__(self, model: Stage2ANet, beta: float, lr: float = DEFAULT_LR,
                 conv_window: int = 5, exploit_prob: float = REPO_EXPLOIT_PROB):
        self.m = model
        self.beta = float(beta)
        self.conv_window = int(conv_window)
        self.exploit_prob = exploit_prob
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.n_trainable = sum(p.numel() for p in self.params)

    def _select(self, flat: torch.Tensor, explore: bool) -> int:
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                return int(torch.multinomial(p, 1).item())
        return int(torch.argmax(flat).item())

    def _flat(self, grads: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([g.reshape(-1) for g in grads])

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True) -> Dict:
        q, info = self.m(stimulus, record=False, conv_penalty=True, conv_window=self.conv_window)
        flat = q.reshape(-1)
        action = self._select(flat, explore)
        q_a = flat[action]
        reward = float(reward_fn(action))
        l_q = 0.5 * (reward - q_a) ** 2
        l_conv = info["L_conv"]

        # clone g_Q before g_conv's backward, otherwise .grad holds the sum and the projection is a no-op
        self.opt.zero_grad(set_to_none=False)
        l_q.backward(retain_graph=True)
        g_Q = [(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
               for p in self.params]
        self.opt.zero_grad(set_to_none=False)
        l_conv.backward()
        g_C = [(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
               for p in self.params]

        u = self._flat(g_Q); v = self._flat(g_C)
        dot = float(torch.dot(u, v).item())
        nu = float(u.norm().item()); nv = float(v.norm().item())
        cos = dot / (nu * nv) if (nu > 1e-12 and nv > 1e-12) else 0.0
        v_sq = float(torch.dot(v, v).item())
        conflict = bool(dot < 0.0 and nv > self.NV_FLOOR)
        if conflict:
            u_proj = u - (dot / v_sq) * v
        else:
            u_proj = u
        proj_frac = float((u - u_proj).norm().item()) / (nu + 1e-12)  # fraction of g_Q deleted
        update = u_proj + self.beta * v

        idx = 0  # back to per-param .grad
        for p in self.params:
            n = p.numel()
            p.grad = update[idx:idx + n].view_as(p).clone()
            idx += n
        self.opt.step()

        return {"loss": float((l_q + self.beta * l_conv).item()),  # logged only; the step uses the projected grad
                "l_q": float(l_q.item()), "l_conv": float(l_conv.item()),
                "action": action, "reward": reward, "q_a": float(q_a.detach().item()),
                "t_loop_steps": int(info["steps"]), "cos": cos, "dot": dot,
                "g_Q_norm": nu, "g_conv_norm": nv, "proj_frac": proj_frac, "conflict": conflict}


def run_curriculum_2b_pcgrad(stage1_path: Optional[str], gamma2: float, beta: float, seed: int,
                             ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                             grid: Optional[int] = None, lengths=(3, 4, 5, 6, 7),
                             advance_acc: float = 0.85, min_trials_per_stage: int = 2000,
                             budget: int = 55000, test_every: int = 500, test_n: int = 500,
                             lr: float = 1e-3, conv_window: int = 5, device: Optional[str] = None,
                             verbose: bool = True, hidden: int = 8, n_blocks: int = 1) -> Dict:
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.rate_loop.curriculum import _target_flat as _tgt
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=True, hidden=hidden, n_blocks=n_blocks)
    trainer = Stage2BPCGradTrainer(net, beta=beta, lr=lr, conv_window=conv_window)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp()

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; conv2_max_traj: List[float] = []
    cos_run: List[float] = []; conflict_run: List[float] = []; proj_run: List[float] = []
    trials_to_converge = None; frozen_held = True
    while total < budget and li < len(lengths):
        cur_max = lengths[li]
        length = int(rng.integers(min_len, cur_max + 1))
        s = make_curve_stimulus(rng, length, grid)
        stim = rgb_to_input(render_rgb(s)).to(device)
        rfn = (lambda a, t=_tgt(s, grid): REWARD if a == t else 0.0)
        out = trainer.step(stim, rfn, explore=True)
        cos_run.append(out["cos"]); conflict_run.append(1.0 if out["conflict"] else 0.0)
        proj_run.append(out["proj_frac"])
        trials_at_stage += 1; total += 1
        if total % test_every == 0:
            if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                frozen_held = False
                raise AssertionError(f"FF or loop moved at trial {total}")
            acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
            block_accs.append(acc); conv2_max_traj.append(_conv2_max())
            if verbose:
                print(f"  [iter2 g{gamma2} b{beta} s{seed}] trial {total:6d} max-len {cur_max} "
                      f"acc {acc:.3f} cos {np.mean(cos_run[-test_every:]):+.3f} "
                      f"conflict {np.mean(conflict_run[-test_every:]):.2f} "
                      f"projfrac {np.mean(proj_run[-test_every:]):.2f} conv2 {conv2_max_traj[-1]:.3f}")
            if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                if li == len(lengths) - 1:
                    trials_to_converge = total; break
                li += 1; trials_at_stage = 0
    final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                               device, return_ci=True)
    return {"gamma2": gamma2, "beta": beta, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "conv2_max_traj": conv2_max_traj, "conv2_max_final": _conv2_max(),
            "cos_mean": float(np.mean(cos_run)) if cos_run else float("nan"),
            "conflict_rate": float(np.mean(conflict_run)) if conflict_run else float("nan"),
            "proj_frac_mean": float(np.mean(proj_run)) if proj_run else float("nan"),
            "total_trials": total, "frozen_held": frozen_held}


def run_iter2_sweep(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                    betas=(0.1, 1.0, 10.0), seeds=(0, 1, 2, 3, 4), gamma2: float = 0.1,
                    hidden: int = 8, n_blocks: int = 1, conv_window: int = 5,
                    budget: int = 55000, test_every: int = 500, test_n: int = 500,
                    lr: float = 1e-3, device: Optional[str] = None,
                    out_json: str = str(ARTIFACTS_DIR / "iter2_verdict.json"), verbose: bool = True) -> Dict:
    """iter-2: beta x seed, pcgrad. same scoring as iter-1 plus cos / conflict rate / projected fraction."""
    import json
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from mvbasnn.spiking_port.confirm_harness import (crit2_latency_2b as frozen_crit2, crit1_aggregate,
                                 crit2_aggregate, real_win_verdict, GO_BAR, FROZEN_BASELINE_SHA)
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid

    results = {
        "meta": {"stage1_path": stage1_path, "gamma2": gamma2, "hidden": hidden, "n_blocks": n_blocks,
                 "conv_window": conv_window, "budget": budget, "betas": list(betas), "seeds": list(seeds),
                 "GO_BAR": GO_BAR, "frozen_harness_baseline_sha": FROZEN_BASELINE_SHA, "device": device},
        "by_beta": {},
    }
    for beta in betas:
        per_seed = []
        for sd in seeds:
            r = run_curriculum_2b_pcgrad(stage1_path=stage1_path, gamma2=gamma2, beta=beta, seed=sd,
                                         hidden=hidden, n_blocks=n_blocks, conv_window=conv_window,
                                         budget=budget, test_every=test_every, test_n=test_n,
                                         lr=lr, device=device, verbose=verbose)
            net = r["net"]
            _SCRATCH.mkdir(exist_ok=True); net_path = rf".scratch_tmp/2b_iter2_beta{beta}_seed{sd}.pt"
            torch.save(net.state_dict(), net_path)
            c2 = frozen_crit2(net, placement_seed=None)
            abl = make_identity_ablated(net, hidden=hidden, n_blocks=n_blocks)
            abl_acc = float(_evaluate_2b(abl, make_rng(99_999), test_n, 7, grid, device))
            per_seed.append({"seed": sd, "net_path": net_path, "final_acc": r["final_acc"],
                             "final_ci": r["final_ci"], "block_accs": r["block_accs"],
                             "conv2_max_final": r["conv2_max_final"], "trials_to_converge": r["trials_to_converge"],
                             "frozen_held": r["frozen_held"], "ablated_crit1_acc": abl_acc,
                             "cos_mean": r["cos_mean"], "conflict_rate": r["conflict_rate"],
                             "proj_frac_mean": r["proj_frac_mean"], "crit2": c2})
        c1agg = crit1_aggregate([{"final_acc": s["final_acc"], "block_accs": s["block_accs"]}
                                 for s in per_seed])
        c2agg = crit2_aggregate([s["crit2"] for s in per_seed])
        abl_max = max(s["ablated_crit1_acc"] for s in per_seed)
        fa = {"ablated_crit1_acc": abl_max, "per_seed_ablated": [s["ablated_crit1_acc"] for s in per_seed]}
        verdict = real_win_verdict(  # no directional crit-2 on these arms
            c1agg, [False] * len(per_seed),
            {"conv2_max": max((s["conv2_max_final"] for s in per_seed), default=0.0),
             "task_support_mean_div": None, "parity_div_frac": None, "cosmetic_control_margin": None})
        conflict_mean = float(np.mean([s["conflict_rate"] for s in per_seed]))
        proj_mean = float(np.mean([s["proj_frac_mean"] for s in per_seed]))
        cos_mean = float(np.mean([s["cos_mean"] for s in per_seed]))
        # stall
        stall_candidate = bool(conflict_mean > 0.9 and proj_mean > 0.9 and not c1agg["crit1_pass"])
        results["by_beta"][str(beta)] = {"per_seed": per_seed, "crit1_agg": c1agg, "crit2_agg": c2agg,
                                         "feature_ablation": fa, "verdict": verdict,
                                         "cos_distribution": {"cos_mean": cos_mean,
                                             "conflict_rate_mean": conflict_mean, "proj_frac_mean": proj_mean,
                                             "stall_candidate": stall_candidate}}
        if verbose:
            print(f"[iter2 beta={beta}] crit1_pass={c1agg['crit1_pass']} "
                  f"(min={c1agg['per_seed_min_final']:.3f}) crit2_emerges={c2agg['crit2_emerges']} "
                  f"abl_max={abl_max:.3f} cos={cos_mean:+.3f} conflict={conflict_mean:.2f} "
                  f"projfrac={proj_mean:.2f} stall_candidate={stall_candidate} -> {verdict['label']}")
        if out_json:
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2, default=_jsonable)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print(f"wrote {out_json}")
    return results


# iter-4: relearnn credit pushed down to the substrate, no BPTT through T_loop
class _LoopView:
    # a Stage2ANet's ff + side-car seen as a RELEARNN model, so RELEARNNTrainer.run(rgb_rate) works

    def __init__(self, s2: Stage2ANet):
        sc = s2.sidecar
        self.ff = s2.ff
        self.input_layer = sc.input_layer
        self.hidden1 = sc.hidden1
        self.hidden2 = sc.hidden2
        self.output_layer = sc.output_layer
        self.scales = sc.scales
        self.channels = sc.channels
        self.grid = sc.grid
        self.t_max = sc.t_max
        self.min_iters = sc.min_iters


class Stage2BRELEARNNTrainer:
    """credit at rgb_rate -> substrate, adam or raw w += beta_sub*delta*grad"""

    def __init__(self, model: Stage2ANet, beta_sub: float = 0.02, lr: float = 1e-3,
                 optimizer: str = "adam", exploit_prob: float = REPO_EXPLOIT_PROB):
        from mvbasnn.rate_loop.train_relearnn import RELEARNNTrainer, REPO_BETA
        self.m = model
        self.sub_params = [p for p in model.substrate.parameters() if p.requires_grad]
        self.n_trainable = sum(p.numel() for p in self.sub_params)
        self.beta_sub = float(beta_sub)
        self.optimizer = optimizer
        self._loopview = _LoopView(model)
        self.relearnn = RELEARNNTrainer(self._loopview, beta=REPO_BETA, exploit_prob=exploit_prob)
        # local credit at the substrate is ~1e-4; the raw rule barely moves the convs even at beta_sub=200
        self.opt = torch.optim.Adam(self.sub_params, lr=lr) if optimizer == "adam" else None

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True) -> Dict:
        rgb01 = stimulus.clamp(0.0, 1.0)
        rgb_rate, _sub = self.m.substrate(rgb01)
        q, action = self.relearnn.run(rgb_rate, explore=explore)
        q_a = q.reshape(-1)[action]
        reward = float(reward_fn(action))
        delta = reward - float(q_a.detach().item())
        gP, gV, gS = self.relearnn.compute_gradients()
        finals = list(self.relearnn.P) + list(self.relearnn.VIP) + list(self.relearnn.SOM)
        gouts = list(gP) + list(gV) + list(gS)
        outs, gos = [], []
        for o, g in zip(finals, gouts):
            if (g is not None) and (o is not None) and o.requires_grad:
                outs.append(o); gos.append(g)
        # credit at rgb_rate, drive + gate paths
        g_rate = (torch.autograd.grad(outs, rgb_rate, grad_outputs=gos, retain_graph=True,
                                      allow_unused=True)[0] if outs else None)
        trace_by_conv = [0.0 for _ in self.sub_params]
        g_rate_norm = 0.0
        if self.opt is not None:
            self.opt.zero_grad(set_to_none=True)
        if g_rate is not None:
            g_rate_norm = float(g_rate.norm().item())
            substrate_grads = torch.autograd.grad(rgb_rate, self.sub_params, grad_outputs=g_rate,
                                                  retain_graph=False, allow_unused=True)
            if self.optimizer == "adam":
                for i, (p, gg) in enumerate(zip(self.sub_params, substrate_grads)):
                    if gg is not None:
                        p.grad = (-delta) * gg  # minimize -delta*Q_a => ascend delta*Q_a
                        trace_by_conv[i] = float(gg.norm().item())
                self.opt.step()
            else:  # raw local rule
                with torch.no_grad():
                    for i, (p, gg) in enumerate(zip(self.sub_params, substrate_grads)):
                        if gg is not None:
                            p.add_(self.beta_sub * delta * gg)
                            trace_by_conv[i] = float(gg.norm().item())
        trace_total = float(np.sqrt(sum(t * t for t in trace_by_conv)))
        return {"delta": delta, "q_a": float(q_a.detach().item()), "reward": reward, "action": action,
                "g_rate_norm": g_rate_norm, "trace_total": trace_total, "trace_by_conv": trace_by_conv}


def relearnn_substrate_moved_check(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                                   gamma2: float = 0.1, seed: int = 0, n_steps: int = 400,
                                   beta_sub: float = 0.02, hidden: int = 8, n_blocks: int = 1,
                                   device: Optional[str] = None, verbose: bool = True) -> Dict:
    # does the local credit reach the substrate convs at all: median trace > 1e-6 and conv2 drift > 1e-3
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.rate_loop.curriculum import _target_flat as _tgt
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, gamma2=gamma2, seed=seed, device=device,
                       freeze_loop=True, hidden=hidden, n_blocks=n_blocks)
    trainer = Stage2BRELEARNNTrainer(net, beta_sub=beta_sub)

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))
    conv2_0 = _conv2_max()
    traces, g_rate_norms, deltas = [], [], []
    for k in range(n_steps):
        s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
        stim = rgb_to_input(render_rgb(s)).to(device)
        out = trainer.step(stim, (lambda a, t=_tgt(s, grid): REWARD if a == t else 0.0), explore=True)
        traces.append(out["trace_total"]); g_rate_norms.append(out["g_rate_norm"]); deltas.append(out["delta"])
    conv2_f = _conv2_max()
    trace_med = float(np.median(traces)); trace_max = float(max(traces))
    moved = bool(trace_med > 1e-6 and abs(conv2_f - conv2_0) > 1e-3)
    res = {"moved": moved, "trace_median": trace_med, "trace_max": trace_max,
           "g_rate_norm_median": float(np.median(g_rate_norms)), "conv2_init": conv2_0,
           "conv2_final": conv2_f, "conv2_drift": float(abs(conv2_f - conv2_0)),
           "n_trainable_substrate": trainer.n_trainable, "n_steps": n_steps, "beta_sub": beta_sub}
    if verbose:
        print(f"[iter4 moved s{seed}] moved={moved} trace_med={trace_med:.3e} trace_max={trace_max:.3e} "
              f"g_rate_med={res['g_rate_norm_median']:.3e} conv2 {conv2_0:.4f}->{conv2_f:.4f}")
    return res


@torch.no_grad()
def _task_support_divergence(net, hidden: int, n_blocks: int, device: str) -> float:
    # mean |substrate rate - identity rate| on the bottleneck probe units; > 2/T_sub (0.333) is clearly non-identity
    from mvbasnn.spiking_port.confirm_harness import make_bottleneck_set, DENSE_GAPS, BOTTLENECK_CURVE_LEN, GRID
    from mvbasnn.tasks.curve_tracing import render_rgb
    id_sub = MSResNetFrontEnd(channels=3, hidden=hidden, n_blocks=n_blocks, gamma2=0.0).to(device)
    stims = make_bottleneck_set(gaps=DENSE_GAPS, curve_len=BOTTLENECK_CURVE_LEN, grid=GRID)
    divs = []
    for s in stims:
        x = rgb_to_input(render_rgb(s)).to(device).clamp(0.0, 1.0)
        sub_rate, _ = net.substrate(x)
        id_rate, _ = id_sub(x)
        for (r, c) in (list(s.before_units) + list(s.after_units)):
            divs.append(float((sub_rate[0, :, r, c] - id_rate[0, :, r, c]).abs().mean().item()))
    return float(np.mean(divs)) if divs else 0.0


def run_curriculum_2b_relearnn(stage1_path: Optional[str], gamma2: float, lr: float, seed: int,
                               ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"), grid: Optional[int] = None,
                               lengths=(3, 4, 5, 6, 7), advance_acc: float = 0.85,
                               min_trials_per_stage: int = 2000, budget: int = 55000,
                               test_every: int = 500, test_n: int = 500, optimizer: str = "adam",
                               device: Optional[str] = None, verbose: bool = True,
                               hidden: int = 8, n_blocks: int = 1) -> Dict:
    """one iter-4 arm: substrate on the local credit, FF + loop frozen. logs block task loss (does it go down)."""
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.rate_loop.curriculum import _target_flat as _tgt
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=True, hidden=hidden, n_blocks=n_blocks)
    trainer = Stage2BRELEARNNTrainer(net, lr=lr, optimizer=optimizer)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp()

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))
    conv2_0 = _conv2_max()

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; task_loss_block: List[float] = []
    conv2_max_traj: List[float] = []; trace_med_block: List[float] = []
    tl_run: List[float] = []; trace_run: List[float] = []
    trials_to_converge = None; frozen_held = True
    while total < budget and li < len(lengths):
        cur_max = lengths[li]
        length = int(rng.integers(min_len, cur_max + 1))
        s = make_curve_stimulus(rng, length, grid)
        stim = rgb_to_input(render_rgb(s)).to(device)
        out = trainer.step(stim, (lambda a, t=_tgt(s, grid): REWARD if a == t else 0.0), explore=True)
        tl_run.append(0.5 * (out["reward"] - out["q_a"]) ** 2)  # task loss L_Q
        trace_run.append(out["trace_total"])
        trials_at_stage += 1; total += 1
        if total % test_every == 0:
            if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                frozen_held = False
                raise AssertionError(f"FF or loop moved at trial {total}")
            acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
            block_accs.append(acc); conv2_max_traj.append(_conv2_max())
            task_loss_block.append(float(np.mean(tl_run[-test_every:])))
            trace_med_block.append(float(np.median(trace_run[-test_every:])))
            if verbose:
                print(f"  [iter4 g{gamma2} lr{lr} s{seed}] trial {total:6d} max-len {cur_max} acc {acc:.3f} "
                      f"taskloss {task_loss_block[-1]:.3e} conv2 {conv2_max_traj[-1]:.3f} "
                      f"trace_med {trace_med_block[-1]:.2e}")
            if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                if li == len(lengths) - 1:
                    trials_to_converge = total; break
                li += 1; trials_at_stage = 0
    final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                               device, return_ci=True)
    tl_early = float(np.mean(task_loss_block[:3])) if len(task_loss_block) >= 3 else float("nan")
    tl_late = float(np.mean(task_loss_block[-3:])) if len(task_loss_block) >= 3 else float("nan")
    return {"gamma2": gamma2, "lr": lr, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "task_loss_block": task_loss_block,
            "conv2_max_traj": conv2_max_traj, "conv2_init": conv2_0, "conv2_max_final": _conv2_max(),
            "trace_med_block": trace_med_block,
            "trace_median_overall": float(np.median(trace_run)) if trace_run else 0.0,
            "task_loss_early": tl_early, "task_loss_late": tl_late,
            "task_loss_decreased": bool(tl_late < tl_early) if not np.isnan(tl_early) else False,
            "total_trials": total, "frozen_held": frozen_held}


def run_iter4_sweep(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                    lrs=(1e-3, 3e-3, 1e-2), seeds=(0, 1, 2, 3, 4), gamma2: float = 0.1,
                    hidden: int = 8, n_blocks: int = 1, budget: int = 55000, test_every: int = 500,
                    test_n: int = 500, device: Optional[str] = None,
                    out_json: str = str(ARTIFACTS_DIR / "iter4_verdict.json"), verbose: bool = True) -> Dict:
    """iter-4: lr x seed, raw measurements only"""
    import json
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from mvbasnn.spiking_port.confirm_harness import (crit2_latency_2b as frozen_crit2, crit1_aggregate, GO_BAR,
                                 FROZEN_BASELINE_SHA)
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    results = {
        "meta": {"stage1_path": stage1_path, "gamma2": gamma2, "hidden": hidden, "n_blocks": n_blocks,
                 "budget": budget, "lrs": list(lrs), "seeds": list(seeds), "GO_BAR": GO_BAR,
                 "optimizer": "adam", "frozen_harness_baseline_sha": FROZEN_BASELINE_SHA, "device": device},
        "by_lr": {},
    }
    for lr in lrs:
        per_seed = []
        for sd in seeds:
            r = run_curriculum_2b_relearnn(stage1_path=stage1_path, gamma2=gamma2, lr=lr, seed=sd,
                                           hidden=hidden, n_blocks=n_blocks, budget=budget,
                                           test_every=test_every, test_n=test_n, device=device, verbose=verbose)
            net = r["net"]
            _SCRATCH.mkdir(exist_ok=True); net_path = rf".scratch_tmp/2b_iter4_lr{lr}_seed{sd}.pt"
            torch.save(net.state_dict(), net_path)
            c2 = frozen_crit2(net, placement_seed=None)
            tsd = _task_support_divergence(net, hidden, n_blocks, device)
            moved = bool(abs(r["conv2_max_final"] - r["conv2_init"]) > 1e-3 and r["trace_median_overall"] > 1e-6)
            directed = bool(r["task_loss_decreased"])
            crit2_ok = bool(c2.get("evaluable") and c2.get("passes"))
            if not moved:
                tri = "NULL (did not move)"
            elif not directed:
                tri = "NULL (loss flat)"
            elif not crit2_ok and r["final_acc"] < GO_BAR:
                tri = "IMPOSSIBILITY-candidate (directed, crit-2 dies / crit-1 fails)"
            elif crit2_ok and r["final_acc"] >= GO_BAR:
                tri = "RECOVERY-candidate (directed, crit-1 and crit-2)"
            else:
                tri = "partial (mixed crit-1 / crit-2)"
            per_seed.append({"seed": sd, "net_path": net_path, "final_acc": r["final_acc"],
                             "final_ci": r["final_ci"], "block_accs": r["block_accs"],
                             "task_loss_block": r["task_loss_block"], "task_loss_early": r["task_loss_early"],
                             "task_loss_late": r["task_loss_late"], "task_loss_decreased": directed,
                             "conv2_init": r["conv2_init"], "conv2_max_final": r["conv2_max_final"],
                             "trace_median_overall": r["trace_median_overall"], "moved": moved,
                             "task_support_divergence": tsd, "crit2": c2, "crit2_ok": crit2_ok,
                             "frozen_held": r["frozen_held"], "trichotomy": tri})
        c1agg = crit1_aggregate([{"final_acc": s["final_acc"], "block_accs": s["block_accs"]}
                                 for s in per_seed])
        tri_counts = {}
        for s in per_seed:
            key = s["trichotomy"].split(" (")[0]
            tri_counts[key] = tri_counts.get(key, 0) + 1
        results["by_lr"][str(lr)] = {"per_seed": per_seed, "crit1_agg": c1agg, "trichotomy_counts": tri_counts}
        if verbose:
            print(f"[iter4 lr={lr}] crit1_min={c1agg['per_seed_min_final']:.3f} "
                  f"moved={sum(s['moved'] for s in per_seed)}/{len(per_seed)} "
                  f"directed={sum(s['task_loss_decreased'] for s in per_seed)}/{len(per_seed)} "
                  f"crit2_ok={sum(s['crit2_ok'] for s in per_seed)}/{len(per_seed)} trichotomy={tri_counts}")
        if out_json:
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2, default=_jsonable)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print(f"wrote {out_json}")
    return results


# iter-11: vicreg var hinge + barlow off-diag on the substrate output, else it collapses
# margin = gamma2=0 per-channel std; lambda_var = 0.72 / mean(margin)
ANTICOLLAPSE_MARGIN = (0.009622, 0.324636, 0.013607)  # R, G, B
ANTICOLLAPSE_LAMBDA_VAR = 6.2093
ANTICOLLAPSE_LAMBDA_COV = 0.012
ANTICOLLAPSE_EPS = 1e-6  # sqrt -> 1e-3, under the R and B margins; at 1e-4 their hinges never fire


def _variance_floor(feat: torch.Tensor, margin: torch.Tensor, eps: float) -> torch.Tensor:
    # std over (B,H,W) per channel
    c = feat.shape[1]
    z = feat.permute(1, 0, 2, 3).reshape(c, -1)  # (C, B*H*W)
    std_c = torch.sqrt(z.var(dim=1, unbiased=False) + eps)
    return torch.clamp(margin - std_c, min=0.0).mean()


def _barlow_offdiag(feat: torch.Tensor, eps: float) -> torch.Tensor:
    c = feat.shape[1]
    z = feat.permute(1, 0, 2, 3).reshape(c, -1)
    z = z - z.mean(dim=1, keepdim=True)
    norm = torch.sqrt((z * z).sum(dim=1, keepdim=True) + eps)
    zc = z / norm
    corr = zc @ zc.t()  # (C,C)
    off = corr - torch.diag(torch.diagonal(corr))
    return (off ** 2).sum()


class Stage2BAntiCollapseTrainer:
    # substrate only; hook grabs the rate that feeds q

    def __init__(self, model: Stage2ANet, lambda_var: float = ANTICOLLAPSE_LAMBDA_VAR,
                 lambda_cov: float = ANTICOLLAPSE_LAMBDA_COV, margin=ANTICOLLAPSE_MARGIN,
                 eps: float = ANTICOLLAPSE_EPS, lr: float = DEFAULT_LR,
                 exploit_prob: float = REPO_EXPLOIT_PROB):
        self.m = model
        self.lambda_var = float(lambda_var)
        self.lambda_cov = float(lambda_cov)
        self.eps = float(eps)
        dev = next(model.parameters()).device
        self.margin = torch.as_tensor(margin, dtype=torch.float32, device=dev)
        self.exploit_prob = exploit_prob
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(trainable, lr=lr)
        self.n_trainable = sum(p.numel() for p in trainable)
        # hook returns None, forward untouched
        self._captured: Dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            self._captured["rate"] = out[0] if isinstance(out, tuple) else out
        self._handle = model.substrate.register_forward_hook(_hook)

    def _select(self, flat: torch.Tensor, explore: bool) -> int:
        if explore and np.random.rand() >= self.exploit_prob:
            with torch.no_grad():
                p = torch.softmax(flat - flat.max(), dim=0)
                return int(torch.multinomial(p, 1).item())
        return int(torch.argmax(flat).item())

    def step(self, stimulus: torch.Tensor, reward_fn: Callable[[int], float],
             explore: bool = True) -> Dict:
        self._captured.clear()
        q, info = self.m(stimulus, record=False)
        feat = self._captured["rate"]  # grad-attached, same graph as q
        flat = q.reshape(-1)
        action = self._select(flat, explore)
        q_a = flat[action]
        reward = float(reward_fn(action))
        l_q = 0.5 * (reward - q_a) ** 2
        l_var = _variance_floor(feat, self.margin, self.eps)
        l_cov = _barlow_offdiag(feat, self.eps)
        loss = l_q + self.lambda_var * l_var + self.lambda_cov * l_cov
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            cc = feat.shape[1]
            std_c = feat.permute(1, 0, 2, 3).reshape(cc, -1).std(dim=1, unbiased=False)
        return {"loss": float(loss.item()), "l_q": float(l_q.item()),
                "l_var": float(l_var.item()), "l_cov": float(l_cov.item()),
                "action": action, "reward": reward, "q_a": float(q_a.detach().item()),
                "t_loop_steps": int(info["steps"]),
                "std_per_channel": [float(x) for x in std_c.cpu()]}

    def close(self) -> None:
        self._handle.remove()  # before scoring / saving


def run_curriculum_2b_anticollapse(stage1_path: Optional[str], gamma2: float, seed: int,
                                   ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                                   grid: Optional[int] = None, lengths=(3, 4, 5, 6, 7),
                                   advance_acc: float = 0.85, min_trials_per_stage: int = 2000,
                                   budget: int = 55000, test_every: int = 500, test_n: int = 500,
                                   lr: float = 1e-3, device: Optional[str] = None, verbose: bool = True,
                                   hidden: int = 8, n_blocks: int = 1, elem_px: int = 5,
                                   lambda_var: float = ANTICOLLAPSE_LAMBDA_VAR,
                                   lambda_cov: float = ANTICOLLAPSE_LAMBDA_COV,
                                   margin=ANTICOLLAPSE_MARGIN, eps: float = ANTICOLLAPSE_EPS) -> Dict:
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.tasks.curve_tracing import (make_curve_stimulus, render, argmax_to_geometry,
                                             active_elem_px, active_render)
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=True, hidden=hidden, n_blocks=n_blocks)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BAntiCollapseTrainer(net, lambda_var=lambda_var, lambda_cov=lambda_cov,
                                         margin=margin, eps=eps, lr=lr)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp()

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; conv2_max_traj: List[float] = []
    l_var_block: List[float] = []; l_cov_block: List[float] = []; std_block: List[List[float]] = []
    l_var_run: List[float] = []; l_cov_run: List[float] = []; std_run: List[List[float]] = []
    trials_to_converge = None; frozen_held = True
    try:
        with active_render("oriented", elem_px):
            while total < budget and li < len(lengths):
                cur_max = lengths[li]
                length = int(rng.integers(min_len, cur_max + 1))
                s = make_curve_stimulus(rng, length, grid)
                stim = rgb_to_input(render(s)).to(device)
                rfn = (lambda a, s=s: REWARD if argmax_to_geometry(a, net.sidecar.grid, active_elem_px()) == s.target_end else 0.0)
                out = trainer.step(stim, rfn, explore=True)
                l_var_run.append(out["l_var"]); l_cov_run.append(out["l_cov"]); std_run.append(out["std_per_channel"])
                trials_at_stage += 1; total += 1
                if total % test_every == 0:
                    if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                        frozen_held = False
                        raise AssertionError(f"FF or loop moved at trial {total}")
                    acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
                    block_accs.append(acc); conv2_max_traj.append(_conv2_max())
                    l_var_block.append(float(np.mean(l_var_run[-test_every:])))
                    l_cov_block.append(float(np.mean(l_cov_run[-test_every:])))
                    std_block.append([float(np.mean([s[c] for s in std_run[-test_every:]])) for c in range(3)])
                    if verbose:
                        print(f"  [iter11 g{gamma2} s{seed}] trial {total:6d} max-len {cur_max} acc {acc:.3f} "
                              f"l_var {l_var_block[-1]:.3e} std {[round(x,3) for x in std_block[-1]]} "
                              f"conv2 {conv2_max_traj[-1]:.3f}")
                    if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                        if li == len(lengths) - 1:
                            trials_to_converge = total; break
                        li += 1; trials_at_stage = 0
            final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                                       device, return_ci=True)
    finally:
        trainer.close()
    return {"gamma2": gamma2, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "conv2_max_traj": conv2_max_traj, "conv2_max_final": _conv2_max(),
            "l_var_block": l_var_block, "l_cov_block": l_cov_block, "std_block": std_block,
            "l_var_final": float(l_var_block[-1]) if l_var_block else float("nan"),
            "std_final": std_block[-1] if std_block else [float("nan")] * 3,
            "total_trials": total, "frozen_held": frozen_held}


def run_iter11_sweep(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                     seeds=(0, 1, 2, 3, 4), gamma2: float = 0.5, hidden: int = 64, n_blocks: int = 3,
                     elem_px: int = 5, budget: int = 55000, test_every: int = 500, test_n: int = 500,
                     lr: float = 1e-3, device: Optional[str] = None,
                     out_json: str = str(ARTIFACTS_DIR / "iter11_verdict.json"), verbose: bool = True) -> Dict:
    """iter-11 over seeds on the oriented task; the routing label is provisional (no held-out here)"""
    import json
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from mvbasnn.spiking_port.confirm_harness import (crit2_emergence_delta, crit2_latency_2b, crit1_aggregate, real_win_verdict,
                                 GO_BAR, FROZEN_BASELINE_SHA, DELTA_SLOPE, DELTA_ORD)
    from mvbasnn.tasks.curve_tracing import active_render
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid

    results = {
        "meta": {"stage1_path": stage1_path, "gamma2": gamma2, "hidden": hidden, "n_blocks": n_blocks,
                 "elem_px": elem_px, "compute_grid": grid * elem_px,
                 "t_max": DEFAULT.task.oriented_settle_tmax, "budget": budget, "seeds": list(seeds),
                 "GO_BAR": GO_BAR, "frozen_harness_baseline_sha": FROZEN_BASELINE_SHA, "device": device,
                 "margin_per_channel": list(ANTICOLLAPSE_MARGIN), "lambda_var": ANTICOLLAPSE_LAMBDA_VAR,
                 "lambda_cov": ANTICOLLAPSE_LAMBDA_COV, "eps": ANTICOLLAPSE_EPS},
        "per_seed": [], "classification": {},
    }
    per_seed = []
    for sd in seeds:
        r = run_curriculum_2b_anticollapse(stage1_path=stage1_path, gamma2=gamma2, seed=sd, hidden=hidden,
                                           n_blocks=n_blocks, elem_px=elem_px, budget=budget,
                                           test_every=test_every, test_n=test_n, lr=lr, device=device,
                                           verbose=verbose)
        net = r["net"]
        _SCRATCH.mkdir(exist_ok=True); net_path = rf".scratch_tmp/2b_iter11_seed{sd}.pt"
        torch.save(net.state_dict(), net_path)  # kept for held-out scoring
        with active_render("oriented", elem_px):  # directional crit-2, default placement
            ident = make_identity_ablated(net, hidden=hidden, n_blocks=n_blocks)
            c2d = crit2_emergence_delta(net, ident, DELTA_SLOPE, DELTA_ORD, baseline=None,
                                        placement_seed=None)
        std_final = r["std_final"]  # R,G,B final-block mean
        floor_held = bool(std_final[1] >= 0.9 * ANTICOLLAPSE_MARGIN[1])  # G carries the texels
        per_seed.append({"seed": sd, "net_path": net_path, "final_acc": r["final_acc"],
                         "final_ci": r["final_ci"], "block_accs": r["block_accs"],
                         "conv2_max_final": r["conv2_max_final"], "l_var_final": r["l_var_final"],
                         "std_final": std_final, "floor_held": floor_held,
                         "trials_to_converge": r["trials_to_converge"], "frozen_held": r["frozen_held"],
                         "crit2_emergence_delta": c2d})
    c1agg = crit1_aggregate([{"final_acc": s["final_acc"], "block_accs": s["block_accs"]}
                             for s in per_seed])
    c2_emerge_vec = [bool(s["crit2_emergence_delta"].get("emerges")) for s in per_seed]
    verdict = real_win_verdict(  # held-out checks not run here
        c1agg, c2_emerge_vec,
        {"conv2_max": max((s["conv2_max_final"] for s in per_seed), default=0.0),
         "task_support_mean_div": None, "parity_div_frac": None, "cosmetic_control_margin": None},
        held_out_confirmed=False)
    n_floor_held = sum(s["floor_held"] for s in per_seed)
    if c1agg["crit1_pass"] and all(c2_emerge_vec):
        routing = "(ii) mode-A candidate"
    elif n_floor_held >= (len(per_seed) // 2 + 1) and not c1agg["crit1_pass"]:
        routing = "(i) loop incompatible"
    elif n_floor_held < (len(per_seed) // 2 + 1):
        routing = "(iii) collapses"
    else:
        routing = "mixed: floor_held / crit-1 split across seeds"
    results["per_seed"] = per_seed
    results["classification"] = {"crit1_agg": c1agg, "crit2_emergence_vec": c2_emerge_vec,
                                 "n_floor_held": int(n_floor_held), "verdict": verdict, "routing": routing}
    if verbose:
        print(f"[iter11] crit1_pass={c1agg['crit1_pass']} (min={c1agg['per_seed_min_final']:.3f}) "
              f"floor_held={n_floor_held}/{len(per_seed)} crit2_emerge={sum(c2_emerge_vec)}/{len(per_seed)} "
              f"-> {verdict['label']}\n  routing: {routing}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print("wrote", out_json)
    return results


# P1: L_align = MSE(substrate(oriented), luminance render); BPTT through 240 loop steps blew up
def _align_target(stim, elem_px: int, device: str, gapped: bool = False,
                  align_hw: int = 4) -> torch.Tensor:
    """gapped=False: solid upsampled blocks. gapped=True: 1 px per cell centre, gaps open"""
    from mvbasnn.tasks.curve_tracing import render_rgb
    lum = rgb_to_input(render_rgb(stim))  # (1,3,grid,grid)
    if not gapped:
        tgt = lum.repeat_interleave(elem_px, dim=2).repeat_interleave(elem_px, dim=3)  # solid blocks
        return tgt.to(device).clamp(0.0, 1.0)
    import torch.nn.functional as _F
    g = lum.shape[-1]; H = g * elem_px; c = elem_px // 2
    tgt = torch.zeros(1, 3, H, H)
    tgt[0, :, c::elem_px, c::elem_px] = lum[0]  # 1 px per cell centre, gaps kept
    # figure channel dilated 2*align_hw+1 so neighbours connect but the bottleneck gaps stay open;
    # cue (ch0) and endpoints (ch2) only 3x3, wider smears them and kills crit-1
    fig_k = 2 * align_hw + 1
    tgt[0, 1:2] = _F.max_pool2d(tgt[0:1, 1:2], kernel_size=fig_k, stride=1, padding=align_hw)[0]
    tgt[0, 0:1] = _F.max_pool2d(tgt[0:1, 0:1], kernel_size=3, stride=1, padding=1)[0]
    tgt[0, 2:3] = _F.max_pool2d(tgt[0:1, 2:3], kernel_size=3, stride=1, padding=1)[0]
    return tgt.to(device).clamp(0.0, 1.0)


class Stage2BAlignTrainer:

    def __init__(self, model: Stage2ANet, lr: float = DEFAULT_LR):
        self.m = model
        trainable = [p for p in model.substrate.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(trainable, lr=lr)
        self.n_trainable = sum(p.numel() for p in trainable)

    def step(self, oriented_input: torch.Tensor, target: torch.Tensor) -> Dict:
        sub_out, _info = self.m.substrate(oriented_input.clamp(0.0, 1.0))
        loss = torch.mean((sub_out - target) ** 2)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            std_c = sub_out[0].reshape(3, -1).std(dim=1, unbiased=False)
        return {"l_align": float(loss.item()), "std_per_channel": [float(x) for x in std_c.cpu()]}


def run_curriculum_2b_align(stage1_path: Optional[str], gamma2: float, seed: int,
                            ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"), grid: Optional[int] = None,
                            lengths=(3, 4, 5, 6, 7), advance_acc: float = 0.85,
                            min_trials_per_stage: int = 2000, budget: int = 55000, test_every: int = 500,
                            test_n: int = 500, lr: float = 1e-3, device: Optional[str] = None,
                            verbose: bool = True, hidden: int = 8, n_blocks: int = 1,
                            elem_px: int = 5, gapped: bool = False, align_hw: int = 4,
                            t_sub: int = 6) -> Dict:
    """one P1 arm on the oriented task, FF + warm loop frozen. gapped picks the A or A' target;
    crit-1 goes through the frozen loop, training never runs it."""
    from mvbasnn.rate_loop.curriculum import REWARD  # noqa: F401
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, seed=seed,
                       device=device, freeze_loop=True, hidden=hidden, n_blocks=n_blocks, t_sub=t_sub)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BAlignTrainer(net, lr=lr)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp()

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    # finished stages only: if the budget runs out mid-stage, sum(stage_trials) < total_trials
    stage_trials = []
    block_accs: List[float] = []; conv2_max_traj: List[float] = []
    l_align_block: List[float] = []; l_align_run: List[float] = []; std_block: List[List[float]] = []
    std_run: List[List[float]] = []
    trials_to_converge = None; frozen_held = True
    with active_render("oriented", elem_px):
        while total < budget and li < len(lengths):
            cur_max = lengths[li]
            length = int(rng.integers(min_len, cur_max + 1))
            s = make_curve_stimulus(rng, length, grid)
            oriented_input = rgb_to_input(render(s)).to(device)
            target = _align_target(s, elem_px, device, gapped=gapped, align_hw=align_hw)   # A or A'
            out = trainer.step(oriented_input, target)
            l_align_run.append(out["l_align"]); std_run.append(out["std_per_channel"])
            trials_at_stage += 1; total += 1
            if total % test_every == 0:
                if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                    frozen_held = False
                    raise AssertionError(f"FF or loop moved at trial {total}")
                acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
                block_accs.append(acc); conv2_max_traj.append(_conv2_max())
                l_align_block.append(float(np.mean(l_align_run[-test_every:])))
                std_block.append([float(np.mean([s2[c] for s2 in std_run[-test_every:]])) for c in range(3)])
                if verbose:
                    print(f"  [P1 g{gamma2} s{seed}] trial {total:6d} max-len {cur_max} acc {acc:.3f} "
                          f"l_align {l_align_block[-1]:.4e} std {[round(x,3) for x in std_block[-1]]} "
                          f"conv2 {conv2_max_traj[-1]:.3f}")
                if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                    if li == len(lengths) - 1:
                        stage_trials.append(trials_at_stage); trials_to_converge = total; break
                    stage_trials.append(trials_at_stage); li += 1; trials_at_stage = 0
        final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                                   device, return_ci=True)
    return {"gamma2": gamma2, "seed": seed, "net": net,
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "conv2_max_traj": conv2_max_traj, "conv2_max_final": _conv2_max(),
            "l_align_block": l_align_block, "std_block": std_block,
            "l_align_final": float(l_align_block[-1]) if l_align_block else float("nan"),
            "std_final": std_block[-1] if std_block else [float("nan")] * 3,
            "total_trials": total, "frozen_held": frozen_held,
            "stage_lengths": list(lengths), "stage_trials": stage_trials}


@torch.no_grad()
def _noloop_ablation_acc(net, grid: int, test_n: int, length: int, device: str, elem_px: int) -> float:
    """crit-1 with the loop off (t_max=1, min_iters=1). both curves are figure, so near chance without tracing"""
    from mvbasnn.tasks.curve_tracing import active_render
    from mvbasnn.common.seeding import make_rng
    t_max_save, min_iters_save = net.sidecar.t_max, net.sidecar.min_iters
    net.sidecar.t_max, net.sidecar.min_iters = 1, 1
    try:
        with active_render("oriented", elem_px):
            acc = float(_evaluate_2b(net, make_rng(99_999), test_n, length, grid, device))
    finally:
        net.sidecar.t_max, net.sidecar.min_iters = t_max_save, min_iters_save
    return acc


def run_p1_sweep(stage1_path: str = _repo("results/checkpoints/loop_relearnn.pt"),
                 seeds=(0, 1, 2, 3, 4), gamma2: float = 0.5, hidden: int = 64, n_blocks: int = 3,
                 elem_px: int = 5, budget: int = 55000, test_every: int = 500, test_n: int = 500,
                 lr: float = 1e-3, device: Optional[str] = None,
                 out_json: str = str(ARTIFACTS_DIR / "p1_verdict.json"), verbose: bool = True,
                 gapped: bool = False, align_hw: int = 4) -> Dict:
    import json
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from mvbasnn.spiking_port.confirm_harness import (crit2_emergence_delta, crit2_latency_2b, crit1_aggregate, real_win_verdict,
                                 GO_BAR, FROZEN_BASELINE_SHA, DELTA_SLOPE, DELTA_ORD)
    from mvbasnn.tasks.curve_tracing import active_render
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid

    results = {
        "meta": {"stage1_path": stage1_path, "gamma2": gamma2, "hidden": hidden, "n_blocks": n_blocks,
                 "elem_px": elem_px, "compute_grid": grid * elem_px,
                 "t_max": DEFAULT.task.oriented_settle_tmax, "budget": budget, "seeds": list(seeds),
                 "GO_BAR": GO_BAR, "frozen_harness_baseline_sha": FROZEN_BASELINE_SHA, "device": device,
                 "gapped": gapped, "align_hw": align_hw},
        "per_seed": [], "classification": {},
    }
    per_seed = []
    det_mode = None
    from mvbasnn.common.seeding import deterministic_mode
    for sd in seeds:
        # before any rng; nets differ from pre-determinism runs
        det_mode = deterministic_mode(sd)
        results["meta"]["determinism_mode"] = det_mode
        r = run_curriculum_2b_align(stage1_path=stage1_path, gamma2=gamma2, seed=sd, hidden=hidden,
                                    n_blocks=n_blocks, elem_px=elem_px, budget=budget, test_every=test_every,
                                    test_n=test_n, lr=lr, device=device, verbose=verbose,
                                    gapped=gapped, align_hw=align_hw)
        net = r["net"]
        _SCRATCH.mkdir(exist_ok=True); net_path = rf".scratch_tmp/front_end_seed{sd}.pt"
        torch.save(net.state_dict(), net_path)
        abl_acc = _noloop_ablation_acc(net, grid, test_n, 7, device, elem_px)  # loop off
        with active_render("oriented", elem_px):
            ident = make_identity_ablated(net, hidden=hidden, n_blocks=n_blocks)
            c2d = crit2_emergence_delta(net, ident, DELTA_SLOPE, DELTA_ORD, baseline=None,
                                        placement_seed=None)  # confounded (dead identity baseline), logged only
            c2abs = crit2_latency_2b(net, placement_seed=None)  # the one we score
        ablation_ok = bool(abl_acc < 0.65)  # near chance = the loop does the binding
        per_seed.append({"seed": sd, "net_path": net_path, "final_acc": r["final_acc"],
                         "final_ci": r["final_ci"], "block_accs": r["block_accs"],
                         "conv2_max_final": r["conv2_max_final"], "l_align_final": r["l_align_final"],
                         "std_final": r["std_final"], "noloop_ablation_acc": abl_acc,
                         "ablation_ok": ablation_ok, "trials_to_converge": r["trials_to_converge"],
                         "frozen_held": r["frozen_held"], "crit2_emergence_delta": c2d,
                         "crit2_absolute": {k: c2abs.get(k) for k in ("passes", "ordering_holds", "selectivity_holds", "evaluable", "nonconvergent_frac")}})
    c1agg = crit1_aggregate([{"final_acc": s["final_acc"], "block_accs": s["block_accs"]}
                             for s in per_seed])
    c2_emerge_vec = [bool(s["crit2_absolute"].get("passes")) for s in per_seed]
    # the conv2_floor proxy is off in this regime
    direct_nonidentity_3a = [bool(s["ablation_ok"] and s["crit2_absolute"].get("selectivity_holds")) for s in per_seed]
    verdict = real_win_verdict(  # TODO 3a in here is still the old conv2_floor, direct_nonidentity_3a supersedes it
        c1agg, c2_emerge_vec,
        {"conv2_max": max((s["conv2_max_final"] for s in per_seed), default=0.0),
         "task_support_mean_div": None, "parity_div_frac": None, "cosmetic_control_margin": None},
        held_out_confirmed=False)
    n_ablation_ok = sum(s["ablation_ok"] for s in per_seed)
    results["per_seed"] = per_seed
    results["classification"] = {"crit1_agg": c1agg,
                                 "crit2_absolute_pass_vec": c2_emerge_vec,
                                 "crit2_directional_vec": [bool(s["crit2_emergence_delta"].get("emerges")) for s in per_seed],  # confounded
                                 "direct_nonidentity_3a": direct_nonidentity_3a,
                                 "verdict_legacy_conv2_floor_3a": verdict,
                                 "n_ablation_ok": int(n_ablation_ok),
                                 "ablation_acc_by_seed": [s["noloop_ablation_acc"] for s in per_seed]}
    if verbose:
        print(f"[P1] crit1_pass={c1agg['crit1_pass']} (min={c1agg['per_seed_min_final']:.3f}) "
              f"abs-crit2={sum(c2_emerge_vec)}/{len(per_seed)} "
              f"direct-nonid-3a={sum(direct_nonidentity_3a)}/{len(per_seed)} "
              f"ablation~chance={n_ablation_ok}/{len(per_seed)} -> {verdict['label']}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print(f"wrote {out_json}")
    return results


# two-compartment cell at the loop seam
# h = g_b*(1+f(g_a)) + gamma(g_b)*beta(g_a); g_b basal (substrate), g_a apical (Y^1, detached)
def build_2b_cell_net(stage1_path: Optional[str] = None,
                      ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                      gamma2: float = 0.5, hidden: int = 64, n_blocks: int = 3,
                      seed: int = 0, device: str = "cpu", c_nr: float = 2.0,
                      identity: bool = False, mode: str = "asymmetric", k: int = 1,
                      freeze_substrate: bool = False, cell_locus: str = "input_seam",
                      t_sub: int = 6) -> Stage2ANet:
    # build_2b_net(freeze_loop=True) + cell on net.cell, outside the side-car
    net = build_2b_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, hidden=hidden,
                       n_blocks=n_blocks, seed=seed, device=device, freeze_loop=True, t_sub=t_sub)
    if cell_locus == "ff2_drive":
        # basal = FF_2 output, apical = Y^1, both c1 channels
        c_b = c_a = net.sidecar.channels[1]
    else:  # input_seam: basal = the drive (c0)
        c_b, c_a = net.sidecar.channels[0], net.sidecar.channels[1]
    eff_mode = "identity" if identity else mode
    net.cell = GatedAsymmetricCell(c_b, c_a, c_nr=c_nr, mode=eff_mode, k=k).to(device)
    net.cell_locus = cell_locus
    if freeze_substrate:  # C1: substrate is a fixed basal
        for p in net.substrate.parameters():
            p.requires_grad_(False)
        net.substrate.eval()
    return net


class Stage2BCellAlignTrainer:
    """substrate + cell apical maps on L_align = MSE(h, target); the substrate only gets gradient via the basal path"""

    def __init__(self, model: Stage2ANet, lr: float = DEFAULT_LR):
        assert model.cell is not None, "needs a net with a cell"
        self.m = model
        trainable = [p for p in model.substrate.parameters() if p.requires_grad]
        trainable += [p for p in model.cell.parameters() if p.requires_grad]
        # C1-LIF has nothing to train: opt=None, just measure
        self.opt = torch.optim.Adam(trainable, lr=lr) if trainable else None
        self.n_trainable = sum(p.numel() for p in trainable)

    def detached_apical(self, rgb_rate: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            gates = self.m.ff(rgb_rate)
            _q, info = self.m.sidecar(gates, stimulus_drive=rgb_rate, cell=self.m.cell)
        return info["Y"][1].detach()

    def step(self, oriented_input: torch.Tensor, target: torch.Tensor) -> Dict:
        rgb_rate, _ = self.m.substrate(oriented_input.clamp(0.0, 1.0))  # basal, with grad
        y1_apical = self.detached_apical(rgb_rate)  # apical, detached
        h = self.m.cell(rgb_rate, y1_apical)
        loss = torch.mean((h - target) ** 2)
        if self.opt is not None:
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        with torch.no_grad():
            std_c = h[0].reshape(h.shape[1], -1).std(dim=1, unbiased=False)
        return {"l_align": float(loss.item()), "std_per_channel": [float(x) for x in std_c.cpu()]}


def detach_attestation(net: Stage2ANet, oriented_input: torch.Tensor,
                       target: torch.Tensor, frozen_substrate: bool = False) -> Dict:
    """sentinel s on the loop input: detached -> s.grad None, no-detach control -> s.grad set"""
    cell = net.cell
    dev = next(net.substrate.parameters()).device

    def _split_grad(p_iter):
        return any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in p_iter)

    # detached path
    rgb_rate, _ = net.substrate(oriented_input.clamp(0.0, 1.0))
    s = torch.nn.Parameter(torch.tensor(1.0, device=dev))
    gates = net.ff(rgb_rate)
    _q, info = net.sidecar(gates, stimulus_drive=rgb_rate * s, cell=cell)  # s only touches the loop
    y1 = info["Y"][1]
    apical_connected_pre_detach = bool(y1.requires_grad and y1.grad_fn is not None)
    y1_detached = y1.detach()
    apical_connected_detached = bool(y1_detached.requires_grad and y1_detached.grad_fn is not None)
    h = cell(rgb_rate, y1_detached)  # basal = rgb_rate, not *s
    loss = torch.mean((h - target) ** 2)
    net.zero_grad(set_to_none=True)
    loss.backward()
    s_grad_is_none_detached = s.grad is None
    s_grad_detached = 0.0 if s.grad is None else float(s.grad.abs().sum().item())
    sub_has_grad = _split_grad(p for p in net.substrate.parameters() if p.requires_grad)
    cell_has_grad = _split_grad(p for p in cell.parameters() if p.requires_grad)
    loop_has_grad = _split_grad(net.sidecar.parameters())

    # control, no detach
    rgb_rate2, _ = net.substrate(oriented_input.clamp(0.0, 1.0))
    s2 = torch.nn.Parameter(torch.tensor(1.0, device=dev))
    gates2 = net.ff(rgb_rate2)
    _q2, info2 = net.sidecar(gates2, stimulus_drive=rgb_rate2 * s2, cell=cell)
    y1c = info2["Y"][1]
    apical_connected_control = bool(y1c.requires_grad and y1c.grad_fn is not None)
    h2 = cell(rgb_rate2, y1c)
    loss2 = torch.mean((h2 - target) ** 2)
    net.zero_grad(set_to_none=True)
    loss2.backward()
    s_grad_is_none_control = s2.grad is None
    s_grad_control = 0.0 if s2.grad is None else float(s2.grad.abs().sum().item())

    # C1 (frozen substrate): the substrate must not get grad
    substrate_ok = (not sub_has_grad) if frozen_substrate else sub_has_grad
    passes = (s_grad_is_none_detached and (not apical_connected_detached)
              and substrate_ok and cell_has_grad and (not loop_has_grad)
              and (not s_grad_is_none_control) and apical_connected_control
              and apical_connected_pre_detach)
    return {"sentinel_grad_is_none_detached": bool(s_grad_is_none_detached),  # want True
            "sentinel_grad_is_none_control": bool(s_grad_is_none_control),  # want False
            "apical_graph_connected_detached": bool(apical_connected_detached),
            "apical_graph_connected_control": bool(apical_connected_control),
            "sentinel_grad_detached": s_grad_detached,
            "sentinel_grad_no_detach_control": s_grad_control,
            "frozen_substrate": bool(frozen_substrate),
            "substrate_gets_grad": bool(sub_has_grad),
            "substrate_invariant_ok": bool(substrate_ok),
            "cell_gets_grad": bool(cell_has_grad),
            "loop_gets_grad": bool(loop_has_grad), "passes": bool(passes)}


@torch.no_grad()
def apical_shuffle_guard(net: Stage2ANet, oriented_input: torch.Tensor, target: torch.Tensor,
                        perm: Optional[torch.Tensor] = None) -> Dict:
    """shuffle Y^1 across the batch at fixed basal: a cell that pairs them gets worse (ratio >> 1), a passthrough stays ~1"""
    b = oriented_input.shape[0]
    dev = next(net.substrate.parameters()).device
    rgb_rate, _ = net.substrate(oriented_input.clamp(0.0, 1.0))
    gates = net.ff(rgb_rate)
    _q, info = net.sidecar(gates, stimulus_drive=rgb_rate, cell=net.cell)
    y1 = info["Y"][1]
    if perm is None:
        perm = torch.roll(torch.arange(b, device=dev), 1)  # fixed non-identity permutation
    l_true = float(torch.mean((net.cell(rgb_rate, y1) - target) ** 2).item())
    l_shuf = float(torch.mean((net.cell(rgb_rate, y1[perm]) - target) ** 2).item())
    return {"l_align_true": l_true, "l_align_shuffled": l_shuf,
            "degradation_ratio": float(l_shuf / max(l_true, 1e-12))}


def _shuffle_guard_power_demo(device: str = "cpu") -> Dict:
    # synthetic: an apical-using cell degrades under the shuffle, the identity cell does not
    torch.manual_seed(0)
    b, c_b, c_a, h = 8, 3, 1, 16
    g_b = torch.rand(b, c_b, h, h, device=device) + 0.1
    g_a = torch.randn(b, c_a, h, h, device=device)
    perm = torch.roll(torch.arange(b, device=device), 1)
    cell = GatedAsymmetricCell(c_b, c_a, c_nr=2.0).to(device)  # hand-set nonzero maps
    torch.nn.init.normal_(cell.f_map.weight, std=0.5)
    torch.nn.init.normal_(cell.beta_map.weight, std=0.5)
    with torch.no_grad():
        tgt = cell(g_b, g_a)
        l_true = float(torch.mean((cell(g_b, g_a) - tgt) ** 2))  # ~0
        l_shuf = float(torch.mean((cell(g_b, g_a[perm]) - tgt) ** 2))  # >> 0 if apical-using
        lif = GatedAsymmetricCell(c_b, c_a, identity=True).to(device)
        tgt2 = lif(g_b, g_a)
        l_true_id = float(torch.mean((lif(g_b, g_a) - tgt2) ** 2))
        l_shuf_id = float(torch.mean((lif(g_b, g_a[perm]) - tgt2) ** 2))
    passes = (l_shuf > 10.0 * max(l_true, 1e-9)) and (abs(l_shuf_id - l_true_id) < 1e-9)
    return {"apical_cell_L_true": l_true, "apical_cell_L_shuffled": l_shuf,
            "identity_cell_L_true": l_true_id, "identity_cell_L_shuffled": l_shuf_id,
            "passes": bool(passes)}


def run_curriculum_2b_cell_align(stage1_path: Optional[str], gamma2: float, seed: int,
                                 ff_path: str = _repo("results/checkpoints/scale_selection_group.pt"),
                                 grid: Optional[int] = None, lengths=(3, 4, 5, 6, 7),
                                 advance_acc: float = 0.85, min_trials_per_stage: int = 2000,
                                 budget: int = 55000, test_every: int = 500, test_n: int = 500,
                                 lr: float = 1e-3, device: Optional[str] = None, verbose: bool = True,
                                 hidden: int = 64, n_blocks: int = 3, elem_px: int = 5,
                                 gapped: bool = True, align_hw: int = 4, c_nr: float = 2.0,
                                 identity: bool = False, mode: str = "asymmetric", k: int = 1,
                                 freeze_substrate: bool = False) -> Dict:
    """one cell arm: substrate + cell co-train on L_align, FF + warm loop frozen. identity=True is the matched LIF arm."""
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_2b_cell_net(stage1_path=stage1_path, ff_path=ff_path, gamma2=gamma2, hidden=hidden,
                            n_blocks=n_blocks, seed=seed, device=device, c_nr=c_nr, identity=identity,
                            mode=mode, k=k, freeze_substrate=freeze_substrate)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BCellAlignTrainer(net, lr=lr)

    def _ff_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in net.ff.parameters())).item())

    def _loop_fp() -> float:
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum()
                                     for p in net.sidecar.parameters())).item())

    def _cell_fp() -> float:
        ps = [p for p in net.cell.parameters()]
        return float(torch.sqrt(sum((p.detach().double() ** 2).sum() for p in ps)).item()) if ps else 0.0

    def _conv2_max() -> float:
        return float(max(b.conv2.weight.abs().max().item() for b in net.substrate.blocks))
    ff_fp0 = _ff_fp(); loop_fp0 = _loop_fp(); cell_fp0 = _cell_fp()

    min_len = lengths[0]; li = 0; trials_at_stage = 0; total = 0
    block_accs: List[float] = []; conv2_max_traj: List[float] = []
    l_align_block: List[float] = []; l_align_run: List[float] = []
    trials_to_converge = None; frozen_held = True
    with active_render("oriented", elem_px):
        while total < budget and li < len(lengths):
            cur_max = lengths[li]
            length = int(rng.integers(min_len, cur_max + 1))
            s = make_curve_stimulus(rng, length, grid)
            oriented_input = rgb_to_input(render(s)).to(device)
            target = _align_target(s, elem_px, device, gapped=gapped, align_hw=align_hw)
            out = trainer.step(oriented_input, target)
            l_align_run.append(out["l_align"])
            trials_at_stage += 1; total += 1
            if total % test_every == 0:
                if (not net.ff.is_frozen) or _ff_fp() != ff_fp0 or _loop_fp() != loop_fp0:
                    frozen_held = False
                    raise AssertionError(f"FF or loop moved at trial {total}")
                acc = float(_evaluate_2b(net, make_rng(10_000 + li), test_n, cur_max, grid, device))
                block_accs.append(acc); conv2_max_traj.append(_conv2_max())
                l_align_block.append(float(np.mean(l_align_run[-test_every:])))
                if verbose:
                    print(f"  [cell g{gamma2} s{seed} id{int(identity)}] trial {total:6d} max-len {cur_max} "
                          f"acc {acc:.3f} l_align {l_align_block[-1]:.4e} conv2 {conv2_max_traj[-1]:.3f} "
                          f"cell_fp {_cell_fp():.4f}")
                if trials_at_stage >= min_trials_per_stage and acc >= advance_acc:
                    if li == len(lengths) - 1:
                        trials_to_converge = total; break
                    li += 1; trials_at_stage = 0
        final_acc, final_ci, n_eval = _evaluate_2b(net, make_rng(99_999), test_n, lengths[-1], grid,
                                                   device, return_ci=True)
    cell_moved = (not identity) and (_cell_fp() != cell_fp0)
    return {"gamma2": gamma2, "seed": seed, "net": net, "identity": bool(identity),
            "final_acc": float(final_acc), "final_ci": [float(final_ci[0]), float(final_ci[1])],
            "n_eval": int(n_eval), "trials_to_converge": trials_to_converge,
            "block_accs": block_accs, "conv2_max_traj": conv2_max_traj, "conv2_max_final": _conv2_max(),
            "l_align_block": l_align_block, "l_align_final": float(l_align_block[-1]) if l_align_block else float("nan"),
            "total_trials": total, "frozen_held": frozen_held,
            "cell_moved": bool(cell_moved), "cell_fp_final": _cell_fp(), "c_nr": c_nr}


# RE at h (not Y^1), bound = target pixels, unbound = distractor
@torch.no_grad()
def cell_locus_re(net: Stage2ANet, stim, elem_px: int, device: str, ablate_beta: bool = False) -> Dict:
    from mvbasnn.tasks.curve_tracing import render
    x = rgb_to_input(render(stim)).to(device).clamp(0.0, 1.0)
    rgb_rate, _ = net.substrate(x)
    gates = net.ff(rgb_rate)
    _q, info = net.sidecar(gates, stimulus_drive=rgb_rate, cell=net.cell)
    y1 = info["Y"][1]
    h_on = net.cell(rgb_rate, y1, ablate_beta=ablate_beta)
    h_off = rgb_rate  # f=beta=0 -> h=g_b
    re_px = (h_on - h_off).mean(dim=1)[0]  # (H,W)
    H = rgb_rate.shape[-1]; c = elem_px // 2
    bound = torch.zeros(H, H, dtype=torch.bool, device=re_px.device)
    unbound = torch.zeros(H, H, dtype=torch.bool, device=re_px.device)
    for (r, cc) in stim.target_path:
        rr, ccc = r * elem_px + c, cc * elem_px + c
        if 0 <= rr < H and 0 <= ccc < H:
            bound[rr, ccc] = True
    for (r, cc) in stim.distractor_path:
        rr, ccc = r * elem_px + c, cc * elem_px + c
        if 0 <= rr < H and 0 <= ccc < H:
            unbound[rr, ccc] = True
    re_bound = float(re_px[bound].mean()) if bool(bound.any()) else float("nan")
    re_unbound = float(re_px[unbound].mean()) if bool(unbound.any()) else float("nan")
    sel = bound | unbound
    re_all = float(re_px[sel].mean()) if bool(sel.any()) else float("nan")
    return {"RE": re_all, "RE_bound": re_bound, "RE_unbound": re_unbound,
            "RE_specific": re_bound - re_unbound}


@torch.no_grad()
def re_coincidence_probe(net: Stage2ANet, elem_px: int, device: str, n_stims: int = 64,
                         seed: int = 77, grid: Optional[int] = None, ablate_beta: bool = False) -> Dict:
    # mean RE over n_stims, plus the fraction with RE_specific > 0; identity cell gives 0 by construction
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    rng = make_rng(seed)
    re, reb, reu, res, pos = [], [], [], [], 0
    with active_render("oriented", elem_px):
        for _ in range(n_stims):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            d = cell_locus_re(net, s, elem_px, device, ablate_beta=ablate_beta)
            if not (np.isnan(d["RE_bound"]) or np.isnan(d["RE_unbound"])):
                re.append(d["RE"]); reb.append(d["RE_bound"]); reu.append(d["RE_unbound"])
                res.append(d["RE_specific"]); pos += int(d["RE_specific"] > 0)
    n = max(len(res), 1)
    return {"n_stims": len(res), "RE_mean": float(np.mean(re)) if re else float("nan"),
            "RE_bound_mean": float(np.mean(reb)) if reb else float("nan"),
            "RE_unbound_mean": float(np.mean(reu)) if reu else float("nan"),
            "RE_specific_mean": float(np.mean(res)) if res else float("nan"),
            "RE_specific_frac_positive": pos / n}


@torch.no_grad()
def basal_scaling_probe(net: Stage2ANet, elem_px: int, device: str, n_stims: int = 16,
                        scales=(0.2, 0.5, 1.0, 1.5), seed: int = 88, grid: Optional[int] = None) -> Dict:
    """dRE/dscale(g_b) at beta=0, Y^1 fixed, target pixels"""
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    rng = make_rng(seed)
    slopes = []
    re_by_scale = {float(s): [] for s in scales}
    with active_render("oriented", elem_px):
        for _ in range(n_stims):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            x = rgb_to_input(render(s)).to(device).clamp(0.0, 1.0)
            rgb_rate, _ = net.substrate(x)
            gates = net.ff(rgb_rate)
            _q, info = net.sidecar(gates, stimulus_drive=rgb_rate, cell=net.cell)
            y1 = info["Y"][1]
            H = rgb_rate.shape[-1]; c = elem_px // 2
            bnd = torch.zeros(H, H, dtype=torch.bool, device=rgb_rate.device)
            for (r, cc) in s.target_path:
                rr, ccc = r * elem_px + c, cc * elem_px + c
                if 0 <= rr < H and 0 <= ccc < H:
                    bnd[rr, ccc] = True
            if not bool(bnd.any()):
                continue
            re_s = []
            for sc in scales:
                h = net.cell(rgb_rate * float(sc), y1, ablate_beta=True)  # beta=0 (multiplicative leg only)
                re_px = (h - rgb_rate * float(sc)).mean(dim=1)[0]
                val = float(re_px[bnd].mean())
                re_s.append(val); re_by_scale[float(sc)].append(val)
            sl = float(np.polyfit(np.array(scales, dtype=float), np.array(re_s), 1)[0])  # dRE/ds at beta=0
            slopes.append(sl)
    return {"n_stims": len(slopes),
            "dRE_dscale_beta0_mean": float(np.mean(slopes)) if slopes else float("nan"),
            "dRE_dscale_beta0_frac_positive": float(np.mean([x > 0 for x in slopes])) if slopes else float("nan"),
            "RE_by_scale_beta0_mean": {s: (float(np.mean(v)) if v else float("nan")) for s, v in re_by_scale.items()}}


def basal_sufficiency_probe(net: Stage2ANet, elem_px: int, device: str, n_stims: int = 8,
                            n_steps: int = 150, lr: float = 5e-3, seed: int = 91,
                            grid: Optional[int] = None) -> Dict:
    # free 1x1 conv on [g_b, Y^1]; sufficient if MSE < 0.5 * substrate-alone
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    import torch.nn.functional as F
    grid = grid or DEFAULT.task.grid
    rng = make_rng(seed)
    c_b, c_a = net.sidecar.channels[0], net.sidecar.channels[1]
    feats, tgts = [], []
    with torch.no_grad(), active_render("oriented", elem_px):
        for _ in range(n_stims):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            x = rgb_to_input(render(s)).to(device).clamp(0.0, 1.0)
            rgb_rate, _ = net.substrate(x)
            gates = net.ff(rgb_rate)
            _q, info = net.sidecar(gates, stimulus_drive=rgb_rate, cell=net.cell)
            y1 = info["Y"][1]
            feats.append(torch.cat([rgb_rate, y1], dim=1))  # [g_b ; Y^1]
            tgts.append(_align_target(s, elem_px, device, gapped=True))
    feat = torch.cat(feats, 0); tgt = torch.cat(tgts, 0)
    l_baseline = float(torch.mean((feat[:, :c_b] - tgt) ** 2).item())  # substrate-alone (identity) MSE
    readout = torch.nn.Conv2d(c_b + c_a, c_b, kernel_size=1).to(device)  # unconstrained reference
    opt = torch.optim.Adam(readout.parameters(), lr=lr)
    l_final = l_baseline
    for _ in range(n_steps):
        out = readout(feat)
        loss = torch.mean((out - tgt) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        l_final = float(loss.item())
    return {"L_baseline_substrate_alone": l_baseline, "L_reference_readout": l_final,
            "drop_fraction": float(1.0 - l_final / max(l_baseline, 1e-12)),
            "basal_sufficient": bool(l_final < 0.5 * l_baseline)}


def g1_decision(re_mean: float, re_specific_mean: float, v1_realistic: bool, guards_pass: bool,
                re_present_thresh: float = 1e-3, spec_thresh: float = 0.0) -> str:
    # order matters, RE-absent first
    if not (re_mean > re_present_thresh):
        return "cell adds nothing (RE absent)"
    if not (re_specific_mean > spec_thresh):
        return "FAIL-AMBIGUOUS (uniform lift)"
    if not guards_pass:
        return "VOID (shuffle no effect)"
    if not v1_realistic:
        return "PARTIAL (rates)"
    return "SUPPORTED (specific RE)"


def _post_train_shuffle(net: Stage2ANet, elem_px: int, device: str, n: int = 8, seed: int = 2000,
                        grid: Optional[int] = None) -> Dict:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = grid or DEFAULT.task.grid
    rng = make_rng(seed)
    ins, tgts = [], []
    with active_render("oriented", elem_px):
        for _ in range(n):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            ins.append(rgb_to_input(render(s)).to(device))
            tgts.append(_align_target(s, elem_px, device, gapped=True))
    return apical_shuffle_guard(net, torch.cat(ins, 0), torch.cat(tgts, 0))


def run_head_to_head(stage1_path: Optional[str], seeds=(0, 1, 2, 3, 4), c_nr: float = 0.1,
                     hidden: int = 64, n_blocks: int = 3, gamma2: float = 0.5, elem_px: int = 5,
                     budget: int = 55000, gapped: bool = True, device: Optional[str] = None,
                     out_json: str = str(ARTIFACTS_DIR / "h2h_verdict.json"), verbose: bool = True,
                     re_n_stims: int = 64, save_prefix: str = str(ARTIFACTS_DIR / "h2h"),
                     test_every: int = 1000, test_n: int = 200) -> Dict:
    # tpn vs lif cell, same seeds
    import json
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = {"c_nr": c_nr, "budget": budget, "seeds": list(seeds), "hidden": hidden,
               "n_blocks": n_blocks, "gamma2": gamma2, "gapped": gapped, "elem_px": elem_px,
               "device": device, "arms": {}}
    def _dump():
        if out_json:
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2, default=_jsonable)
    for arm, identity in (("tpn", False), ("lif", True)):
        per_seed = []
        results["arms"][arm] = {"per_seed": per_seed, "complete": False}  # partial survives a crash
        for sd in seeds:
            if verbose:
                print(f"\n== {arm} seed {sd} ==")
            r = run_curriculum_2b_cell_align(stage1_path=stage1_path, gamma2=gamma2, seed=sd,
                                             c_nr=c_nr, identity=identity, hidden=hidden,
                                             n_blocks=n_blocks, elem_px=elem_px, budget=budget,
                                             gapped=gapped, device=device, verbose=verbose,
                                             test_every=test_every, test_n=test_n)
            net = r["net"]
            net_path = rf"{save_prefix}_{arm}_seed{sd}.pt"
            torch.save(net.state_dict(), net_path)
            re = re_coincidence_probe(net, elem_px, device, n_stims=re_n_stims, seed=1000 + sd)
            shuf = _post_train_shuffle(net, elem_px, device, n=8, seed=2000 + sd)
            v1_real = True  # rgb_rate is a per-step firing prob in [0,1]
            guards = True if identity else (shuf["degradation_ratio"] > 1.05)  # identity has no apical
            verdict = ("matched-control (identity)" if identity
                       else g1_decision(re["RE_mean"], re["RE_specific_mean"], v1_real, guards))
            row = {"seed": sd, "crit1_final_acc": r["final_acc"], "crit1_ci": r["final_ci"],
                   "frozen_held": r["frozen_held"], "cell_moved": r["cell_moved"],
                   "cell_fp_final": r["cell_fp_final"], "l_align_final": r["l_align_final"],
                   "RE": re, "shuffle": shuf, "g1_verdict": verdict, "net_path": net_path}
            per_seed.append(row)
            _dump()
            if verbose:
                print(f"  [{arm} s{sd}] crit1={r['final_acc']:.3f} RE_mean={re['RE_mean']:.4f} "
                      f"RE_specific={re['RE_specific_mean']:.4f} (+frac {re['RE_specific_frac_positive']:.2f}) "
                      f"shuffle_ratio={shuf['degradation_ratio']:.3f} -> {verdict}")
        crit1_min = min(s["crit1_final_acc"] for s in per_seed)
        re_spec_pos = sum(int(s["RE"]["RE_specific_mean"] > 0) for s in per_seed)
        re_present = sum(int(s["RE"]["RE_mean"] > 1e-3) for s in per_seed)
        supported = sum(int("SUPPORTED" in s["g1_verdict"]) for s in per_seed)
        results["arms"][arm].update({
            "crit1_min": crit1_min, "crit1_pass_85": bool(crit1_min >= 0.85),
            "RE_present_seeds": re_present, "RE_specific_positive_seeds": re_spec_pos,
            "g1_supported_seeds": supported,
            "RE_specific_robust": bool(re_spec_pos >= 4),
            "RE_specific_mean_over_seeds": float(np.mean([s["RE"]["RE_specific_mean"] for s in per_seed])),
            "complete": True,
        })
        _dump()
        if verbose:
            a = results["arms"][arm]
            print(f"\n{arm}: crit1_min={a['crit1_min']:.3f} (pass85={a['crit1_pass_85']}) "
                  f"RE_specific_positive={a['RE_specific_positive_seeds']}/{len(seeds)} "
                  f"supported={a['g1_supported_seeds']}/{len(seeds)}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2, default=_jsonable)
        if verbose:
            print(f"wrote {out_json}")
    return results


def run_c1_constrained(stage1_path: Optional[str], seeds=(0, 1, 2, 3, 4), c_nr: float = 0.1,
                       hidden: int = 64, n_blocks: int = 3, elem_px: int = 5, budget: int = 55000,
                       gapped: bool = True, device: Optional[str] = None,
                       out_json: str = str(ARTIFACTS_DIR / "c1_verdict.json"), verbose: bool = True,
                       re_n_stims: int = 64, test_every: int = 1000, test_n: int = 200, k: int = 1,
                       save_prefix: str = str(ARTIFACTS_DIR / "c1")) -> Dict:
    """C1: substrate frozen at gamma2=0, cell only. lif / sym / tpn"""
    import json
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    results = {"c_nr": c_nr,
               "budget": budget, "seeds": list(seeds), "hidden": hidden, "n_blocks": n_blocks, "k": k,
               "gapped": gapped, "elem_px": elem_px, "device": device, "arms": {}}

    def _dump():
        if out_json:
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2, default=_jsonable)

    # once; basal + Y^1 is the same for every arm
    suff_net = build_2b_cell_net(stage1_path=stage1_path, gamma2=0.0, seed=0, device=device,
                                 hidden=hidden, n_blocks=n_blocks, c_nr=c_nr, identity=True,
                                 freeze_substrate=True)
    suff_net.sidecar.grid = grid * elem_px; suff_net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    results["N2_sufficiency"] = basal_sufficiency_probe(suff_net, elem_px, device)
    if verbose:
        print(f"[C1] basal+Y1 sufficient={results['N2_sufficiency']['basal_sufficient']} "
              f"drop {results['N2_sufficiency']['drop_fraction']:.2f}")

    for arm, (mode, identity) in (("lif", ("identity", True)), ("sym", ("symmetric", False)),
                                  ("tpn", ("asymmetric", False))):
        per_seed = []
        results["arms"][arm] = {"per_seed": per_seed, "complete": False}
        for sd in seeds:
            if verbose:
                print(f"\n== C1 {arm} seed {sd} ==")
            arm_budget = min(budget, 2 * test_every) if identity else budget  # LIF: no-train ref -> short
            r = run_curriculum_2b_cell_align(stage1_path=stage1_path, gamma2=0.0, seed=sd, c_nr=c_nr,
                                             identity=identity, mode=mode, k=k, freeze_substrate=True,
                                             hidden=hidden, n_blocks=n_blocks, elem_px=elem_px,
                                             budget=arm_budget, gapped=gapped, device=device, verbose=verbose,
                                             test_every=test_every, test_n=test_n)
            net = r["net"]
            net_path = rf"{save_prefix}_{arm}_seed{sd}.pt"
            torch.save(net.state_dict(), net_path)
            row = {"seed": sd, "crit1_final_acc": r["final_acc"], "crit1_ci": r["final_ci"],
                   "frozen_held": r["frozen_held"], "cell_moved": r["cell_moved"], "net_path": net_path}
            if not identity:  # relay vs integration probes
                re_full = re_coincidence_probe(net, elem_px, device, n_stims=re_n_stims, seed=1000 + sd)
                re_b0 = re_coincidence_probe(net, elem_px, device, n_stims=re_n_stims, seed=1000 + sd,
                                             ablate_beta=True)
                bscale = basal_scaling_probe(net, elem_px, device, n_stims=re_n_stims // 2, seed=2000 + sd)
                shuf = _post_train_shuffle(net, elem_px, device, n=8, seed=3000 + sd)
                surv = (re_b0["RE_specific_mean"] / re_full["RE_specific_mean"]
                        if abs(re_full["RE_specific_mean"]) > 1e-12 else float("nan"))
                row.update({"RE_full": re_full, "RE_beta0": re_b0,
                            "RE_beta0_surviving_fraction": surv,
                            "basal_scaling_beta0": bscale,  # dRE/dg_b at beta=0
                            "shuffle": shuf})
            per_seed.append(row)
            _dump()
            if verbose and not identity:
                print(f"  [C1 {arm} s{sd}] crit1={r['final_acc']:.3f} RE_spec_full={re_full['RE_specific_mean']:.4e} "
                      f"RE_spec_b0={re_b0['RE_specific_mean']:.4e} surv_frac={surv:.2f} "
                      f"dRE/dgb(b0)={bscale['dRE_dscale_beta0_mean']:.4e}")
            elif verbose:
                print(f"  [C1 {arm} s{sd}] crit1={r['final_acc']:.3f} (no-train reference)")
        crit1_min = min(s["crit1_final_acc"] for s in per_seed)
        agg = {"crit1_min": crit1_min, "crit1_pass_85": bool(crit1_min >= 0.85), "complete": True}
        if not identity:
            agg["RE_beta0_surviving_frac_mean"] = float(np.nanmean([s["RE_beta0_surviving_fraction"] for s in per_seed]))
            agg["basal_scaling_beta0_slope_mean"] = float(np.nanmean([s["basal_scaling_beta0"]["dRE_dscale_beta0_mean"] for s in per_seed]))
            agg["RE_specific_full_positive_seeds"] = sum(int(s["RE_full"]["RE_specific_mean"] > 0) for s in per_seed)
        results["arms"][arm].update(agg)
        _dump()
        if verbose:
            print(f"C1 {arm}: crit1_min={crit1_min:.3f}" +
                  ("" if identity else f" beta0-surv-frac={agg['RE_beta0_surviving_frac_mean']:.2f} "
                   f"slope(b0)={agg['basal_scaling_beta0_slope_mean']:.3e}"))

    # integration call (provisional)
    tpn = results["arms"]["tpn"]; sym = results["arms"]["sym"]; lif = results["arms"]["lif"]
    tpn_beats_sym = tpn["crit1_min"] > sym["crit1_min"] + 0.02
    survives_b0 = tpn.get("RE_beta0_surviving_frac_mean", 0.0) > 0.3
    scales_gb = tpn.get("basal_scaling_beta0_slope_mean", 0.0) > 1e-4
    coincidence = tpn.get("RE_specific_full_positive_seeds", 0) >= 4
    results["integration_verdict_provisional"] = {
        "tpn_crit1_min": tpn["crit1_min"], "sym_crit1_min": sym["crit1_min"], "lif_crit1_min": lif["crit1_min"],
        "tpn_beats_sym": bool(tpn_beats_sym), "lift_survives_beta0": bool(survives_b0),
        "scales_with_gb": bool(scales_gb), "coincidence_specific_4of5": bool(coincidence),
        "basal_sufficient": bool(results["N2_sufficiency"]["basal_sufficient"]),
        "verdict": ("INTEGRATION-CONFIRMED (forced regime)"
                    if (survives_b0 and scales_gb and coincidence and tpn_beats_sym)
                    else "RELAY/FAIL-VACUOUS (lift collapses at beta=0)" if not survives_b0
                    else "capacity-confounded (TPN does not beat SYM)" if not tpn_beats_sym
                    else "inconclusive / cell adds nothing")}
    _dump()
    if verbose:
        print(f"\nC1 provisional: {results['integration_verdict_provisional']['verdict']}")
    return results


def _smoke_cell() -> None:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    elem_px = 5
    warm = _repo("results/checkpoints/loop_relearnn.pt")
    print(f"cell smoke, device={dev}")
    net = build_2b_cell_net(stage1_path=(warm if Path(warm).exists() else None), gamma2=0.5, seed=0,
                            device=dev, hidden=8, n_blocks=1, c_nr=0.2)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = 8  # short settle
    trainer = Stage2BCellAlignTrainer(net, lr=1e-3)
    print(f"cell c_b={net.cell.c_b} c_a={net.cell.c_a} c_nr={net.cell.c_nr} n_trainable={trainer.n_trainable}")

    ff_w0 = net.ff.ff0.weight.detach().clone()
    loop_w0 = net.sidecar.hidden1.ff.weight.detach().clone()
    sub_w0 = net.substrate.blocks[0].conv2.weight.detach().clone()
    cell_w0 = net.cell.f_map.weight.detach().clone()
    rng = make_rng(0)
    l_aligns = []
    last_input = last_target = None
    batch_inputs, batch_targets = [], []  # a B>1 batch for the shuffle guard
    with active_render("oriented", elem_px):
        # (a) composed forward finite
        s0 = make_curve_stimulus(rng, 5, grid)
        q, info = net(rgb_to_input(render(s0)).to(dev), record=False)
        print(f"(a) q finite={bool(torch.isfinite(q).all())} shape={tuple(q.shape)} steps={info['steps']}")
        # (b) a few co-train steps
        for k in range(6):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            oriented_input = rgb_to_input(render(s)).to(dev)
            target = _align_target(s, elem_px, dev, gapped=True)
            out = trainer.step(oriented_input, target)
            l_aligns.append(out["l_align"])
            last_input, last_target = oriented_input, target
            if k < 4:
                batch_inputs.append(oriented_input); batch_targets.append(target)
    batch_input = torch.cat(batch_inputs, dim=0)  # (4,3,H,W)
    batch_target = torch.cat(batch_targets, dim=0)
    ff_change = float((net.ff.ff0.weight - ff_w0).abs().max().item())
    loop_change = float((net.sidecar.hidden1.ff.weight - loop_w0).abs().max().item())
    sub_change = float((net.substrate.blocks[0].conv2.weight - sub_w0).abs().max().item())
    cell_change = float((net.cell.f_map.weight - cell_w0).abs().max().item())
    finite = all(np.isfinite(l_aligns))
    print(f"(b) l_align {[round(x,5) for x in l_aligns]}")
    print(f"    ff {ff_change:.2e} loop {loop_change:.2e} (want 0)  sub {sub_change:.2e} cell {cell_change:.2e} (want >0)")
    b_ok = (finite and ff_change == 0.0 and loop_change == 0.0 and sub_change > 0.0 and cell_change > 0.0)
    print(f"    (b) pass={b_ok}")

    # hack: hand-set nonzero maps so the guards have something to bite on; the zero-init cell barely moves in 6 steps
    torch.nn.init.normal_(net.cell.f_map.weight, std=0.4)
    torch.nn.init.normal_(net.cell.beta_map.weight, std=0.4)

    # (c) detach attestation
    with active_render("oriented", elem_px):
        att = detach_attestation(net, last_input, last_target)
    c_ok = att["passes"]
    print(f"(c) detach pass={c_ok}")
    print(f"    s.grad is None: detached={att['sentinel_grad_is_none_detached']} (want True) "
          f"control={att['sentinel_grad_is_none_control']} (want False)")
    print(f"    apical connected: detached={att['apical_graph_connected_detached']} (want False) "
          f"control={att['apical_graph_connected_control']} (want True)")
    print(f"    |s.grad| detached={att['sentinel_grad_detached']:.3e} control={att['sentinel_grad_no_detach_control']:.3e}")
    print(f"    substrate_gets_grad={att['substrate_gets_grad']} cell_gets_grad={att['cell_gets_grad']} "
          f"loop_gets_grad={att['loop_gets_grad']}")

    # (d) shuffle guard, synthetic demo then the real net
    demo = _shuffle_guard_power_demo(device=dev)
    d_ok = demo["passes"]
    print(f"(d) shuffle demo: apical cell {demo['apical_cell_L_true']:.3e} -> {demo['apical_cell_L_shuffled']:.3e}, "
          f"identity {demo['identity_cell_L_true']:.3e} -> {demo['identity_cell_L_shuffled']:.3e}, pass={d_ok}")
    with active_render("oriented", elem_px):
        g = apical_shuffle_guard(net, batch_input, batch_target)  # B=4, a real cross-item shuffle
    print(f"    real net B={batch_input.shape[0]}: L_true={g['l_align_true']:.4e} "
          f"L_shuffled={g['l_align_shuffled']:.4e} ratio={g['degradation_ratio']:.3f}")

    overall = b_ok and c_ok and d_ok
    print(f"cell smoke pass={overall}")


def _smoke_p1() -> None:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, render_rgb, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    elem_px = 5
    warm = _repo("results/checkpoints/loop_relearnn.pt")
    print(f"P1 smoke, device={dev}")
    net = build_2b_net(stage1_path=(warm if Path(warm).exists() else None), gamma2=0.5, seed=0,
                       device=dev, freeze_loop=True, hidden=64, n_blocks=3)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BAlignTrainer(net, lr=1e-3)

    ff_w0 = net.ff.ff0.weight.detach().clone()
    loop_w0 = net.sidecar.hidden1.ff.weight.detach().clone()
    sub_w0 = net.substrate.blocks[0].conv2.weight.detach().clone()
    rng = make_rng(0)
    l_aligns, stds = [], []
    with active_render("oriented", elem_px):
        for k in range(6):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            oriented_input = rgb_to_input(render(s)).to(dev)
            target = _align_target(s, elem_px, dev)
            if k == 0:  # target shape + content
                assert tuple(target.shape) == (1, 3, grid * elem_px, grid * elem_px), f"bad target {tuple(target.shape)}"
                tgt36 = rgb_to_input(render_rgb(s))
                fig_green = float(tgt36[0, 1].max())  # figure cells green
                print(f"target shape={tuple(target.shape)} green(figure)max={fig_green:.2f} "
                      f"red(cue)max={float(tgt36[0,0].max()):.2f} blue(end)max={float(tgt36[0,2].max()):.2f}")
            out = trainer.step(oriented_input, target)
            l_aligns.append(out["l_align"]); stds.append(out["std_per_channel"])
    ff_change = float((net.ff.ff0.weight - ff_w0).abs().max().item())
    loop_change = float((net.sidecar.hidden1.ff.weight - loop_w0).abs().max().item())
    sub_change = float((net.substrate.blocks[0].conv2.weight - sub_w0).abs().max().item())
    finite = all(np.isfinite(l_aligns))
    abl = _noloop_ablation_acc(net, grid, 60, 7, dev, elem_px)  # just checks it runs
    print(f"l_align {[round(x,4) for x in l_aligns]}")
    print(f"std R,G,B {[[round(x,3) for x in s] for s in stds]}")
    print(f"ff {ff_change:.2e} loop {loop_change:.2e} (want 0)  sub {sub_change:.2e} (want >0)")
    print(f"noloop ablation acc {abl:.3f} (untrained)")
    ok = (finite and ff_change == 0.0 and loop_change == 0.0 and sub_change > 0.0)
    print(f"P1 smoke pass={ok}")


def _smoke_iter11() -> None:
    # iter-11 smoke
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render, active_elem_px, argmax_to_geometry
    from mvbasnn.rate_loop.curriculum import REWARD
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    elem_px = 5
    warm = _repo("results/checkpoints/loop_relearnn.pt")
    print(f"iter-11 smoke, device={dev}")
    print(f"margin={ANTICOLLAPSE_MARGIN} lambda_var={ANTICOLLAPSE_LAMBDA_VAR} "
          f"lambda_cov={ANTICOLLAPSE_LAMBDA_COV} eps={ANTICOLLAPSE_EPS}")
    net = build_2b_net(stage1_path=(warm if Path(warm).exists() else None), gamma2=0.5, seed=0,
                       device=dev, freeze_loop=True, hidden=64, n_blocks=3)
    net.sidecar.grid = grid * elem_px
    net.sidecar.t_max = DEFAULT.task.oriented_settle_tmax
    trainer = Stage2BAntiCollapseTrainer(net, lr=1e-3)

    ff_w0 = net.ff.ff0.weight.detach().clone()
    loop_w0 = net.sidecar.hidden1.ff.weight.detach().clone()
    sub_w0 = net.substrate.blocks[0].conv2.weight.detach().clone()
    rng = make_rng(0)
    losses, l_vars, l_covs, stds = [], [], [], []
    with active_render("oriented", elem_px):
        for k in range(4):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            stim = rgb_to_input(render(s)).to(dev)
            rfn = (lambda a, s=s: REWARD if argmax_to_geometry(a, net.sidecar.grid, active_elem_px()) == s.target_end else 0.0)
            if k == 0:  # captured tensor must be grad-attached
                trainer._captured.clear()
                q, _ = net(stim, record=False)
                feat = trainer._captured["rate"]
                assert feat.requires_grad, "captured rate not grad-attached"
                assert tuple(feat.shape) == (1, 3, grid * elem_px, grid * elem_px), f"bad feat shape {tuple(feat.shape)}"
                print(f"hook: rate shape={tuple(feat.shape)} requires_grad={feat.requires_grad}")
            out = trainer.step(stim, rfn)
            losses.append(out["loss"]); l_vars.append(out["l_var"]); l_covs.append(out["l_cov"]); stds.append(out["std_per_channel"])
    trainer.close()
    ff_change = float((net.ff.ff0.weight - ff_w0).abs().max().item())
    loop_change = float((net.sidecar.hidden1.ff.weight - loop_w0).abs().max().item())
    sub_change = float((net.substrate.blocks[0].conv2.weight - sub_w0).abs().max().item())
    finite = all(np.isfinite(losses)) and all(np.isfinite(l_vars)) and all(np.isfinite(l_covs))
    print(f"losses {[round(x,4) for x in losses]}")
    print(f"l_var {[round(x,4) for x in l_vars]}  l_cov {[round(x,4) for x in l_covs]}")
    print(f"std R,G,B per step {[[round(x,3) for x in s] for s in stds]}")
    print(f"ff {ff_change:.2e} loop {loop_change:.2e} (want 0)  sub {sub_change:.2e} (want >0)")
    ok = (finite and ff_change == 0.0 and loop_change == 0.0 and sub_change > 0.0)
    print(f"iter-11 smoke pass={ok}")


def _smoke() -> None:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render_rgb
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    trained = _repo("results/checkpoints/loop_relearnn.pt")
    warm = trained if Path(trained).exists() else None
    s2 = build_2b_net(stage1_path=warm, gamma2=0.1, seed=0, device=dev)
    trainer = Stage2BTrainer(s2, lr=1e-3)

    ff_w0 = s2.ff.ff0.weight.detach().clone()
    loop_w0 = s2.sidecar.hidden1.ff.weight.detach().clone()
    sub_w0 = s2.substrate.blocks[0].conv2.weight.detach().clone()
    print(f"2B smoke, device={dev} warm={'yes' if warm else 'no'}")
    print(f"n_trainable={trainer.n_trainable}")

    rng = make_rng(0)
    losses, sub_grads = [], []
    for k in range(6):
        stim_obj = make_curve_stimulus(rng, length=7)
        stim = rgb_to_input(render_rgb(stim_obj)).to(dev)
        tgt = _target_flat(stim_obj, grid)
        out = trainer.step(stim, lambda a: 1.2 if a == tgt else 0.0)
        losses.append(out["loss"]); sub_grads.append(out["substrate_grad_norm_total"])
        if k == 0:
            rm = out["rate_margin"] or {}
            print(f"step0: loss={out['loss']:.4f} q_a={out['q_a']:.4f} T_loop={out['t_loop_steps']} "
                  f"sub_grad={out['substrate_grad_norm_total']:.3e} rate={out['firing_rate']:.3f} "
                  f"frac_below_floor={rm.get('frac_below_floor')}")

    ff_change = float((s2.ff.ff0.weight - ff_w0).abs().max().item())
    loop_change = float((s2.sidecar.hidden1.ff.weight - loop_w0).abs().max().item())
    sub_change = float((s2.substrate.blocks[0].conv2.weight - sub_w0).abs().max().item())
    finite = all(np.isfinite(losses)) and all(np.isfinite(sub_grads))
    print(f"losses {[round(x,4) for x in losses]}")
    print(f"sub grad norm per step {[round(x,6) for x in sub_grads]}")
    print(f"ff change {ff_change:.2e} (want 0)")
    print(f"loop change {loop_change:.2e} (want >0)")
    print(f"sub conv2 change {sub_change:.2e} (want >0)")

    # gamma2=0 must still match 2A
    from mvbasnn.spiking_port.parity import stage1_parity_check
    p = stage1_parity_check()
    print(f"2A parity max|dQ|={p['max_abs_dQ']:.2e} pass={p['passes']}")

    ok = (finite and ff_change == 0.0 and sub_change > 0.0 and p["passes"])
    print(f"2B smoke pass={ok}")


if __name__ == "__main__":
    _smoke()
