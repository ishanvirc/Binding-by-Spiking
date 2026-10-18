# -*- coding: utf-8 -*-
# one-step-local RELEARNN on the rate loop over a frozen, detached substrate (rule from samimol/multiscale_tracing).
# the update is in place, no optimizer, so nothing rescales a near-zero credit. optional two-compartment cell at ff2_drive.
from __future__ import annotations
# inputs resolve repo-relative; override the root with MVBA_REPO_ROOT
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

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mvbasnn.rate_loop.model import rgb_to_input
from mvbasnn.rate_loop.train_relearnn import RELEARNNTrainer, REPO_BETA, REPO_EXPLOIT_PROB
from mvbasnn.rate_loop.curriculum import REWARD
from mvbasnn.spiking_port.front_end_training import build_2b_cell_net, _LoopView

# aligned substrate config (gamma2-lifted MS-ResNet)
P1_GAMMA2 = 0.5
P1_HIDDEN = 64
P1_NBLOCKS = 3
P1_ELEM_PX = 5
P1_TMAX = 240
P1_STAGE1 = _repo("results/checkpoints/loop_relearnn.pt")


def build_b_loop_net(p1_path: Optional[str] = None, seed: int = 0,
                     device: str = "cpu", c_nr: float = 2.0, mode: str = "asymmetric",
                     identity: bool = False, cell_locus: str = "ff2_drive", with_cell: bool = True,
                     fresh_loop: bool = False, fresh_seed: int = 0,
                     gamma2: float = P1_GAMMA2, hidden: int = P1_HIDDEN, n_blocks: int = P1_NBLOCKS,
                     elem_px: int = P1_ELEM_PX, t_max: int = P1_TMAX,
                     stage1_path: str = P1_STAGE1, t_sub: int = 6) -> "object":
    # saved aligned net, substrate frozen, loop unfrozen. with_cell=False drops the cell,
    # fresh_loop=True re-inits the loop (train from scratch)
    if p1_path is None:
        raise ValueError("p1_path required")
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    net = build_2b_cell_net(stage1_path=stage1_path, gamma2=gamma2, hidden=hidden, n_blocks=n_blocks,
                            seed=seed, device=device, c_nr=c_nr, identity=identity, mode=mode,
                            freeze_substrate=True, cell_locus=cell_locus, t_sub=t_sub)
    net.sidecar.grid = grid * elem_px  # oriented compute grid
    net.sidecar.t_max = t_max
    # ckpt has substrate + loop weights, no cell params
    state = torch.load(p1_path, map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(state, strict=False)
    cell_only_missing = all(k.startswith("cell.") for k in missing)
    assert cell_only_missing, f"unexpected missing keys (not cell.*): {[k for k in missing if not k.startswith('cell.')]}"
    assert not unexpected, f"unexpected keys in checkpoint: {unexpected}"
    net.to(device)
    for p in net.substrate.parameters():
        p.requires_grad_(False)
    net.substrate.eval()
    for p in net.sidecar.parameters():
        p.requires_grad_(True)
    if fresh_loop:
        torch.manual_seed(fresh_seed)
        for m in net.sidecar.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    if not with_cell:
        net.cell = None
    return net


def _loop_weight_vec(net) -> torch.Tensor:
    sc = net.sidecar
    ps = (list(sc.input_layer.parameters()) + list(sc.hidden1.parameters())
          + list(sc.hidden2.parameters()))
    return torch.cat([p.detach().reshape(-1).double().cpu() for p in ps])


def target_curve_reward(stim, action_flat: int, compute_grid_size: int, elem_px: int) -> float:
    from mvbasnn.tasks.curve_tracing import argmax_to_geometry
    rc = argmax_to_geometry(int(action_flat), int(compute_grid_size), int(elem_px))
    return REWARD if (int(rc[0]), int(rc[1])) in set(stim.target_path) else 0.0


def target_curve_reward_shaped(stim, action_flat: int, compute_grid_size: int, elem_px: int,
                               scale: float = 2.0) -> float:
    # train-only graded reward: REWARD on the target, 0 on the distractor, REWARD*exp(-d/scale) elsewhere
    # (d = L1 cell distance to the nearest target cell). eval stays binary
    from mvbasnn.tasks.curve_tracing import argmax_to_geometry
    r, c = argmax_to_geometry(int(action_flat), int(compute_grid_size), int(elem_px))
    rc = (int(r), int(c))
    if rc in set(stim.target_path):
        return REWARD
    if rc in set(stim.distractor_path):
        return 0.0  # foil, no proximity credit
    d = min(abs(int(r) - int(tr)) + abs(int(c) - int(tc)) for (tr, tc) in stim.target_path)
    return float(REWARD * np.exp(-float(d) / float(scale)))


class Stage2BLoopRELEARNNTrainer:

    def __init__(self, net, beta: float = REPO_BETA, exploit_prob: float = REPO_EXPLOIT_PROB):
        self.net = net
        self.relearnn = RELEARNNTrainer(_LoopView(net), beta=beta, exploit_prob=exploit_prob)
        self.cell = getattr(net, "cell", None)
        self.cell_locus = getattr(net, "cell_locus", "input_seam")

    def step(self, oriented_input: torch.Tensor, stim, compute_grid_size: int, elem_px: int,
             reward_stim=None, explore: bool = True) -> Dict:
        rgb_rate, _info = self.net.substrate(oriented_input.clamp(0.0, 1.0))
        rgb_rate = rgb_rate.detach()
        q, action = self.relearnn.run(rgb_rate, explore=explore, cell=self.cell, cell_locus=self.cell_locus)
        rs = reward_stim if reward_stim is not None else stim
        reward = target_curve_reward(rs, action, compute_grid_size, elem_px)
        delta = self.relearnn.learn(reward)
        return {"delta": float(delta), "reward": float(reward), "action": int(action),
                "q_a": float(q.reshape(-1)[action].detach().item()),
                "rgb_rate_requires_grad": bool(rgb_rate.requires_grad)}


# G1: do the loop weights move. ctrl scores reward on an unrelated stimulus
def g1_loop_moved_check(p1_path: Optional[str] = None, seed: int = 0,
                        device: Optional[str] = None, n_steps: int = 400, beta: float = REPO_BETA,
                        elem_px: int = P1_ELEM_PX, shuffle_margin: float = 1.5,
                        verbose: bool = True) -> Dict:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    cgs = grid * elem_px

    def _run(shuffled: bool) -> Dict:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = make_rng(seed)
        net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False)
        trainer = Stage2BLoopRELEARNNTrainer(net, beta=beta)
        w0 = _loop_weight_vec(net)
        traces, deltas, rewards = [], [], []
        with active_render("oriented", elem_px):
            for _k in range(n_steps):
                s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
                x = rgb_to_input(render(s)).to(device)
                rs = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid) if shuffled else None
                wb = _loop_weight_vec(net)
                out = trainer.step(x, s, cgs, elem_px, reward_stim=rs)
                wa = _loop_weight_vec(net)
                traces.append(float((wa - wb).norm().item()))
                deltas.append(out["delta"]); rewards.append(out["reward"])
        n_half = max(1, n_steps // 2)
        rr = [1.0 if r > 0 else 0.0 for r in rewards]
        return {"drift": float((_loop_weight_vec(net) - w0).norm().item()),
                "trace_median": float(np.median(traces)), "trace_max": float(max(traces)),
                "reward_rate": float(np.mean(rr)),
                "reward_rate_first": float(np.mean(rr[:n_half])), "reward_rate_last": float(np.mean(rr[-n_half:])),
                "delta_abs_median": float(np.median([abs(d) for d in deltas]))}

    true = _run(shuffled=False)
    ctrl = _run(shuffled=True)
    moved = bool(true["trace_median"] > 1e-6 and true["drift"] > 1e-3
                 and true["drift"] > shuffle_margin * ctrl["drift"])
    res = {"moved": moved, "true": true, "control": ctrl, "shuffle_margin": shuffle_margin,
           "drift_ratio_true_over_ctrl": float(true["drift"] / ctrl["drift"]) if ctrl["drift"] > 0 else float("inf"),
           "n_steps": n_steps, "beta": beta, "p1_path": p1_path, "seed": seed, "device": device}
    if verbose:
        print(f"[g1 moved seed{seed}] moved={moved} drift {true['drift']:.3e} (ctrl {ctrl['drift']:.3e}, "
              f"ratio {res['drift_ratio_true_over_ctrl']:.2f}, margin {shuffle_margin}) "
              f"trace_med {true['trace_median']:.3e} rwd {true['reward_rate']:.3f} "
              f"({true['reward_rate_first']:.3f}->{true['reward_rate_last']:.3f}) ctrl rwd {ctrl['reward_rate']:.3f}")
    return res


def g1_fresh_loop_trains(p1_path: Optional[str] = None, seed: int = 0,
                         device: Optional[str] = None, n_steps: int = 400, length: int = 3,
                         beta: float = REPO_BETA, elem_px: int = P1_ELEM_PX, fresh_seed: int = 0,
                         climb_k: float = 3.0, climb_margin: float = 1.5,
                         t_sub: int = 6, out_json: Optional[str] = None, verbose: bool = True) -> Dict:
    # fresh loop: true reward vs permuted rewards, same init + stimuli
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    cgs = grid * elem_px
    chance = float(length) / float(grid * grid)  # uniform action -> target-cell fraction

    def _run(perm_rewards: Optional[List[float]]) -> Dict:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = make_rng(seed)
        net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False,
                               fresh_loop=True, fresh_seed=fresh_seed, t_sub=t_sub)
        trainer = Stage2BLoopRELEARNNTrainer(net, beta=beta)
        w0 = _loop_weight_vec(net)
        binding, true_stream = [], []
        with active_render("oriented", elem_px):
            for k in range(n_steps):
                s = make_curve_stimulus(rng, length, grid)
                x = rgb_to_input(render(s)).to(device)
                rgb_rate, _ = net.substrate(x.clamp(0.0, 1.0)); rgb_rate = rgb_rate.detach()
                _q, action = trainer.relearnn.run(rgb_rate, explore=True, cell=None, cell_locus="input_seam")
                r_true = target_curve_reward(s, action, cgs, elem_px)
                binding.append(1.0 if r_true > 0 else 0.0); true_stream.append(float(r_true))
                r_update = perm_rewards[k] if perm_rewards is not None else r_true  # shuffled arm: same rewards, permuted
                trainer.relearnn.learn(r_update)
        nq = max(1, n_steps // 4)
        return {"binding": binding, "true_stream": true_stream,
                "drift": float((_loop_weight_vec(net) - w0).norm().item()),
                "rate_overall": float(np.mean(binding)),
                "rate_start": float(np.mean(binding[:nq])), "rate_end": float(np.mean(binding[-nq:]))}

    true = _run(None)
    rngp = make_rng(seed + 777)
    perm = [true["true_stream"][i] for i in rngp.permutation(len(true["true_stream"]))]
    ctrl = _run(perm)
    climb = bool(true["rate_end"] > climb_k * chance
                 and true["rate_end"] > climb_margin * max(ctrl["rate_end"], chance)
                 and true["rate_end"] > true["rate_start"])
    res = {"climb": climb, "chance": chance, "length": length, "n_steps": n_steps,
           "true": {k: true[k] for k in ("drift", "rate_overall", "rate_start", "rate_end")},
           "control_shuffled": {k: ctrl[k] for k in ("drift", "rate_overall", "rate_start", "rate_end")},
           "climb_k": climb_k, "climb_margin": climb_margin, "p1_path": p1_path, "seed": seed,
           "fresh_seed": fresh_seed, "beta": beta, "device": device}
    if verbose:
        print(f"[g1a fresh seed{seed}] climb={climb} chance={chance:.4f} "
              f"true {true['rate_start']:.4f}->{true['rate_end']:.4f} (drift {true['drift']:.3e}) "
              f"shuf {ctrl['rate_start']:.4f}->{ctrl['rate_end']:.4f} (drift {ctrl['drift']:.3e})")
    if out_json:
        import json
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        if verbose:
            print("wrote", out_json)
    return res


def g1_fresh_loop_curriculum_trend(p1_path: Optional[str] = None, seed: int = 0,
                                   device: Optional[str] = None, budget: int = 4000,
                                   lengths=(3, 4, 5, 6, 7), beta: float = REPO_BETA,
                                   elem_px: int = P1_ELEM_PX, fresh_seed: int = 0,
                                   climb_floor: float = 0.15, climb_margin: float = 1.5,
                                   t_sub: int = 6, out_json: Optional[str] = None, verbose: bool = True) -> Dict:
    # fresh loop, bigger budget, curriculum (first half at lengths[0], then ramp). same permuted-reward control.
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    cgs = grid * elem_px
    chance0 = float(lengths[0]) / float(grid * grid)

    def _cur_max(step: int) -> int:
        half = budget // 2
        if step < half:
            return lengths[0]
        frac = (step - half) / max(1, budget - half)
        return lengths[min(len(lengths) - 1, 1 + int(frac * (len(lengths) - 1)))]

    def _run(perm_rewards: Optional[List[float]]) -> Dict:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = make_rng(seed)
        net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False,
                               fresh_loop=True, fresh_seed=fresh_seed, t_sub=t_sub)
        trainer = Stage2BLoopRELEARNNTrainer(net, beta=beta)
        w0 = _loop_weight_vec(net)
        binding, true_stream = [], []
        with active_render("oriented", elem_px):
            for k in range(budget):
                length = int(rng.integers(lengths[0], _cur_max(k) + 1))  # uniform over lengths[0]..cur_max
                s = make_curve_stimulus(rng, length, grid)
                x = rgb_to_input(render(s)).to(device)
                rgb_rate, _ = net.substrate(x.clamp(0.0, 1.0)); rgb_rate = rgb_rate.detach()
                _q, action = trainer.relearnn.run(rgb_rate, explore=True, cell=None, cell_locus="input_seam")
                r_true = target_curve_reward(s, action, cgs, elem_px)
                binding.append(1.0 if r_true > 0 else 0.0); true_stream.append(float(r_true))
                trainer.relearnn.learn(perm_rewards[k] if perm_rewards is not None else r_true)
        nq = max(1, budget // 4); nb = 10; wsz = max(1, budget // nb)
        traj = [float(np.mean(binding[i * wsz:(i + 1) * wsz])) for i in range(nb)]
        return {"true_stream": true_stream, "drift": float((_loop_weight_vec(net) - w0).norm().item()),
                "rate_overall": float(np.mean(binding)), "rate_start": float(np.mean(binding[:nq])),
                "rate_end": float(np.mean(binding[-nq:])), "decile_traj": traj}

    true = _run(None)
    rngp = make_rng(seed + 777)
    perm = [true["true_stream"][i] for i in rngp.permutation(len(true["true_stream"]))]
    ctrl = _run(perm)
    trend_positive = bool(true["rate_end"] > climb_floor
                          and true["rate_end"] > climb_margin * max(ctrl["rate_end"], chance0)
                          and true["rate_end"] > true["rate_start"])
    res = {"trend_positive": trend_positive, "chance0": chance0, "budget": budget, "lengths": list(lengths),
           "climb_floor": climb_floor, "climb_margin": climb_margin,
           "true": {k: true[k] for k in ("drift", "rate_overall", "rate_start", "rate_end", "decile_traj")},
           "control_shuffled": {k: ctrl[k] for k in ("drift", "rate_overall", "rate_start", "rate_end", "decile_traj")},
           "p1_path": p1_path, "seed": seed, "fresh_seed": fresh_seed, "beta": beta, "device": device}
    if verbose:
        print(f"[g1 trend seed{seed}] trend_positive={trend_positive} chance0={chance0:.4f} "
              f"floor={climb_floor} true {true['rate_start']:.3f}->{true['rate_end']:.3f} "
              f"traj={[round(t, 3) for t in true['decile_traj']]} shuf {ctrl['rate_start']:.3f}->{ctrl['rate_end']:.3f}")
    if out_json:
        import json
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        if verbose:
            print("wrote", out_json)
    return res


def g1_fresh_loop_hard_dwell_trend(p1_path: Optional[str] = None, seed: int = 0,
                                   device: Optional[str] = None, budget: int = 12000,
                                   lengths=(3, 4, 5, 6, 7), hard_lengths=(6, 7), easy_frac: float = 0.15,
                                   ramp_frac: float = 0.15, hard_weights=(1, 1, 1, 4, 5), eval_n: int = 150,
                                   beta: float = REPO_BETA, elem_px: int = P1_ELEM_PX, fresh_seed: int = 0,
                                   floor: float = 0.15, plateau_ref: float = 0.12, beat_margin: float = 1.5,
                                   train_reward: str = "binary", shape_scale: float = 2.0,
                                   t_sub: int = 6, checkpoint_path: Optional[str] = None,
                                   checkpoint_every: int = 500, out_json: Optional[str] = None,
                                   verbose: bool = True) -> Dict:
    # easy -> ramp -> dwell on long curves; greedy eval at hard_lengths
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    cgs = grid * elem_px
    e_end = int(easy_frac * budget); r_end = int((easy_frac + ramp_frac) * budget)
    hw = np.array(hard_weights, dtype=float); hw = hw / hw.sum()

    def _sample_length(step: int, rng) -> int:
        if step < e_end:
            return lengths[0]
        if step < r_end:  # ramp lengths[0]->lengths[-1]
            frac = (step - e_end) / max(1, r_end - e_end)
            cm = lengths[min(len(lengths) - 1, 1 + int(frac * (len(lengths) - 1)))]
            return int(rng.integers(lengths[0], cm + 1))
        return int(rng.choice(np.array(lengths), p=hw))  # hard dwell

    def _hard_eval(trainer, rng) -> Dict:
        out = {}
        with active_render("oriented", elem_px):
            for L in hard_lengths:
                hits = 0
                for _ in range(eval_n):
                    s = make_curve_stimulus(rng, int(L), grid)
                    x = rgb_to_input(render(s)).to(device)
                    rr, _ = trainer.net.substrate(x.clamp(0.0, 1.0)); rr = rr.detach()
                    _q, a = trainer.relearnn.run(rr, explore=False, cell=None, cell_locus="input_seam")
                    if target_curve_reward(s, a, cgs, elem_px) > 0:
                        hits += 1
                out[int(L)] = hits / float(eval_n)
        return out

    def _run(perm_rewards: Optional[List[float]], arm_tag: str = "true") -> Dict:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = make_rng(seed)
        net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False,
                               fresh_loop=True, fresh_seed=fresh_seed, t_sub=t_sub)
        trainer = Stage2BLoopRELEARNNTrainer(net, beta=beta)
        w0 = _loop_weight_vec(net); binding, true_stream = [], []
        start_k = 0
        ckpt_file = (checkpoint_path + "." + arm_tag + ".pt") if checkpoint_path else None
        if ckpt_file and os.path.exists(ckpt_file):  # resume: loop, step, streams, all rng state
            ck = torch.load(ckpt_file, map_location=device, weights_only=False)  # our own file; rng tuples need full unpickle
            net.sidecar.load_state_dict(ck["sidecar_state"]); w0 = ck["w0"]
            binding = list(ck["binding"]); true_stream = list(ck["true_stream"])
            rng.bit_generator.state = ck["np_gen_state"]; np.random.set_state(ck["np_global_state"])
            torch.set_rng_state(ck["torch_rng_state"]); start_k = int(ck["k"]) + 1
            if verbose:
                print(f"[g1 hard-dwell {arm_tag}] resume from step {start_k}/{budget}")
        with active_render("oriented", elem_px):
            for k in range(start_k, budget):
                L = _sample_length(k, rng)
                s = make_curve_stimulus(rng, L, grid)
                x = rgb_to_input(render(s)).to(device)
                rr, _ = net.substrate(x.clamp(0.0, 1.0)); rr = rr.detach()
                _q, a = trainer.relearnn.run(rr, explore=True, cell=None, cell_locus="input_seam")
                r_bin = target_curve_reward(s, a, cgs, elem_px)  # binary hit = the binding metric
                r_train = (target_curve_reward_shaped(s, a, cgs, elem_px, shape_scale)
                           if train_reward == "shaped" else r_bin)
                binding.append(1.0 if r_bin > 0 else 0.0); true_stream.append(float(r_train))
                trainer.relearnn.learn(perm_rewards[k] if perm_rewards is not None else r_train)
                if ckpt_file and (k + 1) % checkpoint_every == 0:
                    torch.save({"k": k, "sidecar_state": net.sidecar.state_dict(), "w0": w0,
                                "binding": binding, "true_stream": true_stream,
                                "np_gen_state": rng.bit_generator.state, "np_global_state": np.random.get_state(),
                                "torch_rng_state": torch.get_rng_state()}, ckpt_file)
        hard = _hard_eval(trainer, make_rng(seed + 999))  # same eval stimuli for both arms
        nb = 10; wsz = max(1, budget // nb)
        traj = [float(np.mean(binding[i * wsz:(i + 1) * wsz])) for i in range(nb)]
        return {"true_stream": true_stream, "drift": float((_loop_weight_vec(net) - w0).norm().item()),
                "rate_overall": float(np.mean(binding)), "decile_traj": traj, "hard_eval": hard}

    true = _run(None, "true")
    rngp = make_rng(seed + 777)
    perm = [true["true_stream"][i] for i in rngp.permutation(len(true["true_stream"]))]
    ctrl = _run(perm, "shuffle")
    hardest = int(hard_lengths[-1])
    h_true = true["hard_eval"][hardest]; h_shuf = ctrl["hard_eval"][hardest]
    beats_shuffle = bool(h_true > beat_margin * max(h_shuf, 1e-6))
    coverage_resolved = bool(h_true >= floor and beats_shuffle)
    improving = bool((not coverage_resolved) and h_true > plateau_ref + 0.02 and beats_shuffle)  # band (0.14, 0.15)
    capacity_limit = bool(h_true <= plateau_ref + 0.02)  # ~plateau
    verdict = ("coverage-resolved" if coverage_resolved else
               "improving" if improving else
               "capacity-limit" if capacity_limit else "ambiguous")
    res = {"verdict": verdict, "floor": floor, "plateau_ref": plateau_ref, "budget": budget,
           "schedule": {"easy_frac": easy_frac, "ramp_frac": ramp_frac, "hard_weights": list(hard_weights),
                        "hard_lengths": list(hard_lengths)},
           "hard_eval_true": true["hard_eval"], "hard_eval_shuffled": ctrl["hard_eval"],
           "hardest_length": hardest, "hardest_binding_true": h_true, "hardest_binding_shuffled": h_shuf,
           "beats_shuffle": beats_shuffle,
           "true": {k: true[k] for k in ("drift", "rate_overall", "decile_traj")},
           "control_shuffled": {k: ctrl[k] for k in ("drift", "rate_overall", "decile_traj")},
           "p1_path": p1_path, "seed": seed, "fresh_seed": fresh_seed, "beta": beta, "device": device,
           "train_reward": train_reward, "shape_scale": shape_scale}
    if verbose:
        print(f"[g1 hard-dwell seed{seed}] {verdict} hardest=len{hardest} "
              f"binding true {h_true:.3f} shuf {h_shuf:.3f} (floor {floor}, plateau_ref {plateau_ref}) "
              f"hard_eval_true={true['hard_eval']} decile={[round(t,3) for t in true['decile_traj']]}")
    if out_json:
        import json
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        if verbose:
            print("wrote", out_json)
    return res


# substrate output density, and the validity check for a denser (wider align_hw) re-aligned substrate
def substrate_frac_nonzero(net, n: int = 12, lengths=(3, 7), elem_px: int = P1_ELEM_PX,
                           device: str = "cpu") -> Dict:
    # at ~1-3% active the from-scratch loop has little to bootstrap from
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    out = {}
    net.substrate.eval()
    with active_render("oriented", elem_px):
        for L in lengths:
            rng = make_rng(7000 + int(L)); fr = []
            for _ in range(n):
                s = make_curve_stimulus(rng, int(L), grid)
                x = rgb_to_input(render(s)).clamp(0.0, 1.0).to(device)
                with torch.no_grad():
                    r, _ = net.substrate(x)
                fr.append(float((r > 0).float().mean().item()))
            out[int(L)] = float(np.mean(fr))
    out["mean"] = float(np.mean(list(out.values())))
    return out


def density_validity(net, baseline_frac_mean: float, n_eval: int = 300, length: int = 7,
                     elem_px: int = P1_ELEM_PX, device: str = "cpu", crit1_bar: float = 0.85,
                     ablation_chance_bar: float = 0.65) -> Dict:
    # loop-off acc must stay low, the substrate alone must not bind
    from mvbasnn.spiking_port.front_end_training import _evaluate_2b, _noloop_ablation_acc
    from mvbasnn.tasks.curve_tracing import active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    frac = substrate_frac_nonzero(net, elem_px=elem_px, device=device)
    frac_up = bool(frac["mean"] > baseline_frac_mean)
    with active_render("oriented", elem_px):
        crit1 = float(_evaluate_2b(net, make_rng(99_111), n_eval, length, grid, device))
    abl = float(_noloop_ablation_acc(net, grid, n_eval, length, device, elem_px))  # loop off
    crit1_ok = bool(crit1 >= crit1_bar)
    anti_shortcut_ok = bool(abl < ablation_chance_bar)
    valid = bool(frac_up and crit1_ok and anti_shortcut_ok)
    return {"valid": valid, "frac_nonzero": frac, "baseline_frac_mean": baseline_frac_mean,
            "frac_up": frac_up, "crit1": crit1, "crit1_ok": crit1_ok,
            "anti_shortcut_loopoff_acc": abl, "anti_shortcut_ok": anti_shortcut_ok,
            "crit1_bar": crit1_bar, "ablation_chance_bar": ablation_chance_bar}


# G2: substrate is not trained through the loop
def g2_detach_attest(p1_path: Optional[str] = None, seed: int = 0,
                     device: Optional[str] = None, elem_px: int = P1_ELEM_PX, verbose: bool = True) -> Dict:
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = DEFAULT.task.grid
    cgs = grid * elem_px
    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False)
    trainer = Stage2BLoopRELEARNNTrainer(net, beta=REPO_BETA)

    def _sub_vec():
        return torch.cat([p.detach().reshape(-1).double().cpu() for p in net.substrate.parameters()])
    sub0 = _sub_vec(); loop0 = _loop_weight_vec(net)
    substrate_frozen = all(not p.requires_grad for p in net.substrate.parameters())
    loop_trainable = all(p.requires_grad for p in net.sidecar.parameters())
    with active_render("oriented", elem_px):
        s = make_curve_stimulus(rng, 6, grid)
        x = rgb_to_input(render(s)).to(device)
        out = trainer.step(x, s, cgs, elem_px)
    sub_drift = float((_sub_vec() - sub0).norm().item())
    loop_drift = float((_loop_weight_vec(net) - loop0).norm().item())
    passes = bool(substrate_frozen and loop_trainable and (not out["rgb_rate_requires_grad"])
                  and sub_drift < 1e-9 and loop_drift > 0.0)
    res = {"passes": passes, "substrate_frozen": substrate_frozen, "loop_trainable": loop_trainable,
           "rgb_rate_detached": (not out["rgb_rate_requires_grad"]), "substrate_drift": sub_drift,
           "loop_drift_one_step": loop_drift}
    if verbose:
        print(f"[g2 detach seed{seed}] passes={passes} sub_frozen={substrate_frozen} "
              f"loop_trainable={loop_trainable} rgb_detached={res['rgb_rate_detached']} "
              f"sub_drift={sub_drift:.2e} loop_drift={loop_drift:.3e}")
    return res


def parity_check(seed: int = 0, device: str = "cpu", elem_px: int = P1_ELEM_PX,
                 p1_path: Optional[str] = None) -> Dict:
    # with cell=None, run() gives the same Q whether the cell kwargs are passed or omitted
    from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
    from mvbasnn.common.seeding import make_rng
    from mvbasnn.common.config import DEFAULT
    grid = DEFAULT.task.grid
    net = build_b_loop_net(p1_path=p1_path, seed=seed, device=device, with_cell=False)
    rng = make_rng(seed)
    with active_render("oriented", elem_px):
        s = make_curve_stimulus(rng, 6, grid)
        x = rgb_to_input(render(s)).to(device)
        rgb_rate, _ = net.substrate(x.clamp(0.0, 1.0)); rgb_rate = rgb_rate.detach()
        lv = _LoopView(net)
        r1 = RELEARNNTrainer(lv); torch.manual_seed(123); np.random.seed(123)
        q_omit, a_omit = r1.run(rgb_rate, explore=False)
        r2 = RELEARNNTrainer(lv); torch.manual_seed(123); np.random.seed(123)
        q_new, a_new = r2.run(rgb_rate, explore=False, cell=None, cell_locus="input_seam")
    maxabs = float((q_omit - q_new).abs().max().item())
    ok = bool(maxabs == 0.0 and a_omit == a_new)
    print(f"[parity cell=None] identical={ok} max|dQ|={maxabs:.2e} action {a_omit}=={a_new}")
    return {"byte_identical": ok, "max_abs_dq": maxabs, "action_match": bool(a_omit == a_new)}


def smoke(p1_path: Optional[str] = None, device: str = "cpu") -> Dict:
    print("loop relearnn smoke", flush=True)
    par = parity_check(device=device, p1_path=p1_path)
    g1 = g1_loop_moved_check(p1_path=p1_path, device=device, n_steps=20, verbose=True)
    g2 = g2_detach_attest(p1_path=p1_path, device=device)
    return {"parity": par, "g1_tiny": g1, "g2": g2}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke", choices=["smoke", "g1", "g1a", "g1trend", "g1hard", "g2", "parity"])
    ap.add_argument("--p1", required=True,
                    help="saved aligned net state_dict (keys match build_2b_cell_net apart from cell.*)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_steps", type=int, default=400)
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--length", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--train_reward", default="binary", choices=["binary", "shaped"])
    a = ap.parse_args()
    if a.mode == "smoke":
        smoke(p1_path=a.p1, device=a.device)
    elif a.mode == "g1":
        g1_loop_moved_check(p1_path=a.p1, device=a.device, n_steps=a.n_steps, seed=a.seed)
    elif a.mode == "g1a":
        g1_fresh_loop_trains(p1_path=a.p1, device=a.device, n_steps=a.n_steps, length=a.length,
                             seed=a.seed, out_json=a.out_json)
    elif a.mode == "g1trend":
        g1_fresh_loop_curriculum_trend(p1_path=a.p1, device=a.device, budget=a.budget, seed=a.seed,
                                       out_json=a.out_json)
    elif a.mode == "g1hard":
        g1_fresh_loop_hard_dwell_trend(p1_path=a.p1, device=a.device, budget=a.budget, seed=a.seed,
                                       train_reward=a.train_reward, out_json=a.out_json)
    elif a.mode == "g2":
        g2_detach_attest(p1_path=a.p1, device=a.device, seed=a.seed)
    elif a.mode == "parity":
        parity_check(device=a.device, p1_path=a.p1)
