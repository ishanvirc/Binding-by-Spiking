# substrate and rate loop trained together from random init, with an additive cue -> Y1 seed.
# per step: a target-agnostic figure-ground L_align step on the substrate, then a relearnn reward step on the loop

# outputs land under the repo by default; override with MVBA_ARTIFACTS_DIR
_REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = __import__("pathlib").Path(__import__("os").environ.get(
    "MVBA_ARTIFACTS_DIR", _REPO_ROOT / "results"))
import os, json, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import torch; torch.set_num_threads(6)
from mvbasnn.spiking_port.front_end_training import build_2b_net, Stage2BAlignTrainer, _align_target, rgb_to_input
from mvbasnn.spiking_port.local_relearnn_loop import Stage2BLoopRELEARNNTrainer, target_curve_reward, REPO_BETA, REWARD
from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render, argmax_to_geometry
from mvbasnn.common.seeding import make_rng
from mvbasnn.common.config import DEFAULT

FF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "checkpoints", "scale_selection_group.pt")
GRID = DEFAULT.task.grid  # 36
ELEM_PX = 5
T_USED = DEFAULT.task.oriented_settle_tmax  # 240
GAMMA2, HIDDEN, NBLOCKS, TSUB, ALIGN_HW = 0.5, 64, 3, 6, 4
SEED_MAG = 2.0                                          # ||Y1|| ~ 10, well under the transplant's 48
BEAT_MARGIN = 1.5
COV_FRAC = 0.01


def _seed_map(g, s, mag):
    seed = torch.zeros(1, 1, g, g)
    cr, cc = s.cue
    seed[:, :, cr * ELEM_PX:(cr + 1) * ELEM_PX, cc * ELEM_PX:(cc + 1) * ELEM_PX] = float(mag)
    return seed


EXCLUDE_K = 2  # cue + 1 neighbor, where the seed sits


def _traced_reward(s, a, cgs, elem_px, exclude_k=EXCLUDE_K):
    # only past the cue, a readout at the seed scores 0
    r, c = argmax_to_geometry(int(a), int(cgs), int(elem_px))
    body = set((int(p[0]), int(p[1])) for p in s.target_path[exclude_k:])
    return REWARD if (int(r), int(c)) in body else 0.0


def _curve_coverage(amax, g, path):
    eps = COV_FRAC * float(amax.max()) if float(amax.max()) > 0 else 1e9
    act = [float(amax[:, :, r * ELEM_PX:(r + 1) * ELEM_PX, c * ELEM_PX:(c + 1) * ELEM_PX].max()) > eps for (r, c) in path]
    return float(np.mean(act)) if act else 0.0


def _curve_mag(amax, path):
    # target >> distractor = rate enhancement
    vals = [float(amax[:, :, int(r) * ELEM_PX:(int(r) + 1) * ELEM_PX, int(c) * ELEM_PX:(int(c) + 1) * ELEM_PX].mean()) for (r, c) in path]
    return float(np.mean(vals)) if vals else 0.0


def _build_net(seed):
    net = build_2b_net(stage1_path=None, ff_path=FF_PATH, gamma2=GAMMA2, hidden=HIDDEN,
                       n_blocks=NBLOCKS, seed=seed, device="cpu", freeze_loop=False, t_sub=TSUB)
    net.sidecar.grid = GRID * ELEM_PX  # 180
    net.sidecar.t_max = T_USED
    return net


def _y1norm(net, s, mag):  # ||Y1|| after one forward with the seed
    g = net.sidecar.grid
    x = rgb_to_input(render(s)).to("cpu")
    with torch.no_grad():
        rr = net.substrate(x.clamp(0.0, 1.0))[0].detach()
        gates = net.ff(rr)
        _q, info = net.sidecar(gates, stimulus_drive=rr, y1_seed=_seed_map(g, s, mag), record=False)
    return float(info["Y"][1].norm())


def _hard_eval(net, relearnn, mag, n, length, seed):
    # held-out, hard_len only
    g = net.sidecar.grid; cgs = GRID * ELEM_PX
    rng = make_rng(seed)
    stims, acts, y1n, tcov, dcov, tmag, dmag = [], [], [], [], [], [], []
    with torch.no_grad(), active_render("oriented", ELEM_PX):
        for _ in range(n):
            s = make_curve_stimulus(rng, length, GRID)
            x = rgb_to_input(render(s)).to("cpu")
            rr = net.substrate(x.clamp(0.0, 1.0))[0].detach()
            _q, a = relearnn.run(rr, explore=False, cell=None, cell_locus="input_seam", y1_seed=_seed_map(g, s, mag))
            stims.append(s); acts.append(int(a))
            _q2, info = net.sidecar(net.ff(rr), stimulus_drive=rr, y1_seed=_seed_map(g, s, mag), record=False)
            amax = info["Y"][1].abs().amax(dim=1, keepdim=True)
            y1n.append(float(info["Y"][1].norm()))
            tcov.append(_curve_coverage(amax, g, s.target_path))
            dcov.append(_curve_coverage(amax, g, s.distractor_path))
            tmag.append(_curve_mag(amax, s.target_path)); dmag.append(_curve_mag(amax, s.distractor_path))
    true_hits = sum(1 for s, a in zip(stims, acts) if target_curve_reward(s, a, cgs, ELEM_PX) > 0)
    perm = make_rng(seed + 1).permutation(len(stims))
    shuf_hits = sum(1 for i, a in enumerate(acts) if target_curve_reward(stims[int(perm[i])], a, cgs, ELEM_PX) > 0)
    h_true = true_hits / float(n); h_shuf = shuf_hits / float(n)
    # crit-1 = the far target end. an action at the cue passes target_curve_reward but not this
    geos = [argmax_to_geometry(int(a), g, ELEM_PX) for a in acts]
    crit1 = float(np.mean([(int(go[0]), int(go[1])) == (int(s.target_end[0]), int(s.target_end[1])) for s, go in zip(stims, geos)]))
    at_cue = float(np.mean([(int(go[0]), int(go[1])) == (int(s.cue[0]), int(s.cue[1])) for s, go in zip(stims, geos)]))
    traced_rate = float(np.mean([_traced_reward(s, a, cgs, ELEM_PX) > 0 for s, a in zip(stims, acts)]))
    return {"hard_true": h_true, "hard_shuf": h_shuf, "beats_shuffle": bool(h_true > BEAT_MARGIN * max(h_shuf, 1e-6)),
            "binds_high": bool(crit1 > 0.5),  # hard_true can be gamed at the cue
            "crit1_target_end": crit1, "action_at_cue_frac": at_cue, "traced_reward_rate": traced_rate,
            "y1norm_mean": float(np.mean(y1n)), "live": bool(np.mean(y1n) > 1e-6),
            "target_coverage": float(np.mean(tcov)), "distractor_coverage": float(np.mean(dcov)),
            "target_mag": float(np.mean(tmag)), "distractor_mag": float(np.mean(dmag)),
            "mag_selectivity": float(np.mean(tmag) / max(np.mean(dmag), 1e-9))}


def _sample_len(k, budget, lengths, easy_frac, ramp_frac, rng):
    e = int(easy_frac * budget); r = int((easy_frac + ramp_frac) * budget)
    if k < e:
        return lengths[0]
    if k < r:
        cm = lengths[min(len(lengths) - 1, 1 + int((k - e) / max(1, r - e) * (len(lengths) - 1)))]
        return int(rng.integers(lengths[0], cm + 1))
    return int(rng.choice(np.array(lengths), p=np.array([1, 1, 1, 4, 5]) / 12.0))  # hard dwell 6-7


def cotrain(seed, budget, mag=SEED_MAG, lengths=(3, 4, 5, 6, 7), easy_frac=0.15, ramp_frac=0.15,
          eval_every=400, eval_n=120, hard_len=7, verbose=True, ckpt_path=None,
          floor_s=None, floor_lambda=1.0, floor_lr=1e-3):
    # floor_s: L_floor = floor_lambda * relu(floor_s - ||Y1||)^2, loop weights only, None = off
    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    net = _build_net(seed)
    g = net.sidecar.grid; cgs = GRID * ELEM_PX
    align = Stage2BAlignTrainer(net, lr=1e-3)  # substrate-only Adam
    loop = Stage2BLoopRELEARNNTrainer(net, beta=REPO_BETA)
    loop_params = [p for p in net.sidecar.parameters() if p.requires_grad]
    floor_steps, floor_active = 0, 0
    # seed-in-path probe: ||Y1|| with vs without the seed at init
    s0 = make_curve_stimulus(make_rng(seed + 5), hard_len, GRID)
    with active_render("oriented", ELEM_PX):
        y1_with = _y1norm(net, s0, mag)
        y1_without = _y1norm(net, s0, 0.0)
        # grad isolation: substrate grad nonzero from L_align, ~0 from the reward step
        sg = make_curve_stimulus(make_rng(seed + 7), hard_len, GRID)
        xg = rgb_to_input(render(sg)).to("cpu")
        tg = _align_target(sg, ELEM_PX, "cpu", gapped=True, align_hw=ALIGN_HW)
        align.step(xg, tg)
        grad_align = float(sum(float((p.grad.double() ** 2).sum()) for p in net.substrate.parameters() if p.grad is not None) ** 0.5)
        for p in net.substrate.parameters():
            if p.grad is not None:
                p.grad.zero_()
        rrg = net.substrate(xg.clamp(0.0, 1.0))[0].detach()
        _qg, ag = loop.relearnn.run(rrg, explore=True, cell=None, cell_locus="input_seam", y1_seed=_seed_map(g, sg, mag))
        loop.relearnn.learn(target_curve_reward(sg, ag, cgs, ELEM_PX))
        grad_reward = float(sum(float((p.grad.double() ** 2).sum()) for p in net.substrate.parameters() if p.grad is not None) ** 0.5)
    grad_iso = {"substrate_grad_from_L_align": grad_align, "substrate_grad_from_reward": grad_reward,
                "isolated": bool(grad_align > 0 and grad_reward < 1e-12)}
    binding, live_trace, evals = [], [], []
    start_k = 0
    resume_path = (ckpt_path + ".resume.pt") if ckpt_path else None
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)  # our own resume file
        net.load_state_dict(ck["net_state"]); start_k = int(ck["k"]) + 1
        binding = list(ck["binding"]); evals = list(ck["evals"]); live_trace = list(ck["live_trace"])
        grad_iso = ck.get("grad_iso", grad_iso); y1_with = ck.get("y1_with", y1_with); y1_without = ck.get("y1_without", y1_without)
        print(f"[coorg seed{seed} mag{mag}] resume from step {start_k}/{budget}", flush=True)
    with active_render("oriented", ELEM_PX):
        for k in range(start_k, budget):
            L = _sample_len(k, budget, lengths, easy_frac, ramp_frac, rng)
            s = make_curve_stimulus(rng, L, GRID)
            x = rgb_to_input(render(s)).to("cpu")
            target = _align_target(s, ELEM_PX, "cpu", gapped=True, align_hw=ALIGN_HW)  # target-agnostic figure-ground
            align.step(x, target)
            rr = net.substrate(x.clamp(0.0, 1.0))[0].detach()
            _q, a = loop.relearnn.run(rr, explore=True, cell=None, cell_locus="input_seam", y1_seed=_seed_map(g, s, mag))
            g_floor = None
            if floor_s is not None:
                y1m = loop.relearnn.P[1].norm()  # final-pass Y1 from run(), still differentiable
                floor_steps += 1
                if float(y1m) < floor_s:
                    L_floor = floor_lambda * (floor_s - y1m) ** 2
                    g_floor = torch.autograd.grad(L_floor, loop_params, retain_graph=True, allow_unused=True)  # before learn() updates in place
                    floor_active += 1
            r = _traced_reward(s, a, cgs, ELEM_PX)
            loop.relearnn.learn(r)
            if g_floor is not None:  # floor after learn, loop params only
                with torch.no_grad():
                    for p, gp in zip(loop_params, g_floor):
                        if gp is not None:
                            p -= floor_lr * gp
            binding.append(1.0 if r > 0 else 0.0)
            if (k + 1) % eval_every == 0:
                ev = _hard_eval(net, loop.relearnn, mag, eval_n, hard_len, seed + 999)
                ev["step"] = k + 1; ev["train_bind_recent"] = float(np.mean(binding[-eval_every:]))
                evals.append(ev); live_trace.append(ev["y1norm_mean"])
                if resume_path:
                    torch.save({"k": k, "net_state": net.state_dict(), "binding": binding, "evals": evals,
                                "live_trace": live_trace, "grad_iso": grad_iso, "y1_with": y1_with, "y1_without": y1_without}, resume_path)
                if verbose:
                    print(f"[coorg seed{seed}] step {k+1}/{budget}: hard{hard_len} crit1={ev['crit1_target_end']:.3f} "
                          f"mag_sel={ev['mag_selectivity']:.3f} (tgt {ev['target_mag']:.3g} / dist {ev['distractor_mag']:.3g}) "
                          f"at_cue={ev['action_at_cue_frac']:.3f} |Y1|={ev['y1norm_mean']:.3g} live={ev['live']} "
                          f"hard_true={ev['hard_true']:.3f} train_bind={ev['train_bind_recent']:.3f}", flush=True)
    final = _hard_eval(net, loop.relearnn, mag, max(eval_n, 150), hard_len, seed + 1234)
    liveness_min = float(min(live_trace)) if live_trace else float(final["y1norm_mean"])  # collapse detector
    # seed_in_path is False on a random substrate, with != without is the real test
    res = {"seed": seed, "budget": budget, "seed_mag": mag, "hard_len": hard_len,
           "live_trace": live_trace, "liveness_min": liveness_min,
           "seed_in_path_probe": {"y1norm_with_seed": y1_with, "y1norm_without_seed": y1_without,
                                  "seed_in_path": bool(y1_with > 1e-6 and y1_without < 1e-6)},
           "gradient_isolation": grad_iso,
           "stability_floor": {"floor_s": floor_s, "floor_lambda": floor_lambda, "floor_lr": floor_lr,
                               "floor_active_frac": (floor_active / max(floor_steps, 1)) if floor_s is not None else 0.0,
                               "floor_active_steps": floor_active, "floor_steps": floor_steps},
           "final": final, "evals": evals,
           "win_bar": {"live": final["live"],
                       "crit1_end_selection": final["crit1_target_end"], "crit1_lift_over_0.12": bool(final["crit1_target_end"] > 0.12),
                       "binds_high_crit1": final["binds_high"], "action_at_cue_frac": final["action_at_cue_frac"],
                       "traced_reward_rate": final["traced_reward_rate"], "hard_curvereward_ref_gameable": final["hard_true"],
                       "target_mag": final["target_mag"], "distractor_mag": final["distractor_mag"],
                       "mag_selectivity": final["mag_selectivity"], "grouping_mag_target_much_gt_distractor": bool(final["mag_selectivity"] > 1.2),
                       "grouping_cov_target_gt_distractor": bool(final["target_coverage"] > final["distractor_coverage"]),
                       "liveness_min": liveness_min, "live_through_alignment": bool(liveness_min > 1e-6),
                       "shortcut_suspected": bool(final["hard_true"] > 0.5 and final["crit1_target_end"] < 0.3 and final["action_at_cue_frac"] > 0.3)}}
    if ckpt_path:  # final net per seed/arm, for re-scoring
        torch.save({"net_state": net.state_dict(), "res": res, "seed": seed, "mag": mag}, ckpt_path + ".final.pt")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--out", default=str(ARTIFACTS_DIR / "coorg_verdict.json"))
    a = ap.parse_args()
    smoke = a.smoke
    budget = a.budget if a.budget is not None else (400 if smoke else 3000)
    seeds = a.seeds if (smoke or a.seeds != [0]) else [0, 1, 2]
    ev_every = 400 if smoke else 500
    print(f"coorg {'smoke' if smoke else 'full'} seeds={seeds} budget={budget} eval_every={ev_every}", flush=True)
    out = {"mode": "smoke" if smoke else "full", "budget": budget, "seeds": seeds, "seed_mag": SEED_MAG, "runs": []}
    arms = [(SEED_MAG, "with-seed"), (0.0, "no-seed")]
    os.makedirs(".scratch_tmp", exist_ok=True)  # untracked, resume ckpts
    for sd in seeds:
        for mag, tag in arms:
            ckpt = None if smoke else f".scratch_tmp/coorg_seed{sd}_{tag}"
            if ckpt and os.path.exists(ckpt + ".final.pt"):  # already done
                r = torch.load(ckpt + ".final.pt", map_location="cpu", weights_only=False)["res"]
                print(f"seed{sd} [{tag}] loaded {ckpt}.final.pt", flush=True)
            else:
                r = cotrain(sd, budget, mag=mag, eval_every=ev_every, ckpt_path=ckpt)
            r["arm"] = tag; out["runs"].append(r); fin = r["final"]
            print(f"seed{sd} [{tag}] final crit1={fin['crit1_target_end']:.3f} mag_sel={fin['mag_selectivity']:.3f} "
                  f"(tgt {fin['target_mag']:.3g} / dist {fin['distractor_mag']:.3g}) at_cue={fin['action_at_cue_frac']:.3f} "
                  f"live={fin['live']} (|Y1|={fin['y1norm_mean']:.3g}) liveness_min={r.get('liveness_min', float('nan')):.3g} "
                  f"isolated={r['gradient_isolation']['isolated']}", flush=True)
            print(f"  [{tag}] win_bar={r['win_bar']}", flush=True)
            with open(a.out, "w") as f:  # rewritten after every arm
                json.dump(out, f, indent=2)
    print("wrote", a.out, flush=True)
