# fingerprint of the masked dw*mask relearnn update: 40 seeded trainer steps, then a hash of every loop param, the
# connectivity masks and the delta/reward/action trajectory. --tag prefix before a change, postfix after (diffs the two)
import os, json, hashlib, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch; torch.set_num_threads(6)

from mvbasnn.spiking_port.co_training import _build_net
from mvbasnn.spiking_port.local_relearnn_loop import Stage2BLoopRELEARNNTrainer, REPO_BETA
from mvbasnn.tasks.curve_tracing import make_curve_stimulus, render, active_render
from mvbasnn.common.seeding import make_rng
from mvbasnn.common.config import DEFAULT
from mvbasnn.rate_loop.model import rgb_to_input

_HERE = os.path.dirname(os.path.abspath(__file__))
ELEM_PX = 5


def _fingerprint(net):
    fp = {}
    for name, p in net.named_parameters():
        a = p.detach().cpu().double().numpy()
        fp[name] = {"sum": repr(float(a.sum())), "absum": repr(float(np.abs(a).sum())), "n": int(a.size),
                    "sha": hashlib.sha256(p.detach().cpu().float().numpy().tobytes()).hexdigest()}
    # masks too
    for mod_name, mod in net.named_modules():
        for attr in ("feedback_mask", "inhibition_mask", "feedforward_mask", "horizontal_mask"):
            m = getattr(mod, attr, None)
            if isinstance(m, torch.Tensor):
                key = f"MASK::{mod_name}.{attr}"
                fp[key] = {"sum": repr(float(m.detach().cpu().double().sum())), "n": int(m.numel()),
                           "sha": hashlib.sha256(m.detach().cpu().float().numpy().tobytes()).hexdigest()}
    return fp


def run(seed=0, n_steps=40, elem_px=ELEM_PX):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = make_rng(seed)
    grid = DEFAULT.task.grid
    cgs = grid * elem_px
    net = _build_net(seed)
    trainer = Stage2BLoopRELEARNNTrainer(net, beta=REPO_BETA)
    deltas, rewards, actions = [], [], []
    with active_render("oriented", elem_px):
        for _k in range(n_steps):
            s = make_curve_stimulus(rng, int(rng.integers(3, 8)), grid)
            x = rgb_to_input(render(s))
            out = trainer.step(x, s, cgs, elem_px)
            deltas.append(repr(out["delta"])); rewards.append(repr(out["reward"])); actions.append(out["action"])
    return {"seed": seed, "n_steps": n_steps, "elem_px": elem_px,
            "fingerprint": _fingerprint(net), "deltas": deltas, "rewards": rewards, "actions": actions}


def _diff(a, b):
    diffs = []
    if a.get("deltas") != b.get("deltas"):
        diffs.append("deltas differ")
    if a.get("rewards") != b.get("rewards"):
        diffs.append("rewards differ")
    if a.get("actions") != b.get("actions"):
        diffs.append("actions differ")
    fa, fb = a["fingerprint"], b["fingerprint"]
    keys = set(fa) | set(fb)
    for k in sorted(keys):
        if k not in fa: diffs.append(f"{k}: only in postfix"); continue
        if k not in fb: diffs.append(f"{k}: only in prefix"); continue
        if fa[k].get("sha") != fb[k].get("sha"):
            diffs.append(f"{k}: sha {fa[k].get('sha','?')[:12]} != {fb[k].get('sha','?')[:12]}")
        elif fa[k].get("sum") != fb[k].get("sum"):
            diffs.append(f"{k}: sum {fa[k]['sum']} != {fb[k]['sum']}")
    return diffs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["prefix", "postfix"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=40)
    a = ap.parse_args()
    rec = run(seed=a.seed, n_steps=a.n_steps)
    outdir = os.path.join(_HERE, "..", "..", "..", "results")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"parity_{a.tag}.json")
    json.dump(rec, open(out, "w"), indent=2)
    nmask = sum(1 for k in rec["fingerprint"] if k.startswith("MASK::"))
    print(f"[{a.tag}] wrote {out}: {len(rec['fingerprint'])} params+masks ({nmask} masks), "
          f"rewards>0 {sum(1 for r in rec['rewards'] if float(r) > 0)}/{rec['n_steps']}", flush=True)
    if a.tag == "postfix":
        pre = os.path.join(outdir, "parity_prefix.json")
        if os.path.exists(pre):
            diffs = _diff(json.load(open(pre)), rec)
            if not diffs:
                print("parity ok: postfix == prefix", flush=True)
            else:
                print(f"parity FAIL, {len(diffs)} mismatches:", flush=True)
                for d in diffs[:20]:
                    print("  -", d, flush=True)
        else:
            print("no parity_prefix.json, run --tag prefix first", flush=True)
