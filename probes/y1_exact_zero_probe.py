"""tap hidden1 on the frozen ckpts: ff, vip_pre, vip, som, m, y on target / distractor / background px,
cued vs uncued, per seed. PC1-PC4 check the tap itself, a fail means the probe is wrong."""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
ELEM = 5
GAMMA2, HIDDEN, NBLOCKS = 0.5, 64, 3
NEAR_R, NEAR_Q = 3, 90

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--out", default=".scratch_tmp/y1_exact_zero_probe.json")
A = ap.parse_args()

from mvbasnn.spiking_port.front_end_training import build_2b_net
from mvbasnn.common.config import DEFAULT
from mvbasnn.rate_loop.model import rgb_to_input, phi, theta
from mvbasnn.rate_loop import model as M
from mvbasnn.tasks.curve_tracing import (render_oriented, active_render, make_accuracy_set,
                                         _CURVE, _RED)
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
GRID = DEFAULT.task.grid
TMAX = DEFAULT.task.oriented_settle_tmax
print("[cfg] device=%s grid=%d elem=%d compute=%d t_max=%d torch=%s"
      % (dev, GRID, ELEM, GRID*ELEM, TMAX, torch.__version__), flush=True)

# hack: monkeypatch HiddenLayer.forward, the net itself is untouched
CAP = []
_orig_fwd = M.HiddenLayer.forward
def _instr(self, current_y, lower_ymod, upper_y, horiz, cell=None, cell_apical=None,
           y_seed=None, competition=None):
    y, vip, som = _orig_fwd(self, current_y, lower_ymod, upper_y, horiz, cell, cell_apical,
                            y_seed, competition)
    if getattr(self, "_probe_tap", False):
        assert cell is None and competition is None and y_seed is None, "probe assumes default path"
        ff_input = self.ff(lower_ymod)
        m = phi(current_y)
        h_lat = self._orient_h(horiz, m) if self.orient_gate else self.h(horiz)
        vip_pre = (self.fb(upper_y) + h_lat) if (self.has_feedback and upper_y is not None) else h_lat
        pre = (ff_input - som) * m
        b = self.ff.bias.detach().view(1, -1, 1, 1)
        CAP.append(dict(ff=ff_input.detach(), vip_pre=vip_pre.detach(), vip=vip.detach(),
                        som=som.detach(), m=m.detach(), pre=pre.detach(), y=y.detach(),
                        drive=(ff_input - b).detach(), y0=lower_ymod.detach().abs().amax(1, keepdim=True),
                        ffminussom=(ff_input - som).detach(),
                        pc4=bool(torch.equal(F.relu(pre), y))))
    return y, vip, som
M.HiddenLayer.forward = _instr

def build(seed):
    net = build_2b_net(str(_HERE.parent/"results"/"checkpoints/loop_relearnn.pt"),
                       ff_path=str(_HERE.parent/"results"/"checkpoints"/"scale_selection_group.pt"),
                       gamma2=GAMMA2, freeze_loop=True, hidden=HIDDEN, n_blocks=NBLOCKS)
    net.sidecar.grid = GRID*ELEM; net.sidecar.t_max = TMAX
    net.load_state_dict(torch.load(_HERE.parent/"results"/f"checkpoints/front_end_seed{seed}.pt",
                                   map_location="cpu", weights_only=True))
    net = net.to(dev).eval()
    net.sidecar.hidden1._probe_tap = True
    return net

def uncue(img, stim):
    # cue cell's lit px red -> green, same geometry and lit count
    out = img.copy()
    r, c = stim.cue
    blk = out[r*ELEM:(r+1)*ELEM, c*ELEM:(c+1)*ELEM]
    lit = blk.sum(axis=2) > 0
    blk[lit] = _CURVE
    return out

@torch.no_grad()
def run(net, img):
    CAP.clear()
    x = rgb_to_input(img).to(dev)
    q, info = net(x, record=True)
    return q, info, list(CAP)

def stats(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0: return None
    return dict(n=int(a.size), min=float(a.min()), median=float(np.median(a)),
                max=float(a.max()), frac_exact_zero=float((a == 0.0).mean()))

def blockmask(cells, g, elem):
    mk = np.zeros((g*elem, g*elem), dtype=bool)
    for (r, c) in cells: mk[r*elem:(r+1)*elem, c*elem:(c+1)*elem] = True
    return mk

def reach_field(y1):  # same reach as the long-range probe
    s = np.abs(y1).max(axis=0)
    return s.reshape(GRID, ELEM, GRID, ELEM).max(axis=(1, 3))

RES = {"config": {"device": dev, "grid": GRID, "elem": ELEM, "t_max": TMAX,
                  "torch": torch.__version__, "n_stims": A.n, "seeds": A.seeds},
       "per_seed": {}, "pc": {"pc1_y_bitwise": [], "pc2_vip_bitwise": [], "pc3_Emed_target": [], "pc4_relu_pre_eq_y": []}}

for sd in [int(s) for s in A.seeds.split(",")]:
    net = build(sd)
    stims, _ = make_accuracy_set(n=A.n, two_tier_solvable=True, seed=9000+sd)
    KQ = ("ff", "vip_pre", "vip", "som", "m", "y", "drive", "y0", "ffminussom")
    acc = {k: {p: [] for p in ("target", "distractor", "bg_lit", "bg_empty")} for k in KQ}
    acc_un = {k: {p: [] for p in ("target", "distractor", "bg_lit", "bg_empty")} for k in KQ}
    ffdelta_first, ffdelta_last, ndiff_first, ndiff_last = [], [], [], []
    Emed_t, Emed_d, Emed_b, steps_l, conv_l = [], [], [], [], []
    with active_render("oriented", ELEM):
        for st in stims:
            img = render_oriented(st, ELEM)
            lit = img.sum(axis=2) > 0
            mt = blockmask(st.target_path, GRID, ELEM) & lit
            md = blockmask(st.distractor_path, GRID, ELEM) & lit
            body = blockmask(list(st.target_path)+list(st.distractor_path), GRID, ELEM)
            mb_lit, mb_empty = (~body) & lit, ~lit
            for cond, im, store in (("cued", img, acc), ("uncued", uncue(img, st), acc_un)):
                q, info, cap = run(net, im)
                last = cap[-1]
                if cond == "cued":
                    RES["pc"]["pc1_y_bitwise"].append(
                        bool(torch.equal(last["y"], info["Y"][1])))
                    RES["pc"]["pc2_vip_bitwise"].append(
                        bool(torch.equal(theta(last["vip_pre"]), last["vip"])))
                    RES["pc"]["pc4_relu_pre_eq_y"].append(last["pc4"])
                    steps_l.append(int(info["steps"])); conv_l.append(bool(info["converged"]))
                    f = reach_field(info["Y"][1][0].float().cpu().numpy())
                    Emed_t.append(float(np.median([f[r, c] for r, c in st.target_path])))
                    Emed_d.append(float(np.median([f[r, c] for r, c in st.distractor_path])))
                    Emed_b.append(float(np.median(f)))
                for k in KQ:
                    v = last[k][0, 0].float().cpu().numpy()
                    store[k]["target"].append(v[mt]); store[k]["distractor"].append(v[md])
                    store[k]["bg_lit"].append(v[mb_lit]); store[k]["bg_empty"].append(v[mb_empty])
                if cond == "cued":
                    ff_c_first, ff_c_last = cap[0]["ff"], last["ff"]
                else:
                    d0 = (ff_c_first - cap[0]["ff"]).abs(); dl = (ff_c_last - last["ff"]).abs()
                    ffdelta_first.append(float(d0.max())); ndiff_first.append(int((d0 > 0).sum()))
                    ffdelta_last.append(float(dl.max()));  ndiff_last.append(int((dl > 0).sum()))
    def pack(store):
        return {k: {p: stats(np.concatenate(store[k][p])) for p in store[k]} for k in store}
    RES["pc"]["pc3_Emed_target"].append(round(float(np.median(Emed_t)), 5))
    RES["per_seed"][str(sd)] = {
        "cued": pack(acc), "uncued": pack(acc_un),
        "reach_recipe": {"E_median_target": round(float(np.median(Emed_t)), 5),
                         "E_median_distractor": round(float(np.median(Emed_d)), 5),
                         "E_median_background": round(float(np.median(Emed_b)), 5)},
        "cue_dependence_ff": {"max_abs_delta_first_step": max(ffdelta_first),
                              "n_differing_first_step": max(ndiff_first),
                              "max_abs_delta_last_step": max(ffdelta_last),
                              "n_differing_last_step": max(ndiff_last),
                              "per_stim_max_delta_last": [round(x, 6) for x in ffdelta_last]},
        "loop": {"steps_median": float(np.median(steps_l)), "converged_frac": float(np.mean(conv_l))}}
    r = RES["per_seed"][str(sd)]
    print("[seed%d] PC1=%s PC2=%s | Emed t/d/bg = %s/%s/%s | ff cue-delta first=%.6g last=%.6g"
          % (sd, all(RES["pc"]["pc1_y_bitwise"]), all(RES["pc"]["pc2_vip_bitwise"]),
             r["reach_recipe"]["E_median_target"], r["reach_recipe"]["E_median_distractor"],
             r["reach_recipe"]["E_median_background"],
             r["cue_dependence_ff"]["max_abs_delta_first_step"],
             r["cue_dependence_ff"]["max_abs_delta_last_step"]), flush=True)
    for p in ("target", "distractor", "bg_lit", "bg_empty"):
        s_ = r["cued"]
        print("    %-10s y[min/med/max/%%0]=%.5g/%.5g/%.5g/%.3f  ff=%.5g/%.5g/%.5g  som=%.5g/%.5g/%.5g  m=%.5g/%.5g/%.5g  vip_pre=%.5g/%.5g/%.5g"
              % (p, s_["y"][p]["min"], s_["y"][p]["median"], s_["y"][p]["max"], s_["y"][p]["frac_exact_zero"],
                 s_["ff"][p]["min"], s_["ff"][p]["median"], s_["ff"][p]["max"],
                 s_["som"][p]["min"], s_["som"][p]["median"], s_["som"][p]["max"],
                 s_["m"][p]["min"], s_["m"][p]["median"], s_["m"][p]["max"],
                 s_["vip_pre"][p]["min"], s_["vip_pre"][p]["median"], s_["vip_pre"][p]["max"]), flush=True)

json.dump(RES, open(A.out, "w"), indent=1)
print("\nPC1 all-true:", all(RES["pc"]["pc1_y_bitwise"]),
      "| PC2 all-true:", all(RES["pc"]["pc2_vip_bitwise"]),
      "| PC4 all-true:", all(RES["pc"]["pc4_relu_pre_eq_y"]),
      "| PC3 E_median_target per seed:", RES["pc"]["pc3_Emed_target"], "(expect 2.03615)")
print("wrote", A.out)
