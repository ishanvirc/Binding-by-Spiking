"""front end x5 seeds, scale group + loop frozen.
ckpts land in .scratch_tmp/front_end_seed{seed}.pt
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from mvbasnn.spiking_port.front_end_training import run_p1_sweep, _still_climbing  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run record json")
    ap.add_argument("--stage1", default=os.path.join(HERE, "..", "..", "..", "results", "checkpoints/loop_relearnn.pt"))
    a = ap.parse_args()
    t0 = time.time()
    res = run_p1_sweep(stage1_path=a.stage1, seeds=(0, 1, 2, 3, 4),
                       gamma2=0.5, hidden=64, n_blocks=3, elem_px=5, budget=20000,
                       test_every=500, test_n=500, lr=1e-3,
                       out_json=a.out, verbose=True,
                       gapped=True, align_hw=4)
    dt = time.time() - t0
    cls = res["classification"]
    print("wall-clock: %.1f min" % (dt / 60))
    print("final acc per seed: %s" % [round(s["final_acc"], 3) for s in res["per_seed"]])
    print("loop-off acc per seed: %s" % [round(x, 3) for x in cls["ablation_acc_by_seed"]])
    for s in res["per_seed"]:
        print("  seed%d: final=%.3f still_climbing=%s trials_to_converge=%s net=%s"
              % (s["seed"], s["final_acc"], _still_climbing(s["block_accs"]), s["trials_to_converge"],
                 s["net_path"]))


if __name__ == "__main__":
    main()
