# example scene: first draw that passes all the filters below
# --write saves it, otherwise diffs against the saved json (exit 2 missing, 3 differs)
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mvbasnn.tasks.curve_tracing import (make_curve_stimulus, min_curve_separation,  # noqa: E402
                                         is_two_tier_solvable)
from mvbasnn.common.seeding import make_rng  # noqa: E402

OUT = "analysis/task/example_scene_selection.json"
LENGTH = 7
GRID = 36
WIN = 10
MIN_SEPARATION = 3
MIN_RATIO = 1.4
TRIES = 4000
SEEDS = (0, 1)


def proximity(s):
    # euclidean, in cells: cue to distractor end, cue to target end
    cue = np.asarray(s.cue, float)
    d_d = float(np.linalg.norm(np.asarray(s.distractor_end, float) - cue))
    d_t = float(np.linalg.norm(np.asarray(s.target_end, float) - cue))
    return d_d, d_t


def window(s):
    # anchor of the WIN x WIN window holding both curves entire, or None
    body = list(s.target_path) + list(s.distractor_path)
    rmin = min(p[0] for p in body); rmax = max(p[0] for p in body)
    cmin = min(p[1] for p in body); cmax = max(p[1] for p in body)
    r0 = max(0, min(rmin - 1, GRID - WIN)); c0 = max(0, min(cmin - 1, GRID - WIN))
    return (r0, c0) if (rmax < r0 + WIN and cmax < c0 + WIN) else None


def search(seed):
    rng = make_rng(seed)
    n = {"draws": 0, "solvable": 0, "and_separated": 0, "and_misleading_by_the_factor": 0, "and_in_one_window": 0}
    for i in range(TRIES):
        s = make_curve_stimulus(rng, LENGTH, GRID)
        n["draws"] += 1
        if not is_two_tier_solvable(s, 2):
            continue
        n["solvable"] += 1
        if min_curve_separation(s) < MIN_SEPARATION:
            continue
        n["and_separated"] += 1
        d_d, d_t = proximity(s)
        if d_d <= 0 or d_t / d_d < MIN_RATIO:
            continue
        n["and_misleading_by_the_factor"] += 1
        w = window(s)
        if w is None:
            continue
        n["and_in_one_window"] += 1
        return {"seed": seed, "found": True, "draw_index": i, "counts_up_to_selection": n,
                "cue": [int(v) for v in s.cue],
                "target_endpoint": [int(v) for v in s.target_end],
                "distractor_endpoint": [int(v) for v in s.distractor_end],
                "target_path": [[int(v) for v in p] for p in s.target_path],
                "distractor_path": [[int(v) for v in p] for p in s.distractor_path],
                "cue_to_distractor_endpoint": d_d, "cue_to_target_endpoint": d_t, "ratio": d_t / d_d,
                "min_curve_separation": int(min_curve_separation(s)),
                "window_rows": [int(w[0]), int(w[0]) + WIN - 1],
                "window_columns": [int(w[1]), int(w[1]) + WIN - 1]}
    return {"seed": seed, "found": False, "counts_over_all_draws": n}


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + "/" + str(i))
    else:
        yield p, x


def same(a, b, rel=1e-12):
    # floats within rel: the last digit of a sum varies by python version
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= rel * max(1.0, abs(a), abs(b))
    return a == b


def main():
    os.chdir(ROOT)
    per_seed = []
    for seed in SEEDS:
        r = search(seed)
        per_seed.append(r)
        if r["found"]:
            print("seed %d draw %d: cue %s target %s distractor %s, d %.4f / %.4f ratio %.4f, sep %d, rows %s cols %s"
                  % (seed, r["draw_index"], r["cue"], r["target_endpoint"], r["distractor_endpoint"],
                     r["cue_to_distractor_endpoint"], r["cue_to_target_endpoint"], r["ratio"],
                     r["min_curve_separation"], r["window_rows"], r["window_columns"]))
            break
        print("seed %d: no scene in %d draws; %s" % (seed, TRIES, r["counts_over_all_draws"]))
    doc = {"rule": {"length": LENGTH, "grid": GRID, "solvable_at_pixels": 2, "min_curve_separation": MIN_SEPARATION,
                    "min_ratio_target_over_distractor": MIN_RATIO, "window": WIN, "draws_per_seed": TRIES},
           "per_seed": per_seed}

    if "--write" in sys.argv:
        with open(OUT, "w", newline="\n") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print("written: %s" % OUT)
        return 0
    if not os.path.exists(OUT):
        print("missing reference: %s (run with --write)" % OUT)
        return 2
    ref = dict(leaves(json.load(open(OUT))))
    mine = dict(leaves(doc))
    diff = [k for k in sorted(set(ref) | set(mine)) if not same(ref.get(k), mine.get(k))]
    close = [k for k in mine if k in ref and k not in diff and ref[k] != mine[k]]
    print("%d leaves vs %s: %d differ (%d equal within 1e-12 rel)"
          % (len(mine), OUT, len(diff), len(close)))
    for k in diff[:10]:
        print("   %s: %r against %r" % (k, mine.get(k), ref.get(k)))
    return 3 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
