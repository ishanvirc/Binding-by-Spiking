# iterations vs curve length, 36 grid, lengths 30 to 150, rate and A3, from the per-scene records
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rp(p):
    # repo-relative defaults work from any cwd; the recorded strings stay relative
    return p if os.path.isabs(p) else os.path.join(REPO, p)

ARMS = ("rate", "spiking_all_loci_A3")
LENGTHS = (30, 60, 90, 120, 150)
NETWORKS = (0, 1, 2, 3, 4)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def least_squares(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sxy / sxx
    return slope, my - slope * mx


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def load_scenes(d):
    # {arm: {(length, network): per_scene}}, plus the recorded n_scored
    out = {a: {} for a in ARMS}
    n_scored = {}
    for L in LENGTHS:
        files = [os.path.join(d, "p2_L030_cap2400.json")] if L == 30 else [os.path.join(d, "p2_L%03d_s%d_cap2400.json" % (L, n)) for n in NETWORKS]
        for f in files:
            doc = json.load(open(f))
            for n_str, rec in doc["per_seed"].items():
                cell = rec["length_sweep"]["L%d" % L]
                for a in ARMS:
                    out[a][(L, int(n_str))] = cell[a]["per_scene"]
                    n_scored[(a, L, int(n_str))] = cell[a]["n_scored"]
    return out, n_scored


def stats(pairs):
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    rho = pearson(ranks(x), ranks(y))
    slope, intercept = least_squares(x, y)
    return dict(n_scenes=len(pairs), spearman_rho=rho, slope_iterations_per_cell=slope, intercept=intercept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="analysis/length/length_sweep_L030_L150_A3.json")
    a = ap.parse_args()
    scenes, n_scored = load_scenes(a.dir)
    ref = json.load(open(rp(a.reference))) if os.path.exists(rp(a.reference)) else None
    result = dict(
        produced_by="analysis/length/length_sweep_iterations_36.py",
        inputs=sorted(os.listdir(a.dir)),
        lengths=list(LENGTHS), networks=list(NETWORKS), arms={}, status="PASS",
    )
    checks = []
    for arm in ARMS:
        allp, okp, by_len = [], [], {}
        per_network_mean = {}
        for (L, n), recs in scenes[arm].items():
            its = [r["iterations"] for r in recs]
            allp += [(L, it) for it in its]
            okp += [(L, r["iterations"]) for r in recs if r["correct"]]
            by_len.setdefault(L, []).extend(its)
            per_network_mean.setdefault("L%d" % L, {})[str(n)] = sum(its) / len(its)
            if len(recs) != n_scored[(arm, L, n)]:
                checks.append(dict(check="per_scene count == n_scored", arm=arm, length=L, network=n, result="FAIL"))
                result["status"] = "FAIL"
        block = dict(all_scenes=stats(allp), correct_scenes=stats(okp), by_length={})
        for L in LENGTHS:
            v = by_len[L]
            block["by_length"]["L%d" % L] = dict(n=len(v), median=median(v), mean=sum(v) / len(v), min=min(v), max=max(v),
                                                  per_network_mean=per_network_mean["L%d" % L])
        block["mean_rose_at_every_step"] = all(block["by_length"]["L%d" % LENGTHS[i + 1]]["mean"] > block["by_length"]["L%d" % LENGTHS[i]]["mean"] for i in range(len(LENGTHS) - 1))
        block["median_rose_at_every_step"] = all(block["by_length"]["L%d" % LENGTHS[i + 1]]["median"] > block["by_length"]["L%d" % LENGTHS[i]]["median"] for i in range(len(LENGTHS) - 1))
        result["arms"][arm] = block
        if ref is not None:
            for row in ref["rows"]:
                L = row["length"]
                for n, v in enumerate(row[arm]["iters_per_seed"]):
                    mine = per_network_mean["L%d" % L][str(n)]
                    ok = abs(mine - v) < 1e-6
                    checks.append(dict(check="per-network mean == reference iters_per_seed", arm=arm, length=L, network=n,
                                                 value=mine, reference=v, result="PASS" if ok else "FAIL"))
                    if not ok:
                        result["status"] = "FAIL"
    result["n_checks"] = len(checks)
    result["n_failed"] = sum(1 for c in checks if c["result"] == "FAIL")
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=False)
    for arm in ARMS:
        b = result["arms"][arm]
        print("%-22s all n %d rho %.4f slope %.3f | correct n %d rho %.4f slope %.3f | med %s | mean up %s"
              % (arm, b["all_scenes"]["n_scenes"], b["all_scenes"]["spearman_rho"], b["all_scenes"]["slope_iterations_per_cell"],
                 b["correct_scenes"]["n_scenes"], b["correct_scenes"]["spearman_rho"], b["correct_scenes"]["slope_iterations_per_cell"],
                 [b["by_length"]["L%d" % L]["median"] for L in LENGTHS], b["mean_rose_at_every_step"]))
    print("checks %d, failed %d, status %s -> %s" % (result["n_checks"], result["n_failed"], result["status"], a.out))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
