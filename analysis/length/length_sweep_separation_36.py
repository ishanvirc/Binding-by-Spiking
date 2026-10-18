# path accuracy of rate and A3 on the 36 grid, lengths 30 to 150, split by curve separation
# pair_valid true: curves more than 2 cells apart (Chebyshev, nearest cells); false: exactly 2 apart, "crowded"
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rp(p):
    # repo-relative defaults work from any cwd; the recorded strings stay relative
    return p if os.path.isabs(p) else os.path.join(REPO, p)

ARMS = (("rate", "rate"), ("A3", "spiking_all_loci_A3"))
LENGTHS = (30, 60, 90, 120, 150)
NETWORKS = (0, 1, 2, 3, 4)
STRATA = (("separated", True, "valid_pair"), ("crowded", False, "invalid_pair"))


def exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="analysis/length/matched_length_summary.json")
    a = ap.parse_args()
    ref = json.load(open(rp(a.reference))) if os.path.exists(rp(a.reference)) else None
    out = dict(
        produced_by="analysis/length/length_sweep_separation_36.py",
        inputs=sorted(f for f in os.listdir(a.dir) if f.startswith("p2_")),
        lengths=list(LENGTHS), networks=list(NETWORKS), by_length={}, status="PASS",
    )
    checks = []
    for L in LENGTHS:
        files = ["p2_L030_cap2400.json"] if L == 30 else ["p2_L%03d_s%d_cap2400.json" % (L, n) for n in NETWORKS]
        acc = {s[0]: {"n": {}, "rate": {}, "A3": {}, "rate_only": {}, "A3_only": {}} for s in STRATA}
        for f in files:
            doc = json.load(open(os.path.join(a.dir, f)))
            for n_str, rec in doc["per_seed"].items():
                cell = rec["length_sweep"]["L%d" % L]
                R = cell["rate"]["per_scene"]
                S = cell["spiking_all_loci_A3"]["per_scene"]
                if len(R) != len(S):
                    sys.exit("arms differ in scene count in %s" % f)
                for name, flag, _ in STRATA:
                    for key in ("n", "rate", "A3", "rate_only", "A3_only"):
                        acc[name][key][n_str] = 0
                for r, s in zip(R, S):
                    if r["index"] != s["index"] or r["pair_valid"] != s["pair_valid"]:
                        sys.exit("arms scored different scenes in %s" % f)
                    name = "separated" if r["pair_valid"] else "crowded"
                    b = acc[name]
                    b["n"][n_str] += 1
                    b["rate"][n_str] += int(r["correct"])
                    b["A3"][n_str] += int(s["correct"])
                    b["rate_only"][n_str] += int(r["correct"] and not s["correct"])
                    b["A3_only"][n_str] += int(s["correct"] and not r["correct"])
        row = {}
        for name, flag, ref_key in STRATA:
            b = acc[name]
            nets = [str(n) for n in NETWORKS]
            n_total = sum(b["n"][n] for n in nets)
            block = dict(n_per_network=[b["n"][n] for n in nets], n=n_total, arms={})
            for arm, _ in ARMS:
                fr = [b[arm][n] / b["n"][n] for n in nets if b["n"][n] > 0]
                block["arms"][arm] = dict(correct_per_network=[b[arm][n] for n in nets], accuracy_mean=sum(fr) / len(fr),
                                          accuracy_pooled=sum(b[arm][n] for n in nets) / n_total)
            ro = sum(b["rate_only"][n] for n in nets)
            so = sum(b["A3_only"][n] for n in nets)
            block["discordant"] = dict(rate_only_correct=ro, A3_only_correct=so, p_two_sided_exact=exact_two_sided(ro, so),
                                       rate_only_per_network=[b["rate_only"][n] for n in nets],
                                       A3_only_per_network=[b["A3_only"][n] for n in nets])
            block["networks_in_which_the_carriers_differ"] = [int(n) for n in nets if b["rate_only"][n] or b["A3_only"][n]]
            row[name] = block
            if ref is not None:
                for arm, _ in ARMS:
                    rb = ref["grid36"]["by_length"]["L%d" % L]["arms"][arm][ref_key]
                    ok = (rb["n_per_seed"] == block["n_per_network"] and rb["correct_per_seed"] == block["arms"][arm]["correct_per_network"]
                          and abs(rb["accuracy_mean"] - block["arms"][arm]["accuracy_mean"]) < 1e-12)
                    checks.append(dict(check="ref %s" % ref_key,
                                              length=L, stratum=name, arm=arm, result="PASS" if ok else "FAIL"))
                    if not ok:
                        out["status"] = "FAIL"
        total = row["separated"]["n"] + row["crowded"]["n"]
        row["n_scenes"] = total
        out["by_length"]["L%d" % L] = row
    out["n_checks"] = len(checks)
    out["n_failed"] = sum(1 for c in checks if c["result"] == "FAIL")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for L in LENGTHS:
        r = out["by_length"]["L%d" % L]
        print("L%-3d separated n %4d rate %.3f A3 %.3f (rate only %d, A3 only %d, p %.3g) | crowded n %4d rate %.3f A3 %.3f (rate only %d, A3 only %d, p %.3g)"
              % (L, r["separated"]["n"], r["separated"]["arms"]["rate"]["accuracy_mean"], r["separated"]["arms"]["A3"]["accuracy_mean"],
                 r["separated"]["discordant"]["rate_only_correct"], r["separated"]["discordant"]["A3_only_correct"], r["separated"]["discordant"]["p_two_sided_exact"],
                 r["crowded"]["n"], r["crowded"]["arms"]["rate"]["accuracy_mean"], r["crowded"]["arms"]["A3"]["accuracy_mean"],
                 r["crowded"]["discordant"]["rate_only_correct"], r["crowded"]["discordant"]["A3_only_correct"], r["crowded"]["discordant"]["p_two_sided_exact"]))
    print("checks %d, failed %d, status %s -> %s" % (out["n_checks"], out["n_failed"], out["status"], a.out))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
