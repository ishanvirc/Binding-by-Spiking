# one-step config (T1) vs the rate carrier scene by scene, 36 grid, lengths 30 to 150
import argparse
import hashlib
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rp(p):
    # repo-relative defaults work from any cwd; the recorded strings stay relative
    return p if os.path.isabs(p) else os.path.join(REPO, p)

ARMS = (("rate", "rate"), ("T1", "spiking_all_loci_T1"))
LENGTHS = (30, 60, 90, 120, 150)
NETWORKS = (0, 1, 2, 3, 4)
STRATA = (("separated", True), ("crowded", False))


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


def mean(v):
    return math.fsum(v) / len(v)


def exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(pairs):
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    rho = pearson(ranks(x), ranks(y))
    slope, intercept = least_squares(x, y)
    return dict(n_scenes=len(pairs), spearman_rho=rho, slope_iterations_per_cell=slope, intercept=intercept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="per-scene one-step records len_L<L>_T1_scenes_cap2400.json")
    ap.add_argument("--matched-dir", required=True, help="six-step records p2_*.json, the rate arm's reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t1-reference", default="analysis/length/length_sweep_L030_L150_T1.json")
    ap.add_argument("--iterations-reference", default="analysis/length/length_sweep_iterations_36.json")
    ap.add_argument("--separation-reference", default="analysis/length/length_sweep_separation_36.json")
    a = ap.parse_args()
    out = dict(
        produced_by="analysis/length/length_sweep_T1_scenes_36.py",
        inputs=[], lengths=list(LENGTHS), networks=list(NETWORKS), cap=None,
        arms={}, by_length={}, status="PASS",
    )
    checks = []

    def check(name, ok, **kw):
        checks.append(dict(check=name, result="PASS" if ok else "FAIL", **kw))
        if not ok:
            out["status"] = "FAIL"

    refs = {}
    for key, path in (("t1", a.t1_reference), ("iterations", a.iterations_reference), ("separation", a.separation_reference)):
        refs[key] = json.load(open(rp(path))) if os.path.exists(rp(path)) else None
        out["inputs"].append(dict(role="reference %s" % key, path=path, present=refs[key] is not None,
                                  sha256=sha256(rp(path)) if refs[key] is not None else None))
    t1_rows = {r["length"]: r for r in refs["t1"]["rows"]} if refs["t1"] else {}

    pooled = {arm: dict(allp=[], okp=[]) for arm, _ in ARMS}
    for L in LENGTHS:
        path = os.path.join(a.dir, "len_L%03d_T1_scenes_cap2400.json" % L)
        doc = json.load(open(path))
        cfg = doc["config"]
        cap = cfg["settle_tmax_override"]
        out["cap"] = cap if out["cap"] is None else out["cap"]
        check("same cap in every record", out["cap"] == cap, length=L, value=cap)
        check("T1 length sweep, five nets", cfg.get("length_repair") == "T1" and cfg.get("length_sweep") is True
              and [int(s) for s in cfg["seeds"]] == list(NETWORKS), length=L)
        out["inputs"].append(dict(role="one-step per-scene record", path=path, sha256=sha256(path), mode=doc.get("mode"),
                                  measured_at_head=doc.get("measured_at_head"), torch_version=doc.get("torch_version"),
                                  device=doc.get("device"), cap=cap, length_repair=cfg.get("length_repair"), lengths=[L],
                                  networks=[int(s) for s in cfg["seeds"]], scenes_per_network=cfg.get("heldout_n")))
        # six-step records, same scenes under the rate carrier
        if L == 30:
            matched_files = {n: os.path.join(a.matched_dir, "p2_L030_cap2400.json") for n in NETWORKS}
        else:
            matched_files = {n: os.path.join(a.matched_dir, "p2_L%03d_s%d_cap2400.json" % (L, n)) for n in NETWORKS}
        matched = {}
        for n, mf in matched_files.items():
            if mf not in matched:
                matched[mf] = json.load(open(mf)) if os.path.exists(mf) else None
                out["inputs"].append(dict(role="six-step record, rate arm reference", path=mf, present=matched[mf] is not None,
                                          sha256=sha256(mf) if matched[mf] is not None else None))

        row = dict(n_scenes=0, arms={}, paired={}, separation={})
        scenes = {arm: {} for arm, _ in ARMS}
        for n in NETWORKS:
            cell = doc["per_seed"][str(n)]["length_sweep"]["L%d" % L]
            for arm, key in ARMS:
                ps = cell[key]["per_scene"]
                scenes[arm][n] = ps
                check("per_scene count == n_scored", len(ps) == cell[key]["n_scored"], length=L, network=n, arm=arm,
                      value=len(ps), reference=cell[key]["n_scored"])
                check("per_scene count == 200", len(ps) == 200, length=L, network=n, arm=arm, value=len(ps))
                its = [s["iterations"] for s in ps]
                rec_med = cell[key]["per_scene_summary"]["iterations_median"]
                check("runner median == recomputed", abs(median(its) - rec_med) < 1e-9, length=L,
                      network=n, arm=arm, value=median(its), reference=rec_med)
                check("mean iters == outer_loop_steps_per_inference",
                      abs(mean(its) - cell[key]["outer_loop_steps_per_inference"]) < 1e-6, length=L, network=n, arm=arm,
                      value=mean(its), reference=cell[key]["outer_loop_steps_per_inference"])
                acc = sum(int(s["correct"]) for s in ps) / len(ps)
                check("path_accuracy == fraction correct", abs(acc - cell[key]["path_accuracy"]) < 1e-9,
                      length=L, network=n, arm=arm, value=acc, reference=cell[key]["path_accuracy"])
                check("no scene reached the cap", max(its) < cap, length=L, network=n, arm=arm, value=max(its), reference=cap)
                check("every scene converged", all(s["converged"] for s in ps), length=L, network=n, arm=arm)
                if arm == "T1":
                    check("T1 arm: all loci spiking, t_sub 1",
                          cell[key].get("all_loci_spiking") is True and cell[key]["arm_cfg"]["t_sub"] == 1 and cell[key]["repair"] == "T1",
                          length=L, network=n)
            R, T = scenes["rate"][n], scenes["T1"][n]
            check("both arms scored the same scenes", [s["index"] for s in R] == [s["index"] for s in T]
                  and all(r["pair_valid"] == t["pair_valid"] for r, t in zip(R, T)), length=L, network=n)
            # vs six-step record
            mdoc = matched[matched_files[n]]
            if mdoc is None:
                check("six-step record present", False, length=L, network=n)
            else:
                M = mdoc["per_seed"][str(n)]["length_sweep"]["L%d" % L]["rate"]["per_scene"]
                same = (len(M) == len(R) and all(
                    m["index"] == r["index"] and m["pair_valid"] == r["pair_valid"] and m["correct"] == r["correct"]
                    and m["selected"] == r["selected"] and m["iterations"] == r["iterations"] for m, r in zip(M, R)))
                check("rate arm == six-step record scene by scene",
                      same, length=L, network=n, scenes=len(R))
            # vs the earlier one-step record
            if L in t1_rows:
                tr = t1_rows[L]["spiking_all_loci_T1"]
                its = [s["iterations"] for s in T]
                check("T1 per-net mean iters == earlier T1 record",
                      abs(mean(its) - tr["iters_per_seed"][n]) < 1e-6, length=L, network=n, value=mean(its), reference=tr["iters_per_seed"][n])
                acc = sum(int(s["correct"]) for s in T) / len(T)
                check("T1 per-net acc == earlier T1 record", abs(acc - tr["acc_per_seed"][n]) < 1e-9,
                      length=L, network=n, value=acc, reference=tr["acc_per_seed"][n])

        # per arm, 1000 scenes
        for arm, key in ARMS:
            its_all, per_net_mean, per_net_median = [], [], []
            for n in NETWORKS:
                its = [s["iterations"] for s in scenes[arm][n]]
                its_all += its
                per_net_mean.append(mean(its))
                per_net_median.append(median(its))
                pooled[arm]["allp"] += [(L, it) for it in its]
                pooled[arm]["okp"] += [(L, s["iterations"]) for s in scenes[arm][n] if s["correct"]]
            acc_net = [sum(int(s["correct"]) for s in scenes[arm][n]) / len(scenes[arm][n]) for n in NETWORKS]
            row["arms"][arm] = dict(n=len(its_all), median=median(its_all), mean=mean(its_all), min=min(its_all), max=max(its_all),
                                    per_network_mean=per_net_mean, per_network_median=per_net_median,
                                    accuracy_per_network=acc_net, accuracy_mean=mean(acc_net))
        row["n_scenes"] = row["arms"]["T1"]["n"]
        if refs["iterations"] is not None:
            ref_med = refs["iterations"]["arms"]["rate"]["by_length"]["L%d" % L]["median"]
            check("rate median == iterations_36 record", abs(row["arms"]["rate"]["median"] - ref_med) < 1e-9,
                  length=L, value=row["arms"]["rate"]["median"], reference=ref_med)
        # paired per-scene diff, T1 minus rate
        diffs, more, fewer, same = [], 0, 0, 0
        per_net_ratio_med, per_net_ratio_mean = [], []
        for n in NETWORKS:
            ri = [s["iterations"] for s in scenes["rate"][n]]
            ti = [s["iterations"] for s in scenes["T1"][n]]
            d = [t - r for r, t in zip(ri, ti)]
            diffs += d
            more += sum(1 for x in d if x > 0)
            fewer += sum(1 for x in d if x < 0)
            same += sum(1 for x in d if x == 0)
            per_net_ratio_med.append(median(ti) / median(ri))
            per_net_ratio_mean.append(mean(ti) / mean(ri))
        ra, ta = row["arms"]["rate"], row["arms"]["T1"]
        row["paired"] = dict(n_scenes=len(diffs), diff_median=median(diffs), diff_mean=mean(diffs), diff_min=min(diffs), diff_max=max(diffs),
                             n_one_step_more=more, n_one_step_fewer=fewer, n_equal=same,
                             ratio_of_medians=ta["median"] / ra["median"], ratio_of_means=ta["mean"] / ra["mean"],
                             ratio_of_medians_per_network=per_net_ratio_med, ratio_of_means_per_network=per_net_ratio_mean)
        check("more + fewer + equal == n", more + fewer + same == len(diffs), length=L)
        if L in t1_rows:
            rr = t1_rows[L]["iter_ratio_spk_over_rate_of_means"]
            check("ratio of means == earlier T1 record",
                  abs(row["paired"]["ratio_of_means"] - rr) < 1e-9, length=L, value=row["paired"]["ratio_of_means"], reference=rr)
        # path accuracy by separation
        for name, flag in STRATA:
            block = dict(n_per_network=[], n=0, arms={})
            cnt = {arm: [] for arm, _ in ARMS}
            ro_net, to_net = [], []
            for n in NETWORKS:
                R, T = scenes["rate"][n], scenes["T1"][n]
                sel = [(r, t) for r, t in zip(R, T) if r["pair_valid"] == flag]
                block["n_per_network"].append(len(sel))
                cnt["rate"].append(sum(int(r["correct"]) for r, t in sel))
                cnt["T1"].append(sum(int(t["correct"]) for r, t in sel))
                ro_net.append(sum(1 for r, t in sel if r["correct"] and not t["correct"]))
                to_net.append(sum(1 for r, t in sel if t["correct"] and not r["correct"]))
            block["n"] = sum(block["n_per_network"])
            for arm, _ in ARMS:
                fr = [c / k for c, k in zip(cnt[arm], block["n_per_network"]) if k > 0]
                block["arms"][arm] = dict(correct_per_network=cnt[arm], accuracy_mean=mean(fr) if fr else None,
                                          accuracy_pooled=sum(cnt[arm]) / block["n"] if block["n"] else None)
            ro, to = sum(ro_net), sum(to_net)
            block["discordant"] = dict(rate_only_correct=ro, T1_only_correct=to, p_two_sided_exact=exact_two_sided(ro, to),
                                       rate_only_per_network=ro_net, T1_only_per_network=to_net)
            block["networks_in_which_the_carriers_differ"] = [n for n, (x, y) in zip(NETWORKS, zip(ro_net, to_net)) if x or y]
            if block["arms"]["rate"]["accuracy_mean"] is not None:
                block["diff_mean_T1_minus_rate"] = block["arms"]["T1"]["accuracy_mean"] - block["arms"]["rate"]["accuracy_mean"]
            row["separation"][name] = block
        check("crowded + separated = all scenes", row["separation"]["crowded"]["n"] + row["separation"]["separated"]["n"] == row["n_scenes"], length=L)
        if refs["separation"] is not None:
            sref = refs["separation"]["by_length"]["L%d" % L]
            for name, _ in STRATA:
                check("%s n == separation_36 record" % name,
                      sref[name]["n"] == row["separation"][name]["n"] and sref[name]["n_per_network"] == row["separation"][name]["n_per_network"],
                      length=L, stratum=name, value=row["separation"][name]["n"], reference=sref[name]["n"])
                check("%s rate correct == separation_36 record" % name,
                      sref[name]["arms"]["rate"]["correct_per_network"] == row["separation"][name]["arms"]["rate"]["correct_per_network"],
                      length=L, stratum=name)
        out["by_length"]["L%d" % L] = row

    for arm, _ in ARMS:
        block = dict(all_scenes=stats(pooled[arm]["allp"]), correct_scenes=stats(pooled[arm]["okp"]),
                     medians=[out["by_length"]["L%d" % L]["arms"][arm]["median"] for L in LENGTHS],
                     means=[out["by_length"]["L%d" % L]["arms"][arm]["mean"] for L in LENGTHS])
        block["median_rose_at_every_step"] = all(block["medians"][i + 1] > block["medians"][i] for i in range(len(LENGTHS) - 1))
        block["mean_rose_at_every_step"] = all(block["means"][i + 1] > block["means"][i] for i in range(len(LENGTHS) - 1))
        out["arms"][arm] = block
    out["paired_summary"] = dict(
        diff_median=[out["by_length"]["L%d" % L]["paired"]["diff_median"] for L in LENGTHS],
        diff_mean=[out["by_length"]["L%d" % L]["paired"]["diff_mean"] for L in LENGTHS],
        n_one_step_more=[out["by_length"]["L%d" % L]["paired"]["n_one_step_more"] for L in LENGTHS],
        ratio_of_medians=[out["by_length"]["L%d" % L]["paired"]["ratio_of_medians"] for L in LENGTHS],
        ratio_of_means=[out["by_length"]["L%d" % L]["paired"]["ratio_of_means"] for L in LENGTHS],
    )
    out["n_checks"] = len(checks)
    out["n_failed"] = sum(1 for c in checks if c["result"] == "FAIL")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for L in LENGTHS:
        r = out["by_length"]["L%d" % L]
        p = r["paired"]
        print("L%-3d rate median %6.1f mean %7.2f | one-step median %6.1f mean %7.2f | ratio of medians %.3f, of means %.3f | "
              "per-scene one-step minus rate: median %+.1f mean %+.2f, more %d fewer %d equal %d | crowded n %d acc rate %.3f one-step %.3f "
              "| separated n %d acc rate %.3f one-step %.3f"
              % (L, r["arms"]["rate"]["median"], r["arms"]["rate"]["mean"], r["arms"]["T1"]["median"], r["arms"]["T1"]["mean"],
                 p["ratio_of_medians"], p["ratio_of_means"], p["diff_median"], p["diff_mean"], p["n_one_step_more"], p["n_one_step_fewer"], p["n_equal"],
                 r["separation"]["crowded"]["n"], r["separation"]["crowded"]["arms"]["rate"]["accuracy_mean"], r["separation"]["crowded"]["arms"]["T1"]["accuracy_mean"],
                 r["separation"]["separated"]["n"], r["separation"]["separated"]["arms"]["rate"]["accuracy_mean"], r["separation"]["separated"]["arms"]["T1"]["accuracy_mean"]))
    for arm, _ in ARMS:
        b = out["arms"][arm]
        print("%-8s all scenes: n %d, rho %.4f, slope %.3f per cell | correct scenes: n %d, rho %.4f, slope %.3f | medians rose at every step: %s"
              % (arm, b["all_scenes"]["n_scenes"], b["all_scenes"]["spearman_rho"], b["all_scenes"]["slope_iterations_per_cell"],
                 b["correct_scenes"]["n_scenes"], b["correct_scenes"]["spearman_rho"], b["correct_scenes"]["slope_iterations_per_cell"],
                 b["median_rose_at_every_step"]))
    failed = [c for c in checks if c["result"] == "FAIL"]
    for c in failed[:20]:
        print("fail:", json.dumps(c))
    print("checks %d, failed %d, status %s -> %s" % (out["n_checks"], out["n_failed"], out["status"], a.out))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
