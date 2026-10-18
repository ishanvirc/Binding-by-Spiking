# rate vs A3 and T1, grid 36, lengths 3-7, per scene
# records: len_L00{3..7}_A3T1_scenes_cap240.json from spike_op_census.py --length_sweep --length_repair A3,T1 --settle_tmax 240 --per_scene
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

ARMS = (("rate", "rate"), ("A3", "spiking_all_loci_A3"), ("T1", "spiking_all_loci_T1"))
SPIKING = ("A3", "T1")
STRATA = (("separated", True), ("crowded", False))
A3_GAIN_SCALE = 0.8 / 0.306952  # A3 factor: 0.80 at y1 over the control gain 0.306952


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mean(v):
    return math.fsum(v) / len(v)


def median(v):
    s = sorted(v)
    n = len(s)
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder of the per-scene records")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="analysis/length/length_sweep_paired_L003_L030_A3.json",
                    help="earlier paired record, rate and A3, lengths 3 to 30")
    ap.add_argument("--window-sweep", default="results/readout_window_sweep.json",
                    help="readout-window sweep on the standard held-out scenes")
    ap.add_argument("--lengths", default="3,4,5,6,7")
    ap.add_argument("--networks", default="0,1,2,3,4")
    ap.add_argument("--n", type=int, default=200, help="scenes per network and length")
    ap.add_argument("--cap", type=int, default=240, help="iteration cap every record must carry")
    ap.add_argument("--pattern", default="len_L%03d_A3T1_scenes_cap240.json")
    ap.add_argument("--runner", default="src/mvbasnn/experiments/spike_op_census.py",
                    help="census runner (hashed)")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    networks = [int(x) for x in a.networks.split(",")]

    out = dict(
        produced_by="analysis/length/length_sweep_L003_L007_scenes_36.py",
        inputs=[], lengths=list(lengths), networks=list(networks), scenes_per_network=a.n, cap=a.cap,
        by_length={}, pooled={}, window_sweep={}, status="PASS",
    )
    checks = []

    def check(name, ok, **kw):
        checks.append(dict(check=name, result="PASS" if ok else "FAIL", **kw))
        if not ok:
            out["status"] = "FAIL"

    ref = json.load(open(rp(a.reference))) if os.path.exists(rp(a.reference)) else None
    out["inputs"].append(dict(role="paired record, lengths 3 to 30", path=a.reference, present=ref is not None,
                              sha256=sha256(rp(a.reference)) if ref is not None else None))
    check("paired record present", ref is not None, path=a.reference)
    ref_rows = {r["length"]: r for r in ref["rows"]} if ref else {}
    win = json.load(open(rp(a.window_sweep))) if os.path.exists(rp(a.window_sweep)) else None
    out["inputs"].append(dict(role="readout-window sweep", path=a.window_sweep,
                              present=win is not None, sha256=sha256(rp(a.window_sweep)) if win is not None else None))
    check("window sweep present", win is not None, path=a.window_sweep)
    out["inputs"].append(dict(role="census runner", path=a.runner, present=os.path.exists(rp(a.runner)),
                              sha256=sha256(rp(a.runner)) if os.path.exists(rp(a.runner)) else None))
    check("runner present", os.path.exists(rp(a.runner)), path=a.runner)
    counter = os.path.join(os.path.dirname(os.path.dirname(a.runner)), "spiking_port", "spike_op_counter.py")  # the counter lives beside the network, not the census
    out["inputs"].append(dict(role="op counter", path=counter, present=os.path.exists(rp(counter)),
                              sha256=sha256(rp(counter)) if os.path.exists(rp(counter)) else None))
    check("op counter present", os.path.exists(rp(counter)), path=counter)

    pooled_its = {arm: [] for arm, _ in ARMS}  # (length, iterations) per scene, equal-weight pooling
    for L in lengths:
        path = os.path.join(a.dir, a.pattern % L)
        doc = json.load(open(path))
        cfg = doc["config"]
        cap = cfg.get("settle_tmax_override")
        check("record cap == stated cap", cap == a.cap, length=L, value=cap, reference=a.cap)
        check("per-scene length sweep at L with arms A3,T1",
              cfg.get("length_sweep") is True and cfg.get("length_repair") == "A3,T1" and str(cfg.get("lengths_override")) == str(L)
              and (cfg.get("sweep_protocol") or {}).get("per_scene") is True, length=L, length_repair=cfg.get("length_repair"),
              lengths_override=cfg.get("lengths_override"))
        check("record nets and scenes per net",
              [int(s) for s in cfg["seeds"]] == list(networks) and cfg.get("heldout_n") == a.n, length=L,
              networks=[int(s) for s in cfg["seeds"]], scenes_per_network=cfg.get("heldout_n"))
        sp = cfg.get("sweep_protocol") or {}
        check("grid 36, heldout scenes, no length cap", sp.get("grid") == 36 and sp.get("scenes") == "heldout"
              and sp.get("length_cap") is None, length=L, sweep_protocol=sp)
        out["inputs"].append(dict(role="per-scene record", path=path, sha256=sha256(path), mode=doc.get("mode"),
                                  measured_at_head=doc.get("measured_at_head"), torch_version=doc.get("torch_version"),
                                  device=doc.get("device"), cap=cap, length_repair=cfg.get("length_repair"), lengths=[L],
                                  networks=[int(s) for s in cfg["seeds"]], scenes_per_network=cfg.get("heldout_n")))

        row = dict(n_scenes=0, arms={}, paired={}, separation={})
        scenes = {arm: {} for arm, _ in ARMS}
        excluded = {arm: [] for arm, _ in ARMS}
        for n in networks:
            cell = doc["per_seed"][str(n)]["length_sweep"]["L%d" % L]
            for arm, key in ARMS:
                c = cell[key]
                ps = c["per_scene"]
                scenes[arm][n] = ps
                excluded[arm].append(c.get("stimuli_excluded_by_solvability_filter"))
                check("per_scene count == n_scored", len(ps) == c["n_scored"], length=L, network=n, arm=arm, value=len(ps),
                      reference=c["n_scored"])
                check("per_scene count == n", len(ps) == a.n, length=L, network=n, arm=arm, value=len(ps))
                check("stimulus_length == L", c.get("stimulus_length") == L, length=L, network=n, arm=arm,
                      value=c.get("stimulus_length"))
                its = [s["iterations"] for s in ps]
                summ = c["per_scene_summary"]
                check("runner median == recomputed", abs(median(its) - summ["iterations_median"]) < 1e-9,
                      length=L, network=n, arm=arm, value=median(its), reference=summ["iterations_median"])
                check("mean iters == outer_loop_steps_per_inference",
                      abs(mean(its) - c["outer_loop_steps_per_inference"]) < 1e-6, length=L, network=n, arm=arm, value=mean(its),
                      reference=c["outer_loop_steps_per_inference"])
                check("outer_loop_steps_total == sum of iters", sum(its) == c["outer_loop_steps_total"],
                      length=L, network=n, arm=arm, value=sum(its), reference=c["outer_loop_steps_total"])
                acc = sum(int(s["correct"]) for s in ps) / len(ps)
                check("path_accuracy == fraction correct", abs(acc - c["path_accuracy"]) < 1e-9,
                      length=L, network=n, arm=arm, value=acc, reference=c["path_accuracy"])
                check("no scene reached the cap", max(its) < cap and summ.get("iterations_max") == max(its) and summ.get("t_max") == cap,
                      length=L, network=n, arm=arm, value=max(its), reference=cap)
                check("every scene converged", all(s["converged"] for s in ps) and summ.get("n_not_converged") == 0, length=L,
                      network=n, arm=arm)
                if arm == "T1":
                    check("T1 arm: all loci spiking, t_sub 1",
                          c.get("all_loci_spiking") is True and c["arm_cfg"]["t_sub"] == 1 and c["repair"] == "T1", length=L, network=n)
                if arm == "A3":
                    check("A3 arm: all loci spiking, t_sub 6, gain scale",
                          c.get("all_loci_spiking") is True and c["arm_cfg"]["t_sub"] == 6 and c["repair"] == "A3"
                          and abs(c["gain_scale_over_control"] - A3_GAIN_SCALE) < 1e-4 and abs(c["current_gain_per_locus"]["y1"] - 0.8) < 1e-9,
                          length=L, network=n, gain_scale=c.get("gain_scale_over_control"))
            R = scenes["rate"][n]
            for arm in SPIKING:
                S = scenes[arm][n]
                check("%s arm scored the rate arm's scenes" % arm, [s["index"] for s in R] == [s["index"] for s in S]
                      and all(r["pair_valid"] == s["pair_valid"] for r, s in zip(R, S)), length=L, network=n)
            check("same exclusions in all arms", len({excluded[arm][-1] for arm, _ in ARMS}) == 1, length=L, network=n,
                  value={arm: excluded[arm][-1] for arm, _ in ARMS})

        # per arm, pooled scenes
        for arm, key in ARMS:
            its_all, per_net_mean, per_net_median = [], [], []
            for n in networks:
                its = [s["iterations"] for s in scenes[arm][n]]
                its_all += its
                per_net_mean.append(mean(its))
                per_net_median.append(median(its))
                pooled_its[arm] += [(L, it) for it in its]
            acc_net = [sum(int(s["correct"]) for s in scenes[arm][n]) / len(scenes[arm][n]) for n in networks]
            row["arms"][arm] = dict(n=len(its_all), median=median(its_all), mean=mean(its_all), min=min(its_all), max=max(its_all),
                                    per_network_mean=per_net_mean, per_network_median=per_net_median,
                                    accuracy_per_network=acc_net, accuracy_mean=mean(acc_net),
                                    excluded_per_network=excluded[arm])
        row["n_scenes"] = row["arms"]["rate"]["n"]
        # spiking arms vs rate
        for arm in SPIKING:
            diffs, more, fewer, same = [], 0, 0, 0
            acc_diff_net = []
            for n in networks:
                ri = [s["iterations"] for s in scenes["rate"][n]]
                si = [s["iterations"] for s in scenes[arm][n]]
                d = [t - r for r, t in zip(ri, si)]
                diffs += d
                more += sum(1 for x in d if x > 0)
                fewer += sum(1 for x in d if x < 0)
                same += sum(1 for x in d if x == 0)
                acc_diff_net.append(row["arms"][arm]["accuracy_per_network"][networks.index(n)]
                                    - row["arms"]["rate"]["accuracy_per_network"][networks.index(n)])
            ra, sa = row["arms"]["rate"], row["arms"][arm]
            row["paired"][arm] = dict(
                n_scenes=len(diffs), accuracy_diff_per_network=acc_diff_net, accuracy_diff_mean=mean(acc_diff_net),
                ratio_of_means=sa["mean"] / ra["mean"], ratio_of_medians=sa["median"] / ra["median"],
                ratio_of_means_per_network=[s / r for s, r in zip(sa["per_network_mean"], ra["per_network_mean"])],
                iter_diff_median=median(diffs), iter_diff_mean=mean(diffs), iter_diff_min=min(diffs), iter_diff_max=max(diffs),
                n_spiking_more=more, n_spiking_fewer=fewer, n_equal=same)
            check("more + fewer + equal == n (%s)" % arm, more + fewer + same == len(diffs), length=L)
            check("acc diff mean == spk mean - rate mean (%s)" % arm,
                  abs(row["paired"][arm]["accuracy_diff_mean"] - (sa["accuracy_mean"] - ra["accuracy_mean"])) < 1e-12, length=L)
        # vs the earlier paired record (rate and A3 at 3, 5 and 7)
        if L in ref_rows:
            rr = ref_rows[L]
            check("reference cap == cap", rr.get("cap") == cap, length=L, value=rr.get("cap"), reference=cap)
            for arm, key in (("rate", "rate"), ("A3", "spiking_all_loci_A3")):
                mine = row["arms"][arm]
                check("%s per-net acc == paired record" % arm,
                      all(abs(x - y) < 1e-9 for x, y in zip(mine["accuracy_per_network"], rr[key]["acc_per_seed"])), length=L,
                      value=mine["accuracy_per_network"], reference=rr[key]["acc_per_seed"])
                check("%s per-net mean iters == paired record" % arm,
                      max(abs(x - y) for x, y in zip(mine["per_network_mean"], rr[key]["iters_per_seed"])) < 1e-9, length=L,
                      value=mine["per_network_mean"], reference=rr[key]["iters_per_seed"])
                check("%s scenes and exclusions == paired record" % arm,
                      [len(scenes[arm][n]) for n in networks] == rr[key]["n_per_seed"] and mine["excluded_per_network"] == rr[key]["excluded_per_seed"],
                      length=L, value=(mine["excluded_per_network"]), reference=rr[key]["excluded_per_seed"])
            check("A3 ratio of means == paired record",
                  abs(row["paired"]["A3"]["ratio_of_means"] - rr["iter_ratio_spk_over_rate_of_means"]) < 1e-9, length=L,
                  value=row["paired"]["A3"]["ratio_of_means"], reference=rr["iter_ratio_spk_over_rate_of_means"])
            check("A3 acc diff == paired record diff_mean",
                  abs(row["paired"]["A3"]["accuracy_diff_mean"] - rr["diff_mean"]) < 1e-9, length=L,
                  value=row["paired"]["A3"]["accuracy_diff_mean"], reference=rr["diff_mean"])
        # path accuracy by separation
        for name, flag in STRATA:
            block = dict(n_per_network=[], n=0, arms={}, discordant={})
            cnt = {arm: [] for arm, _ in ARMS}
            for n in networks:
                sel = [i for i, r in enumerate(scenes["rate"][n]) if r["pair_valid"] == flag]
                block["n_per_network"].append(len(sel))
                for arm, _ in ARMS:
                    cnt[arm].append(sum(int(scenes[arm][n][i]["correct"]) for i in sel))
            block["n"] = sum(block["n_per_network"])
            for arm, _ in ARMS:
                fr = [c / k for c, k in zip(cnt[arm], block["n_per_network"]) if k > 0]
                block["arms"][arm] = dict(correct_per_network=cnt[arm], accuracy_mean=mean(fr) if fr else None,
                                          accuracy_pooled=sum(cnt[arm]) / block["n"] if block["n"] else None)
            for arm in SPIKING:
                ro = to = 0
                for n in networks:
                    for r, s in zip(scenes["rate"][n], scenes[arm][n]):
                        if r["pair_valid"] != flag:
                            continue
                        ro += int(r["correct"] and not s["correct"])
                        to += int(s["correct"] and not r["correct"])
                block["discordant"][arm] = dict(rate_only_correct=ro, spiking_only_correct=to, p_two_sided_exact=exact_two_sided(ro, to))
            row["separation"][name] = block
        check("crowded + separated = all scenes", row["separation"]["crowded"]["n"] + row["separation"]["separated"]["n"] == row["n_scenes"],
              length=L)
        out["by_length"]["L%d" % L] = row

    for arm, _ in ARMS:
        its = [it for _, it in pooled_its[arm]]
        out["pooled"][arm] = dict(n=len(its), mean=mean(its), median=median(its),
                                  mean_of_length_means=mean([out["by_length"]["L%d" % L]["arms"][arm]["mean"] for L in lengths]))
        check("pooled n == lengths x nets x scenes (%s)" % arm, len(its) == len(lengths) * len(networks) * a.n, arm=arm,
              value=len(its))
        check("pooled mean == mean of length means (%s)" % arm,
              abs(out["pooled"][arm]["mean"] - out["pooled"][arm]["mean_of_length_means"]) < 1e-9, arm=arm)
    for arm in SPIKING:
        out["pooled"]["ratio_of_means_%s_over_rate" % arm] = out["pooled"][arm]["mean"] / out["pooled"]["rate"]["mean"]
        out["pooled"]["ratio_of_means_%s_over_rate_per_length" % arm] = {
            "L%d" % L: out["by_length"]["L%d" % L]["paired"][arm]["ratio_of_means"] for L in lengths}
        out["pooled"]["accuracy_mean_%s" % arm] = mean([out["by_length"]["L%d" % L]["arms"][arm]["accuracy_mean"] for L in lengths])
    out["pooled"]["accuracy_mean_rate"] = mean([out["by_length"]["L%d" % L]["arms"]["rate"]["accuracy_mean"] for L in lengths])

    # window sweep, lengths mixed
    if win is not None:
        ps = win["per_seed"]
        keys = sorted(ps, key=lambda k: int(k))
        rate_it = [ps[k]["rate"]["outer_loop_steps_per_inference"] for k in keys]
        t1_it = [ps[k]["tsub_sweep"]["T1"]["outer_loop_steps_per_inference"] for k in keys]
        t1_acc = [ps[k]["tsub_sweep"]["T1"]["path_accuracy"] for k in keys]
        rate_acc = [ps[k]["rate"]["path_accuracy"] for k in keys]
        n_sc = [ps[k]["tsub_sweep"]["T1"]["n_scored"] for k in keys]
        out["window_sweep"] = dict(
            networks=[int(k) for k in keys], scenes_per_network=n_sc,
            rate_iterations_per_network=rate_it, one_step_iterations_per_network=t1_it,
            rate_iterations_mean=mean(rate_it), one_step_iterations_mean=mean(t1_it),
            ratio_of_means_T1_over_rate=mean(t1_it) / mean(rate_it),
            ratio_per_network=[t / r for t, r in zip(t1_it, rate_it)],
            rate_accuracy_per_network=rate_acc, one_step_accuracy_per_network=t1_acc,
            rate_accuracy_mean=mean(rate_acc), one_step_accuracy_mean=mean(t1_acc))
        check("window sweep: 5 nets x 200 scenes", len(keys) == 5 and all(x == 200 for x in n_sc))

    out["n_checks"] = len(checks)
    out["n_failed"] = sum(1 for c in checks if c["result"] == "FAIL")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("status", out["status"], "checks", out["n_checks"], "failed", out["n_failed"], "->", a.out)
    for L in lengths:
        row = out["by_length"]["L%d" % L]
        line = "L%d" % L
        for arm, _ in ARMS:
            ar = row["arms"][arm]
            line += " | %s acc %.3f mean %.3f med %.1f" % (arm, ar["accuracy_mean"], ar["mean"], ar["median"])
        for arm in SPIKING:
            p = row["paired"][arm]
            line += " | %s/rate means %.4f medians %.4f diff %+.4f" % (arm, p["ratio_of_means"], p["ratio_of_medians"], p["accuracy_diff_mean"])
        print(line)
    for arm in SPIKING:
        print("pooled %s/rate means %.4f" % (arm, out["pooled"]["ratio_of_means_%s_over_rate" % arm]))
    if out["window_sweep"]:
        w = out["window_sweep"]
        print("window sweep T1 %.3f / rate %.3f = %.4f, per net %s"
              % (w["one_step_iterations_mean"], w["rate_iterations_mean"], w["ratio_of_means_T1_over_rate"],
                 [round(x, 4) for x in w["ratio_per_network"]]))
    if out["n_failed"]:
        print("failed checks:")
        for c in checks:
            if c["result"] == "FAIL":
                print("  ", json.dumps(c)[:300])
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
