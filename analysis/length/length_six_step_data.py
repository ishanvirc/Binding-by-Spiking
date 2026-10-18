"""six-step (A3 scaled), one-step (T1) and rate arms per curve length, means printed half up."""
import glob, json, os, re, sys
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
D_A3 = os.path.join(REPO, "results", "length_sweep_to150_A3")
D_T1 = os.path.join(REPO, "results", "length_sweep_T1")
OUT = os.path.join(HERE, "length_six_step.json")
LENGTHS = [30, 60, 90, 120, 150]
NETS = ["0", "1", "2", "3", "4"]
# nine label-carrying loop convs, as in length_t1_data.py
NINE = ["sidecar.hidden1.fb", "sidecar.hidden1.ff", "sidecar.hidden1.h", "sidecar.hidden2.ff", "sidecar.hidden2.h",
        "sidecar.input_layer.fb", "sidecar.output_layer.skip.0", "sidecar.output_layer.skip.1", "sidecar.output_layer.skip.2"]
NZW = "sops_exact_nonzero_weights_binary_unmatched_per_inference"


def D(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def mean(vals):
    return sum(vals, Decimal(0)) / Decimal(len(vals))


def is_half(x, places):
    s = x.scaleb(places)
    return s - s.to_integral_value(rounding=ROUND_FLOOR) == Decimal("0.5")


def printed(x, places):
    # half up; the half-way cases get listed in the output
    r = x.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return "{:,}".format(int(r)) if places == 0 else format(r, "f")


def need(cond, msg):
    if not cond:
        sys.exit("check failed: " + msg)


def cells(folder, pattern, arm_name):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, pattern))):
        L = int(re.search(r"_L(\d+)_", os.path.basename(f)).group(1))
        d = json.load(open(f, encoding="utf-8"))
        for s, ps in d["per_seed"].items():
            cell = ps["length_sweep"]["L%d" % L]
            need((L, s) not in out, "net %s L%d in two files" % (s, L))
            need(set(cell) >= {"rate", arm_name}, "%s: arms rate and %s" % (f, arm_name))
            out[(L, s)] = {"file": os.path.relpath(f, REPO).replace(os.sep, "/"), "rate": cell["rate"], "spk": cell[arm_name]}
    for L in LENGTHS:
        need(sorted(s for (l, s) in out if l == L) == NETS, "L%d: five networks" % L)
    return out


def summarize(recs):
    acc = [D(r["path_accuracy"]) for r in recs]
    it = [D(r["outer_loop_steps_per_inference"]) for r in recs]
    sp = [sum((D(v.get("spikes_per_inference", 0)) for n, v in r["loci"].items() if n.startswith("sidecar")), Decimal(0)) for r in recs]
    d9 = [sum((D(r["synapse_layers"][k]["macs_dense_per_inference"]) for k in NINE), Decimal(0)) for r in recs]
    nb = [sum((D(r["synapse_layers"][k].get("input_nonbinary_elements") or 0) for k in NINE), Decimal(0)) for r in recs]
    nz = [sum((D(r["synapse_layers"][k].get(NZW) or 0) for k in NINE), Decimal(0)) for r in recs]
    need(all(r.get("n_scored") == 200 for r in recs), "200 scenes per network")
    halves = [q for q, pl in (("iterations", 2),) if is_half(mean(it), pl)]
    halves += [q for q, v in (("loop_spikes", mean(sp)), ("dense_nine", mean(d9))) if is_half(v, 0)]
    return dict(acc_per_network=[float(a) for a in acc], acc_mean=float(mean(acc)), acc_printed=printed(mean(acc), 3),
                iters_per_network=[float(x) for x in it], iters_mean=float(mean(it)), iters_printed=printed(mean(it), 2),
                loop_spikes_per_network=[float(x) for x in sp], loop_spikes_mean=float(mean(sp)), loop_spikes_printed=printed(mean(sp), 0),
                dense_nine_per_network=[float(x) for x in d9], dense_nine_mean=float(mean(d9)), dense_nine_printed=printed(mean(d9), 0),
                nonbinary_input_elements_nine=[float(x) for x in nb], exact_nzw_nine_per_network=[float(x) for x in nz],
                half_way_cases=halves)


def main():
    a3 = cells(D_A3, "len150_L*_cap2400.json", "spiking_all_loci_A3")
    t1 = cells(D_T1, "len_L*_T1_exact_cap2400.json", "spiking_all_loci_T1")
    t1json = json.load(open(os.path.join(HERE, "length_t1.json"), encoding="utf-8"))
    t1rows = {r["length"]: r for r in t1json["rows"]}
    expo = json.load(open(os.path.join(HERE, "stats_exponent.json"), encoding="utf-8"))["length_means"]
    out = {"rows": [], "table3": []}
    for L in LENGTHS:
        files = sorted({a3[(L, s)]["file"] for s in NETS})
        rate = summarize([a3[(L, s)]["rate"] for s in NETS])
        six = summarize([a3[(L, s)]["spk"] for s in NETS])
        rate_t1 = summarize([t1[(L, s)]["rate"] for s in NETS])
        one = summarize([t1[(L, s)]["spk"] for s in NETS])
        # same scenes in both sweeps, so the rate arms must agree net by net
        for k in ("acc_per_network", "iters_per_network", "dense_nine_per_network"):
            need(rate[k] == rate_t1[k], "L%d: rate arm differs between the A3 and T1 sweeps in %s" % (L, k))
        # six-step gets graded input at the nine convs on every net, so no exact count there
        need(all(x > 0 for x in six["nonbinary_input_elements_nine"]), "L%d: six-step input not graded on some net" % L)
        need(all(x == 0 for x in one["nonbinary_input_elements_nine"]), "L%d: one-step input not binary on some net" % L)
        # the per-length spike means are the points of the log-log fit
        need(abs(six["loop_spikes_mean"] - expo[str(L)]) < 1e-6, "L%d: loop spikes differ from stats_exponent.json" % L)
        # length_t1.json rounds with python round; has to agree with half up here
        r1 = t1rows[L]
        for arm, me, keys in (("rate", rate_t1, r1["rate"]), ("one-step", one, r1["spiking_all_loci_T1"])):
            same = (me["acc_printed"] == format(Decimal(repr(keys["acc_mean"])).quantize(Decimal("0.001")), "f")
                    and me["iters_printed"] == format(Decimal(repr(keys["iters_mean"])).quantize(Decimal("0.01")), "f")
                    and int(me["loop_spikes_printed"].replace(",", "")) == keys["loop_spikes_mean"]
                    and int(me["dense_nine_printed"].replace(",", "")) == keys["dense_macs_nine_mean"])
            need(same, "L%d: %s arm printed differently than in length_t1.json" % (L, arm))
        exact_one = "{:,}".format(r1["spiking_all_loci_T1"]["exact_nzw_sops_nine_mean"])
        need(int(exact_one.replace(",", "")) == round(sum(one["exact_nzw_nine_per_network"]) / 5), "L%d: exact count" % L)
        iters_ratio = mean([D(x) for x in six["iters_per_network"]]) / mean([D(x) for x in rate["iters_per_network"]])
        dense_ratio = D(six["dense_nine_mean"]) / D(rate["dense_nine_mean"])
        row = {"length": L, "files": files, "networks": NETS, "rate": rate, "six_step_joint_A3_scaled": six, "one_step_T1": one,
               "iter_ratio_six_over_rate_of_means": float(iters_ratio), "iter_ratio_printed": printed(iters_ratio, 2),
               "dense_ratio_six_over_rate": float(dense_ratio), "dense_ratio_printed": printed(dense_ratio, 2),
               "diff_acc_six_minus_rate": float(D(six["acc_mean"]) - D(rate["acc_mean"]))}
        out["rows"].append(row)
        for arm, s in (("rate carrier", rate), ("six-step joint configuration", six), ("one-step configuration", one)):
            out["table3"].append({"length": L, "arm": arm, "path_acc": s["acc_printed"], "iterations": s["iters_printed"],
                                  "loop_spikes": s["loop_spikes_printed"], "dense_count": s["dense_nine_printed"],
                                  "exact_count": exact_one if arm == "one-step configuration" else "graded input"})
    out["iter_ratio_range_printed"] = [min(r["iter_ratio_printed"] for r in out["rows"]), max(r["iter_ratio_printed"] for r in out["rows"])]
    out["dense_ratio_range_printed"] = [min(r["dense_ratio_printed"] for r in out["rows"]), max(r["dense_ratio_printed"] for r in out["rows"])]
    out["half_way_cases"] = [(r["length"], arm, q) for r in out["rows"] for arm in ("rate", "six_step_joint_A3_scaled", "one_step_T1") for q in r[arm]["half_way_cases"]]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for t in out["table3"]:
        print("L%-4d %-30s acc %s it %8s spikes %12s dense %15s exact %s" % (t["length"], t["arm"], t["path_acc"], t["iterations"], t["loop_spikes"], t["dense_count"], t["exact_count"]))
    print("six-step over rate: iterations %s to %s, dense count %s to %s" % (*out["iter_ratio_range_printed"], *out["dense_ratio_range_printed"]))
    print("half-way cases (printed half up):", out["half_way_cases"] or "none")
    print("wrote", os.path.relpath(OUT, REPO))


if __name__ == "__main__":
    main()
