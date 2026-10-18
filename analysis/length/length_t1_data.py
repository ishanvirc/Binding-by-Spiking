"""T1 arm vs the rate arm per curve length, from the exact-count runs."""
import glob, json, os, re, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
D = os.path.join(REPO, "results", "length_sweep_T1")
OUT = os.path.join(HERE, "length_t1.json")
# loop convs minus input_layer.li (graded input in every arm, dense-10 only)
NINE = ["sidecar.hidden1.fb", "sidecar.hidden1.ff", "sidecar.hidden1.h", "sidecar.hidden2.ff", "sidecar.hidden2.h",
        "sidecar.input_layer.fb", "sidecar.output_layer.skip.0", "sidecar.output_layer.skip.1", "sidecar.output_layer.skip.2"]
# one accumulate per nonzero weight a binary input reaches
NZW = "sops_exact_nonzero_weights_binary_unmatched_per_inference"


def summarize(recs):
    acc = [r["path_accuracy"] for r in recs]
    it = [r["outer_loop_steps_per_inference"] for r in recs]
    sp = [sum(v.get("spikes_per_inference", 0) for n, v in r["loci"].items() if n.startswith("sidecar")) for r in recs]
    d9 = [sum(r["synapse_layers"][k]["macs_dense_per_inference"] for k in NINE) for r in recs]
    d10 = [sum(v.get("macs_dense_per_inference", 0) for n, v in r["synapse_layers"].items() if n.startswith("sidecar")) for r in recs]
    nz = [sum((r["synapse_layers"][k].get(NZW) or 0) for k in NINE) for r in recs]
    nb = [sum(r["synapse_layers"][k].get("input_nonbinary_elements") or 0 for k in NINE) for r in recs]
    return dict(acc_per_network=acc, acc_mean=round(st.mean(acc), 4), iters_per_network=[round(x, 3) for x in it],
                iters_mean=round(st.mean(it), 2), loop_spikes_mean=round(st.mean(sp)), dense_macs_nine_mean=round(st.mean(d9)),
                dense_macs_ten_mean=round(st.mean(d10)), exact_nzw_sops_nine_mean=round(st.mean(nz)),
                exact_nzw_sops_nine_per_network=[round(x) for x in nz], nonbinary_input_elements_nine=nb,
                n_scored=[r.get("n_scored") for r in recs])


def main():
    out = {"rows": []}
    for f in sorted(glob.glob(os.path.join(D, "len_L*_T1_exact_cap2400.json"))):
        L = int(re.search(r"len_L(\d+)_", os.path.basename(f)).group(1))
        with open(f) as fh:
            d = json.load(fh)
        # exact count only valid when binary input was counted against unmatched weights
        assert d["_runner"]["count_binary_unmatched"] is True
        ps = d["per_seed"]
        cell = {s: ps[s]["length_sweep"]["L%d" % L] for s in sorted(ps)}
        row = {"length": L, "file": os.path.relpath(f, REPO).replace(os.sep, "/"), "networks": sorted(ps)}
        for arm in ("rate", "spiking_all_loci_T1"):
            row[arm] = summarize([cell[s][arm] for s in sorted(ps)])
        row["diff_acc_T1_minus_rate"] = round(row["spiking_all_loci_T1"]["acc_mean"] - row["rate"]["acc_mean"], 4)
        row["iter_ratio_T1_over_rate"] = round(row["spiking_all_loci_T1"]["iters_mean"] / row["rate"]["iters_mean"], 3)
        row["dense_over_exact_T1"] = round(row["spiking_all_loci_T1"]["dense_macs_nine_mean"] / row["spiking_all_loci_T1"]["exact_nzw_sops_nine_mean"], 1)
        out["rows"].append(row)
        print("L%-4d rate acc %.3f it %7.2f | T1 acc %.3f it %7.2f spikes %8d exact %10d dense9 %12d (x%.0f) | rate dense9 %12d | diff %+.3f" % (
            L, row["rate"]["acc_mean"], row["rate"]["iters_mean"], row["spiking_all_loci_T1"]["acc_mean"], row["spiking_all_loci_T1"]["iters_mean"],
            row["spiking_all_loci_T1"]["loop_spikes_mean"], row["spiking_all_loci_T1"]["exact_nzw_sops_nine_mean"], row["spiking_all_loci_T1"]["dense_macs_nine_mean"],
            row["dense_over_exact_T1"], row["rate"]["dense_macs_nine_mean"], row["diff_acc_T1_minus_rate"]))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", len(out["rows"]), "rows")


if __name__ == "__main__":
    main()
