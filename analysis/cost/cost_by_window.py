# cost per inference, rate vs spiking configs, T1..T12
import hashlib
import json
import os
import sys
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP, getcontext

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EVAL = "results/"
FILES = {"census": EVAL + "spike_op_census.json", "recovered": EVAL + "spike_op_census_recovered.json",
         "all_loci": EVAL + "spike_op_census_all_loci.json", "tsub": EVAL + "readout_window_sweep.json",
         "exact": EVAL + "opcount_exact_T1/tsub1_exact_summary.json"}
RAW_EXACT = EVAL + "opcount_exact_T1/tsub1_exact_s%s.json"
OUT = os.path.join(HERE, "cost_by_window.json")
NETS = ["0", "1", "2", "3", "4"]
# nine label-carrying loop convs; the tenth (input layer self-inhibition) always gets graded input
NINE = ["sidecar.hidden1.fb", "sidecar.hidden1.ff", "sidecar.hidden1.h", "sidecar.hidden2.ff", "sidecar.hidden2.h",
        "sidecar.input_layer.fb", "sidecar.output_layer.skip.0", "sidecar.output_layer.skip.1", "sidecar.output_layer.skip.2"]
TENTH = "sidecar.input_layer.li"
TEN = NINE[:6] + [TENTH] + NINE[6:]
EIGHT = ["substrate.conv_in", "substrate.blocks.0.conv1", "substrate.blocks.0.conv2", "substrate.blocks.1.conv1",
         "substrate.blocks.1.conv2", "substrate.blocks.2.conv1", "substrate.blocks.2.conv2", "substrate.conv_out"]
SPIKE_FED = ["substrate.conv_in", "substrate.blocks.0.conv1", "substrate.blocks.1.conv1", "substrate.blocks.2.conv1"]
NZW = "sops_exact_nonzero_weights_binary_unmatched_per_inference"
# key, label, record, group under per_seed.<s>, loci exchanged
CONFIGS = [
    ("rate", "rate carrier", "census", ("rate",), "none"),
    ("y1_exchange", "unrepaired exchange at y1", "census", ("spike", "y1"), "y1"),
    ("A1_y1", "A1, beta = 1, at y1", "recovered", ("recovered", "A1_beta1"), "y1"),
    ("A2_y1", "A2, V_th = 0.2, at y1", "recovered", ("recovered", "A2_vth_0.2"), "y1"),
    ("A3_y1", "A3, g = 0.8, at y1", "recovered", ("recovered", "A3_gain_0.8"), "y1"),
    ("joint_unrepaired", "joint, unrepaired", "all_loci", ("all_loci", "base"), "y0, y1, y2"),
    ("joint_A1", "joint, A1", "all_loci", ("all_loci", "A1_beta1"), "y0, y1, y2"),
    ("joint_A2", "joint, A2", "all_loci", ("all_loci", "A2_vth_0.2"), "y0, y1, y2"),
    ("joint_A3_scaled", "joint, A3 scaled (six-step window)", "all_loci", ("all_loci", "A3_scaled"), "y0, y1, y2"),
    ("T1", "joint, one-step window", "tsub", ("tsub_sweep", "T1"), "y0, y1, y2"),
    ("T6", "joint, six-step window (sweep cell)", "tsub", ("tsub_sweep", "T6"), "y0, y1, y2"),
    ("T2", "joint, two-step window", "tsub", ("tsub_sweep", "T2"), "y0, y1, y2"),
    ("T3", "joint, three-step window", "tsub", ("tsub_sweep", "T3"), "y0, y1, y2"),
    ("T4", "joint, four-step window", "tsub", ("tsub_sweep", "T4"), "y0, y1, y2"),
    ("T8", "joint, eight-step window", "tsub", ("tsub_sweep", "T8"), "y0, y1, y2"),
    ("T12", "joint, twelve-step window", "tsub", ("tsub_sweep", "T12"), "y0, y1, y2"),
]
# rows in print order
T1C = [("rate", "rate carrier"), ("A1_y1", "A1 at y1"), ("A2_y1", "A2 at y1"), ("A3_y1", "A3 at y1"),
       ("joint_unrepaired", "unrepaired"), ("joint_A1", "A1 joint"), ("joint_A2", "A2 joint"), ("joint_A3_scaled", "A3 scaled joint")]
# columns
T4 = [("rate", "rate carrier"), ("joint_A3_scaled", "joint configuration (six-step window, A3 scaled)"), ("T1", "one-step configuration")]
# rate first, then the windows, longest first
WINDOWS = [("rate", None), ("T12", 12), ("T8", 8), ("T6", 6), ("T4", 4), ("T3", 3), ("T2", 2), ("T1", 1)]


def D(x):
    return Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def mean_of(vals):
    return sum(vals, Decimal(0)) / Decimal(len(vals))


def rnd(x, places):
    return x.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def is_half(x, places):
    s = x.scaleb(places)
    return s - s.to_integral_value(rounding=ROUND_FLOOR) == Decimal("0.5")


def printed(x, places):
    r = rnd(x, places)
    return "{:,}".format(int(r)) if places == 0 else format(r, "f")


def exact_str(x):
    return format(x.normalize(), "f")


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def need(cond, msg):
    if not cond:
        sys.exit("assertion failed: " + msg)


half_way_cases = []


def quantity(name, cfg_key, file, field, per_net, places):
    vals = [D(v) for v in per_net]
    m = mean_of(vals)
    q = {"file": file, "field": field, "per_network": [float(v) for v in vals], "mean": float(m), "mean_exact": exact_str(m),
         "places": places, "printed": printed(m, places), "half_way": is_half(m, places)}
    if q["half_way"]:
        half_way_cases.append({"configuration": cfg_key, "quantity": name, "mean_exact": q["mean_exact"], "places": places,
                               "printed_half_up": q["printed"]})
    return q


def fpath(group, rest):
    return "per_seed.{0..4}." + ".".join(group) + "." + rest


def layer_set(names):
    pre = names[0].split(".")[0]
    return pre + ".{" + ", ".join(n[len(pre) + 1:] for n in names) + "}"


def main():
    recs, hashes = {}, {}
    for k, rel in FILES.items():
        p = os.path.join(REPO, rel)
        recs[k] = json.load(open(p, encoding="utf-8"))
        hashes[k] = {"file": rel, "md5": md5(p), "measured_at_head": recs[k].get("measured_at_head")}
    for k in ("census", "recovered", "all_loci", "tsub"):
        need(sorted(recs[k]["per_seed"]) == NETS, "%s networks %s" % (k, sorted(recs[k]["per_seed"])))
        need(recs[k]["config"]["heldout_n"] == 200, "%s: heldout_n is %s" % (k, recs[k]["config"]["heldout_n"]))

    def arm(file, group, s):
        d = recs[file]["per_seed"][s]
        for g in group:
            d = d[g]
        return d

    # front end from the census rate arm (same in every arm, checked below)
    rate = [arm("census", ("rate",), s) for s in NETS]
    fe_sops = [D(a["totals"]["sops_exact_spike_driven_per_inference"]) for a in rate]
    fe_dense = [sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in EIGHT), Decimal(0)) for a in rate]
    for a in rate:
        need(sorted(k for k in a["synapse_layers"] if k.startswith("substrate.")) == sorted(EIGHT), "substrate: eight convs")
        need(sorted(k for k, v in a["synapse_layers"].items() if k.startswith("substrate.") and v["input_was_spikes"]) == sorted(SPIKE_FED),
             "spike-fed convs: conv_in and the first conv of each block")
        need(a["forward_calls"] == 200 and a["n_scored"] == 200, "rate arm: 200 held-out scenes")
    need(len(set(fe_dense)) == 1, "front-end dense count differs across nets: %s" % sorted(set(fe_dense)))
    spike_fed_dense = [sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in SPIKE_FED), Decimal(0)) for a in rate]
    need(all(abs(D(a["totals"]["macs_dense_on_layers_fed_by_spikes"]) / D(a["forward_calls"]) - x) == 0 for a, x in zip(rate, spike_fed_dense)),
         "stored spike-fed dense total != sum over the four convs")
    ff_dense = [sum((D(v["macs_dense_per_inference"]) for k, v in a["synapse_layers"].items() if k.startswith("ff.")), Decimal(0)) for a in rate]
    need(len(set(ff_dense)) == 1, "ff dense count differs across nets")
    FF = sorted(k for k in rate[0]["synapse_layers"] if k.startswith("ff."))
    for a in rate:
        need(sorted(k for k in a["synapse_layers"] if k.startswith("ff.")) == FF and len(FF) == 5, "ff group: five convs")
        need(all(not a["synapse_layers"][k]["input_was_spikes"] and D(a["synapse_layers"][k]["sops_exact_per_inference"]) == 0 for k in FF),
             "ff convs get no spikes")
    ff_missing = []

    configs = {}
    for key, label, f, group, loci in CONFIGS:
        arms = [arm(f, group, s) for s in NETS]
        for a in arms:
            need(a["forward_calls"] == 200 and a["n_scored"] == 200, "%s: 200 held-out scenes per network" % key)
            need(sorted(k for k in a["synapse_layers"] if k.startswith("sidecar.")) == sorted(TEN), "%s: ten sidecar convolutions" % key)
            if f == "tsub":
                need(a["t_sub"] == int(key[1:]), "%s: t_sub is %s" % (key, a["t_sub"]))
        for a, x, d in zip(arms, fe_sops, fe_dense):
            need(D(a["totals"]["sops_exact_spike_driven_per_inference"]) == x, "%s: front-end spike-driven count differs from the rate arm" % key)
            need(sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in EIGHT), Decimal(0)) == d, "%s: front-end dense count differs from the rate arm" % key)
        # ff group too: runs once on the rate map, same under both carriers
        for a, x in zip(arms, ff_dense):
            if not any(k.startswith("ff.") for k in a["synapse_layers"]):
                ff_missing.append(key)
                break
            need(sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in FF), Decimal(0)) == x, "%s: ff dense count differs from the rate arm" % key)
        file = FILES[f]
        c = {"label": label, "loci_exchanged": loci, "file": file, "group": "per_seed.<s>." + ".".join(group)}
        c["path_accuracy"] = quantity("path_accuracy", key, file, fpath(group, "path_accuracy"), [a["path_accuracy"] for a in arms], 3)
        c["iterations"] = quantity("iterations", key, file, fpath(group, "outer_loop_steps_per_inference"),
                                   [a["outer_loop_steps_per_inference"] for a in arms], 2)
        names = sorted(n for n in arms[0]["loci"] if n.startswith("sidecar"))
        for a in arms:
            need(sorted(n for n in a["loci"] if n.startswith("sidecar")) == names, "%s: sidecar loci differ across nets" % key)
        spikes = [sum((D(a["loci"][n]["spikes_per_inference"]) for n in names), Decimal(0)) for a in arms]
        if names:
            sf = fpath(group, "loci.{" + ", ".join(names) + "}.spikes_per_inference") if len(names) > 1 else fpath(group, "loci." + names[0] + ".spikes_per_inference")
        else:
            sf = fpath(group, "loci.sidecar.*.spikes_per_inference")
        c["loop_spikes"] = quantity("loop_spikes", key, file, sf, spikes, 0)
        c["loop_spike_loci"] = names
        d9 = [sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in NINE), Decimal(0)) for a in arms]
        d10 = [sum((D(a["synapse_layers"][k]["macs_dense_per_inference"]) for k in TEN), Decimal(0)) for a in arms]
        c["dense_nine"] = quantity("dense_nine", key, file, fpath(group, "synapse_layers." + layer_set(NINE) + ".macs_dense_per_inference"), d9, 0)
        c["dense_ten"] = quantity("dense_ten", key, file, fpath(group, "synapse_layers." + layer_set(TEN) + ".macs_dense_per_inference"), d10, 0)
        nb = [sum(a["synapse_layers"][k]["input_nonbinary_elements"] for k in NINE) for a in arms]
        c["nonbinary_input_elements_nine"] = {"file": file, "field": fpath(group, "synapse_layers." + layer_set(NINE) + ".input_nonbinary_elements"),
                                              "per_network": nb}
        # sops_exact_per_inference of a graded-input layer is a structural 0.0, not a measurement
        stored = [sum(a["synapse_layers"][k]["sops_exact_per_inference"] for k in TEN) for a in arms]
        c["stored_sops_exact_per_inference_ten"] = {"field": fpath(group, "synapse_layers." + layer_set(TEN) + ".sops_exact_per_inference"),
                                                    "per_network": stored}
        need(all(x == 0 for x in stored), "%s: stored loop sops not the structural zero" % key)
        if key == "T1":
            need(all(x == 0 for x in nb), "T1: nine convs binary input")
            need(sorted(arms[0]["loop_layers_binary_valued"]) == sorted(NINE), "T1: loop_layers_binary_valued == nine")
        else:
            need(all(x > 0 for x in nb), "%s: expected graded input at the nine convs" % key)
        configs[key] = c

    # exact count only at T1, where the nine convs get binary input
    ex = recs["exact"]
    t1 = configs["T1"]
    ex_per = []
    for i, s in enumerate(NETS):
        e = ex["per_seed"][s]
        need(e["forward_calls"] == 200 and sorted(e["loop_layers"]) == sorted(NINE), "exact summary net %s: 200 scenes, nine convs" % s)
        need(abs(sum(e["per_layer_nzw_per_inference"][k] for k in NINE) - e["loop_nzw_per_inference"]) < 1e-6, "exact summary net %s: per-layer sum" % s)
        need(abs(e["loop_macs_dense_per_inference"] - t1["dense_nine"]["per_network"][i]) < 1e-6, "exact summary net %s: dense != sweep" % s)
        raw = json.load(open(os.path.join(REPO, RAW_EXACT % s), encoding="utf-8"))
        need(list(raw["per_seed"]) == [s], "raw exact %s: net %s only" % (s, s))
        r1 = raw["per_seed"][s]["tsub_sweep"]["T1"]
        need(raw["_runner"]["count_binary_unmatched"] is True, "raw exact %s: count_binary_unmatched off" % s)
        need(all(r1["synapse_layers"][k]["input_binary_on_every_call"] is True for k in NINE), "raw exact %s: binary input every call" % s)
        need(abs(sum(r1["synapse_layers"][k][NZW] for k in NINE) - e["loop_nzw_per_inference"]) < 1e-6, "raw exact %s: per-layer sum == summary" % s)
        need(r1["outer_loop_steps_per_inference"] == t1["iterations"]["per_network"][i], "raw exact %s: iters == sweep" % s)
        ex_per.append(e["loop_nzw_per_inference"])
    nzw = quantity("exact", "T1", FILES["exact"], "seed_mean.loop_nzw_per_inference", ex_per, 0)
    need(abs(ex["seed_mean"]["loop_nzw_per_inference"] - nzw["mean"]) < 1e-6, "stored seed mean == mean of per-net")
    nzw["field_per_network"] = "per_seed.<s>.loop_nzw_per_inference"
    nzw["stored_seed_mean"] = ex["seed_mean"]["loop_nzw_per_inference"]
    nzw["raw_files"] = [RAW_EXACT % s for s in NETS]
    nzw["recurrent_six"] = {"field": "seed_mean.recurrent_nzw_per_inference", "value": ex["seed_mean"]["recurrent_nzw_per_inference"],
                            "printed": printed(D(ex["seed_mean"]["recurrent_nzw_per_inference"]), 0)}
    nzw["readout_three"] = {"field": "seed_mean.readout_nzw_per_inference", "value": ex["seed_mean"]["readout_nzw_per_inference"],
                            "printed": printed(D(ex["seed_mean"]["readout_nzw_per_inference"]), 0)}
    t1["exact"] = nzw
    for k, c in configs.items():
        if k != "T1":
            c["exact"] = None

    # records holding the same arm must agree
    for i, s in enumerate(NETS):
        a, b = arm("census", ("rate",), s), arm("tsub", ("rate",), s)
        need(a["outer_loop_steps_per_inference"] == b["outer_loop_steps_per_inference"] and a["path_accuracy"] == b["path_accuracy"] and
             all(a["synapse_layers"][k]["macs_dense_per_inference"] == b["synapse_layers"][k]["macs_dense_per_inference"] for k in TEN),
             "rate arm: sweep != census, net %s" % s)
    a6, b6 = configs["joint_A3_scaled"], configs["T6"]
    need(a6["iterations"]["per_network"] == b6["iterations"]["per_network"], "A3 scaled vs T6: iterations")
    need(a6["dense_nine"]["per_network"] == b6["dense_nine"]["per_network"] and a6["dense_ten"]["per_network"] == b6["dense_ten"]["per_network"],
         "A3 scaled vs T6: dense counts")
    gaps = [abs(D(x) - D(y)) for x, y in zip(a6["loop_spikes"]["per_network"], b6["loop_spikes"]["per_network"])]
    mean_gap = mean_of(gaps)
    need(max(gaps) < Decimal("0.05") and mean_gap < Decimal("0.01") and a6["loop_spikes"]["printed"] == b6["loop_spikes"]["printed"],
         "A3 scaled vs T6: spikes within 0.01 mean, 0.05 per net, same print")
    cross_checks = ["rate arm: sweep == census on every net",
                    "A3 scaled vs T6: same iters and dense; spikes differ by %s mean, %s max, both print %s" % (
                        exact_str(mean_gap), exact_str(max(gaps)), a6["loop_spikes"]["printed"]),
                    "front end: exact and dense == rate arm, net by net, all %d configs" % len(CONFIGS),
                    "tsub1_exact_summary: per-layer sums, dense, seed mean and the five raw files agree"]
    print("cross-checked: " + "; ".join(cross_checks))

    # two clusters, so report the range
    lo, hi = min(fe_sops), max(fe_sops)
    srt = sorted(fe_sops)
    gaps = sorted(((srt[i + 1] - srt[i], i) for i in range(len(srt) - 1)), reverse=True)
    need(gaps[0][0] >= 5 * gaps[1][0], "spike-driven counts not two clusters (gaps %s, %s)" % (exact_str(gaps[0][0]), exact_str(gaps[1][0])))
    low_c, high_c = srt[:gaps[0][1] + 1], srt[gaps[0][1] + 1:]
    fe_mean = mean_of(fe_sops)
    nearest = min(abs(v - fe_mean) for v in fe_sops)
    need(low_c[-1] < fe_mean < high_c[0], "mean not between the two clusters")
    need(nearest > max(low_c[-1] - low_c[0], high_c[-1] - high_c[0]), "mean closer to a net than a cluster is wide")
    sd_range = {"min": float(lo), "max": float(hi), "min_printed": printed(lo, 0), "max_printed": printed(hi, 0),
                "min_half_way": is_half(lo, 0), "max_half_way": is_half(hi, 0)}
    front_end = {
        "spike_driven": {
            "file": FILES["census"], "field": fpath(("rate",), "totals.sops_exact_spike_driven_per_inference"),
            "per_network": [float(v) for v in fe_sops],
            "range": sd_range,
            "printed": sd_range["min_printed"] + " to " + sd_range["max_printed"],
            "clusters": {"low": [float(v) for v in low_c], "high": [float(v) for v in high_c], "largest_gap": float(gaps[0][0]),
                         "next_largest_gap": float(gaps[1][0]), "mean_between_clusters": True, "nearest_network_to_mean": float(nearest)},
            "mean_not_printed": {"value": float(fe_mean), "exact": exact_str(fe_mean)},
        },
        "dense_eight": quantity("front_end_dense_eight", "front_end", FILES["census"], fpath(("rate",), "synapse_layers." + layer_set(EIGHT) + ".macs_dense_per_inference"), fe_dense, 0),
        "spike_fed_convolutions": SPIKE_FED,
        "spike_fed_dense": float(mean_of(spike_fed_dense)),
        "spike_fed_dense_field": fpath(("rate",), "synapse_layers." + layer_set(SPIKE_FED) + ".macs_dense_per_inference"),
    }
    need(not ff_missing, "ff group missing from: %s" % ff_missing)
    scale_selection = {
        "dense_five": quantity("scale_selection_dense_five", "scale_selection", FILES["census"], fpath(("rate",), "synapse_layers." + layer_set(FF) + ".macs_dense_per_inference"), ff_dense, 0),
        "convolutions": FF,
    }
    for end, v in (("min", lo), ("max", hi)):
        if is_half(v, 0):
            half_way_cases.append({"configuration": "front_end", "quantity": "front_end_spike_driven " + end, "mean_exact": exact_str(v), "places": 0, "printed_half_up": printed(v, 0)})

    # printed cells
    def cell(c, name):
        return c[name]["printed"]
    t4 = {"columns": [{"configuration": k, "label": lab} for k, lab in T4], "rows": []}
    for name, lab in (("path_accuracy", "path accuracy, mean"), ("iterations", "iterations, mean"), ("loop_spikes", "loop spikes"),
                      ("dense_nine", "loop dense count, nine label-carrying convolutions"), ("dense_ten", "loop dense count, all ten convolutions")):
        t4["rows"].append({"row": name, "label": lab, "cells": [cell(configs[k], name) for k, _ in T4]})
    t4["rows"].append({"row": "exact_nine", "label": "loop exact count, nine label-carrying convolutions",
                       "cells": [configs[k]["exact"]["printed"] if configs[k]["exact"] else "graded input" for k, _ in T4]})
    # one cell spanning all three
    t4["rows"].append({"row": "front_end_spike_driven", "label": "front end, exact count, range across networks", "span": 3,
                       "cells": [front_end["spike_driven"]["printed"]],
                       "range": [front_end["spike_driven"]["range"]["min_printed"], front_end["spike_driven"]["range"]["max_printed"]]})
    t4["rows"].append({"row": "front_end_dense_eight", "label": "front end, dense count of its eight convolutions", "span": 3, "cells": [front_end["dense_eight"]["printed"]]})
    t4["rows"].append({"row": "scale_selection_dense_five", "label": "scale-selection group, dense count of its five convolutions", "span": 3,
                       "cells": [scale_selection["dense_five"]["printed"]]})
    t1c = [{"row": i + 1, "label": lab, "configuration": k, "dense_nine": configs[k]["dense_nine"]["printed"], "path_accuracy": configs[k]["path_accuracy"]["printed"],
            "iterations": configs[k]["iterations"]["printed"], "loop_spikes": configs[k]["loop_spikes"]["printed"], "loci_exchanged": configs[k]["loci_exchanged"]}
           for i, (k, lab) in enumerate(T1C)]
    by_window = [{"window": k, "t_sub": t, "configuration": k, "label": configs[k]["label"],
                  "path_accuracy": configs[k]["path_accuracy"]["printed"], "iterations": configs[k]["iterations"]["printed"],
                  "loop_spikes": configs[k]["loop_spikes"]["printed"], "dense_nine": configs[k]["dense_nine"]["printed"],
                  "dense_ten": configs[k]["dense_ten"]["printed"],
                  "exact": configs[k]["exact"]["printed"] if configs[k]["exact"] else "graded input"}
                 for k, t in WINDOWS]

    # positive controls
    P = lambda k, q: configs[k][q]["printed"]
    controls = [
        ("rate: iterations 23.20", P("rate", "iterations"), "23.20"), ("rate: dense count, nine 337,710,179", P("rate", "dense_nine"), "337,710,179"),
        ("T6: iterations 49.75", P("T6", "iterations"), "49.75"), ("T6: loop spikes 65,444", P("T6", "loop_spikes"), "65,444"),
        ("T6: dense count, nine 412,532,406", P("T6", "dense_nine"), "412,532,406"),
        ("T1: iterations 21.47", P("T1", "iterations"), "21.47"), ("T1: loop spikes 5,642", P("T1", "loop_spikes"), "5,642"),
        ("T1: dense count, nine 332,830,836", P("T1", "dense_nine"), "332,830,836"), ("T1: exact count 66,790", configs["T1"]["exact"]["printed"], "66,790"),
        ("T1: recurrent six 66,116", nzw["recurrent_six"]["printed"], "66,116"), ("T1: readout three 674", nzw["readout_three"]["printed"], "674"),
        ("A1 at y1: iterations 59.99", P("A1_y1", "iterations"), "59.99"), ("A1 at y1: loop spikes 35,231", P("A1_y1", "loop_spikes"), "35,231"),
        ("joint A3 scaled: iterations 49.75", P("joint_A3_scaled", "iterations"), "49.75"), ("joint A3 scaled: loop spikes 65,444", P("joint_A3_scaled", "loop_spikes"), "65,444"),
        ("front end range, low 15,137,402", front_end["spike_driven"]["range"]["min_printed"], "15,137,402"),
        ("front end range, high 82,079,906", front_end["spike_driven"]["range"]["max_printed"], "82,079,906"),
        ("front end row prints the range", [r for r in t4["rows"] if r["row"] == "front_end_spike_driven"][0]["cells"][0], "15,137,402 to 82,079,906"),
        ("group: dense count 7,873,200", scale_selection["dense_five"]["printed"], "7,873,200"),
        ("fe mean in no cell: " + printed(fe_mean, 0), str(any(printed(fe_mean, 0) in c for r in t4["rows"] for c in r["cells"])), "False"),
    ]
    results = [{"control": n, "found": f, "expected": e, "pass": f == e} for n, f, e in controls]

    print("%-36s %6s %7s %12s %13s %13s %10s %11s" % ("configuration", "acc", "iters", "loop spikes", "dense nine", "dense ten", "exact", "nonbin nine"))
    for key, label, *_ in CONFIGS:
        c = configs[key]
        print("%-36s %6s %7s %12s %13s %13s %10s %11s" % (label[:36], c["path_accuracy"]["printed"], c["iterations"]["printed"], c["loop_spikes"]["printed"],
              c["dense_nine"]["printed"], c["dense_ten"]["printed"], c["exact"]["printed"] if c["exact"] else "graded",
              "{:,}".format(int(mean_of([D(x) for x in c["nonbinary_input_elements_nine"]["per_network"]])))))
    print("\nfront end (same in every config): exact count range %s per inference (mean %s not used, two clusters), dense eight %s" % (
              front_end["spike_driven"]["printed"], printed(fe_mean, 0), front_end["dense_eight"]["printed"]))
    print("  per network spike-driven: %s" % ", ".join(exact_str(v) for v in fe_sops))
    print("  ff group (same in every config): dense five %s per inference, no spikes" % scale_selection["dense_five"]["printed"])
    print("\nt4:")
    w = max(len(r["label"]) for r in t4["rows"])
    print("  %-*s | %s" % (w, "", " | ".join("%-22s" % lab[:22] for _, lab in T4)))
    for r in t4["rows"]:
        if r.get("span", 1) > 1:
            print("  %-*s | %s" % (w, r["label"], ("%s (one entry, three columns)" % r["cells"][0]).center(22 * 3 + 6)))
        else:
            print("  %-*s | %s" % (w, r["label"], " | ".join("%22s" % x for x in r["cells"])))
    print("\nt1c, dense nine:")
    for r in t1c:
        print("  %-18s %-12s acc %s iterations %s spikes %s  dense %s" % (r["label"], r["loci_exchanged"], r["path_accuracy"], r["iterations"], r["loop_spikes"], r["dense_nine"]))
    print("\nby readout window (joint, all three loci spiking):")
    print("  %-7s %6s %7s %12s %13s %13s %13s" % ("window", "acc", "iters", "loop spikes", "dense nine", "dense ten", "exact"))
    for r in by_window:
        print("  %-7s %6s %7s %12s %13s %13s %13s" % (r["window"], r["path_accuracy"], r["iterations"], r["loop_spikes"], r["dense_nine"], r["dense_ten"], r["exact"]))
    print("\nhalf up from exact decimal means: iters 2 places, acc 3, counts integer")
    print("half-way cases: %s" % (", ".join("%s %s = %s -> %s" % (h["configuration"], h["quantity"], h["mean_exact"], h["printed_half_up"]) for h in half_way_cases) or "none"))
    print("\npositive controls:")
    for r in results:
        print("  %s  %s: found %s" % ("PASS" if r["pass"] else "FAIL", r["control"], r["found"]))
    if not all(r["pass"] for r in results):
        sys.exit("positive control failed, nothing written")

    out = {"networks": NETS, "scenes_per_network": 200,
           "records": hashes,
           "layers": {"nine_label_carrying": NINE, "tenth": TENTH, "ten": TEN, "front_end_eight": EIGHT, "front_end_spike_fed": SPIKE_FED},
           "rounding": {"half_way_cases": half_way_cases},
           "configurations": configs, "front_end": front_end, "scale_selection": scale_selection, "table4": t4, "table1c_dense_column": t1c,
           "positive_controls": results, "by_window": by_window}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print("\nwrote", os.path.relpath(OUT, REPO).replace(os.sep, "/"))


if __name__ == "__main__":
    main()
