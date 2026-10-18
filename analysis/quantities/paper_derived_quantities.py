# derived numbers from the eval artifacts, compared with paper_derived_quantities.json (--write rewrites it)
# a crossing only summarizes a row of the grid; the brackets live in rstar_shortfall_by_beta.py
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "plane"))

ART = "results/"
PHASE_A = ART + "beta_r_plane_A.json"
RHEOBASE = ART + "floor_and_repairs.json"
RECOVERED = ART + "spike_op_census_recovered.json"
ALL_LOCI = ART + "spike_op_census_all_loci.json"
TSUB = ART + "readout_window_sweep.json"
CENSUS = ART + "spike_op_census.json"
OUT = "analysis/quantities/paper_derived_quantities.json"

V_TH = 0.5
T_SUB = 6
LEVEL = 0.5  # strict-win fraction of a crossing
WORKING_GAIN_ARM = "A3_gain_0.8"
WILSON_Z = 1.959963984540054  # 95% wilson
T975_DF4 = 2.7764451051977987  # t(0.975, df=4), five seeds
LOOP = "sidecar."


def mean(v):
    return sum(v) / len(v)


def floor(beta, v_th=V_TH, t_sub=T_SUB):
    if beta >= 1.0:
        return v_th / t_sub
    return v_th * (1.0 - beta) / (1.0 - beta ** t_sub)


def wilson_lower(k, n, z=WILSON_Z):
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def t_interval(v, t=T975_DF4):
    if len(v) != 5:
        raise SystemExit("t quantile is for df 4, got %d values" % len(v))
    m = mean(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    h = t * sd / math.sqrt(len(v))
    return [m - h, m + h]


def seeds_of(per_seed):
    return sorted(per_seed, key=int)


def loop_sum(arm, table, field):
    return sum(v[field] for k, v in arm[table].items() if k.startswith(LOOP))


# phase grid
def load_points(grid):
    pts = []
    for a in grid.ARTS:
        for p in json.load(open(a)).get("points", []):
            n = p.get("n_total") or 0
            w = p.get("strict_wins_total") or 0
            pts.append({"beta": p["beta"], "ratio": p["ratio_nominal"], "verdict": p["verdict"],
                        "wins": w, "n": n, "frac": w / n if n else 0.0})
    grid.assert_unique_coordinates(pts)
    return pts


def crossing(row):
    row = sorted(row, key=lambda p: p["ratio"])
    up = [(a, b) for a, b in zip(row, row[1:]) if a["frac"] < LEVEL <= b["frac"]]
    down = [(a, b) for a, b in zip(row, row[1:]) if a["frac"] >= LEVEL > b["frac"]]
    if len(up) != 1 or down:
        raise SystemExit("beta=%r crosses %.2f up %d and down %d times, no single crossing"
                         % (row[0]["beta"], LEVEL, len(up), len(down)))
    a, b = up[0]
    x = a["ratio"] + (LEVEL - a["frac"]) * (b["ratio"] - a["ratio"]) / (b["frac"] - a["frac"])
    return a, b, x


def boundary(pts):
    rows = []
    for beta in sorted({p["beta"] for p in pts}):
        a, b, x = crossing([p for p in pts if p["beta"] == beta])
        f = floor(beta)
        rows.append({"beta": beta, "n_points_in_row": sum(1 for p in pts if p["beta"] == beta),
                     "below": {"ratio": a["ratio"], "strict_win_fraction": a["frac"], "verdict": a["verdict"]},
                     "above": {"ratio": b["ratio"], "strict_win_fraction": b["frac"], "verdict": b["verdict"]},
                     "crossing": x, "floor_at_control_threshold": f, "drive_at_crossing": x * f})
    cr = [r["crossing"] for r in rows]
    fl = [r["floor_at_control_threshold"] for r in rows]
    dr = [r["drive_at_crossing"] for r in rows]
    return {"level": LEVEL, "control_threshold": V_TH, "t_sub": T_SUB, "per_beta": rows,
            "crossing_min": min(cr), "crossing_max": max(cr), "crossing_max_over_min": max(cr) / min(cr),
            "floor_max_over_min": max(fl) / min(fl),
            "drive_at_crossing_max": max(dr), "drive_at_crossing_min": min(dr),
            "drive_at_crossing_max_over_min": max(dr) / min(dr)}


def plane_counts(pts):
    by = {}
    for p in pts:
        by[p["verdict"]] = by.get(p["verdict"], 0) + 1
    fails = [p for p in pts if p["verdict"] == "FAIL"]
    other = [p for p in pts if p["verdict"] not in ("PASS", "FAIL")]
    low = [p for p in pts if p["ratio"] <= 2.8]
    col1 = sorted((p for p in pts if p["ratio"] == 1.0), key=lambda p: p["beta"])
    return {"n_points": len(pts), "by_verdict": by,
            "failing_with_no_strict_win": sum(1 for p in fails if p["wins"] == 0),
            "failing_with_strict_wins": sorted(p["wins"] for p in fails if p["wins"] > 0),
            "neither_pass_nor_fail": [{"beta": p["beta"], "ratio": p["ratio"], "wins": p["wins"], "n": p["n"],
                                       "verdict": p["verdict"]} for p in other],
            "at_ratio_2p8_or_less": {"n_points": len(low), "max_strict_wins": max(p["wins"] for p in low)},
            "at_ratio_1": [{"beta": p["beta"], "wins": p["wins"], "n": p["n"]} for p in col1]}


# calibration, and the exchange at one population
def calibration():
    pa = json.load(open(RHEOBASE))["per_arm"]
    ctrl, a1 = pa["control_spk"], pa["A1_beta1"]
    cfg = ctrl["cfg"]
    lo, hi = cfg["vth"] * (1.0 - cfg["beta"]), cfg["vth"] * (2.0 - cfg["beta"])
    cen = json.load(open(CENSUS))
    seeds = seeds_of(cen["per_seed"])
    per_locus = {}
    for y in ("y0", "y1", "y2"):
        med = [cen["per_seed"][s]["warm_active_current_median"][y] for s in seeds]
        gain = [cen["per_seed"][s]["spike"][y]["current_gain"] for s in seeds]
        per_locus[y] = {"median_drive_per_seed": med, "gain_per_seed": gain, "gain_mean": mean(gain),
                        "target_over_median_per_seed": [cen["calibration"]["target_current"] / m for m in med]}
    return {"rheobase": lo, "floor": ctrl["floor"], "floor_with_leak_removed": a1["floor"],
            "floor_over_floor_with_leak_removed": ctrl["floor"] / a1["floor"],
            "graded_band_closed_form": [lo, hi], "graded_band_upper_over_lower": hi / lo,
            "graded_band_midpoint": (lo + hi) / 2.0,
            "graded_band_recorded_by_artifacts": cen["calibration"]["f_I_graded_band"],
            "target_current": cen["calibration"]["target_current"],
            "active_units_per_trial": ctrl["n_pre_positive_mean"],
            "active_units_below_floor_per_trial": ctrl["n_below_own_floor_mean"],
            "fraction_below_floor": ctrl["n_below_own_floor_mean"] / ctrl["n_pre_positive_mean"],
            "seeds": [int(s) for s in seeds], "per_locus": per_locus}


def exchange():
    d = json.load(open(CENSUS))["per_seed"]
    seeds = seeds_of(d)
    arms = {"rate": [d[s]["rate"]["outer_loop_steps_per_inference"] for s in seeds]}
    for y in ("y0", "y1", "y2"):
        arms[y] = [d[s]["spike"][y]["outer_loop_steps_per_inference"] for s in seeds]
    pooled = arms["rate"] + arms["y0"] + arms["y2"]
    return {"iterations_per_seed": arms, "iterations_mean": {k: mean(v) for k, v in arms.items()},
            "rate_y0_y2_min_over_seeds": min(pooled), "rate_y0_y2_max_over_seeds": max(pooled)}


def arm_means(per_seed, pick):
    seeds = seeds_of(per_seed)
    arms = [pick(per_seed[s]) for s in seeds]
    return {"seeds": [int(s) for s in seeds],
            "iterations_per_seed": [a["outer_loop_steps_per_inference"] for a in arms],
            "iterations": mean([a["outer_loop_steps_per_inference"] for a in arms]),
            "path_accuracy_per_seed": [a["path_accuracy"] for a in arms],
            "path_accuracy": mean([a["path_accuracy"] for a in arms]),
            "loop_spikes_per_inference": mean([loop_sum(a, "loci", "spikes_per_inference") for a in arms]),
            "loop_macs_per_inference": mean([loop_sum(a, "synapse_layers", "macs_dense_per_inference") for a in arms])}


def with_ratios(arm, rate):
    arm["iterations_over_rate"] = arm["iterations"] / rate["iterations"]
    arm["loop_macs_over_rate"] = arm["loop_macs_per_inference"] / rate["loop_macs_per_inference"]
    return arm


def carrier_cost():
    rec = json.load(open(RECOVERED))["per_seed"]
    al = json.load(open(ALL_LOCI))["per_seed"]
    rate = arm_means(rec, lambda s: s["rate"])
    rate_al = arm_means(al, lambda s: s["rate"])
    if rate["iterations_per_seed"] != rate_al["iterations_per_seed"]:
        raise SystemExit("rate arm differs between the two census records")
    one = {k: with_ratios(arm_means(rec, lambda s, k=k: s["recovered"][k]), rate)
           for k in ("A1_beta1", "A2_vth_0.2", "A3_gain_0.8")}
    three = {k: with_ratios(arm_means(al, lambda s, k=k: s["all_loci"][k]), rate)
             for k in ("base", "A1_beta1", "A2_vth_0.2", "A3_scaled")}
    g = al[seeds_of(al)[0]]["all_loci"]["A3_scaled"]
    factor = {k: g["current_gain_per_locus"][k] / g["control_gain_per_locus"][k] for k in ("y0", "y1", "y2")}
    return {"rate": rate, "y1_alone": one, "all_three_loci": three,
            "a3_scaled_gain_over_control_gain": factor}


# readout window
def readout_window():
    d = json.load(open(TSUB))["per_seed"]
    seeds = seeds_of(d)
    rate = [d[s]["rate"]["outer_loop_steps_per_inference"] for s in seeds]
    windows = [12, 8, 6, 4, 3, 2, 1]
    per_window = {}
    k_sum = n_sum = 0
    for t in windows:
        cells = [d[s]["tsub_sweep"]["T%d" % t] for s in seeds]
        it = [c["outer_loop_steps_per_inference"] for c in cells]
        per_window["T%d" % t] = {"iterations_per_seed": it, "iterations": mean(it),
                                 "path_accuracy_per_seed": [c["path_accuracy"] for c in cells],
                                 "floor": cells[0]["floor"],
                                 "spikes_all_loci_per_inference": mean([c["totals"]["spikes_all_loci_per_inference"]
                                                                        for c in cells])}
        k_sum += sum(int(round(c["path_accuracy"] * c["n_scored"])) for c in cells)
        n_sum += sum(c["n_scored"] for c in cells)
    longer = [v for t in windows if t > 1 for v in per_window["T%d" % t]["iterations_per_seed"]]
    t1 = per_window["T1"]["iterations_per_seed"]

    cal = json.load(open(PHASE_A))["calibration"]
    medians = sorted(set(cal["warm_y1_median_per_seed"].values()))
    if len(medians) != 1:
        raise SystemExit("median drive differs across seeds: %r" % (medians,))
    gain = json.load(open(RHEOBASE))["per_arm"][WORKING_GAIN_ARM]["cfg"]["gain"]
    f1 = floor(cal["cfg"]["beta"], cal["cfg"]["v_th"], 1)
    if f1 != per_window["T1"]["floor"]:
        raise SystemExit("T1 floor %r differs from the artifact's %r"
                         % (f1, per_window["T1"]["floor"]))
    return {"per_window": per_window,
            "conditions": len(windows) * len(seeds),
            "conditions_at_accuracy_1": sum(1 for t in windows for a in per_window["T%d" % t]["path_accuracy_per_seed"]
                                            if a == 1.0),
            "one_window_pooled": {"k": 1000, "n": 1000, "wilson_lower": wilson_lower(1000, 1000)},
            "all_windows_pooled": {"k": k_sum, "n": n_sum, "wilson_lower": wilson_lower(k_sum, n_sum)},
            "iterations_windows_above_1": {"min": min(longer), "max": max(longer)},
            "iterations_window_1": {"min": min(t1), "max": max(t1), "mean": mean(t1)},
            "rate_iterations": {"per_seed": rate, "mean": mean(rate)},
            "window_1_over_rate": mean(t1) / mean(rate),
            "seeds_with_window_1_below_rate": sum(1 for a, b in zip(t1, rate) if a < b),
            "one_step_window_at_unchanged_gain": {
                "working_gain_arm": WORKING_GAIN_ARM, "gain": gain,
                "median_drive_of_active_units": medians[0], "beta": cal["cfg"]["beta"],
                "floor_at_t_sub_1": f1, "ratio": gain * medians[0] / f1}}


def threshold_sweep():
    pa = json.load(open(RHEOBASE))["per_arm"]
    ref = pa["control_rate"]
    fields = ("cue_block_active_px_mean", "cue_ring_active_px_mean", "cue_ring_h_lat_abs_mean")
    out = {}
    for k in ("control_spk", "A3_gain_1", "A2_vth_0.3", "A2_vth_0.248", "A2_vth_0.24", "A2_vth_0.2", "A2_vth_0.15"):
        a = pa[k]
        row = {f + "_over_rate": a[f] / ref[f] for f in fields}
        row["frac_of_control_sub_floor_now_firing"] = a["frac_of_control_sub_floor_now_firing"]
        row["cue_ring_frac_trials_h_lat_all_zero"] = a["cue_ring_frac_trials_h_lat_all_zero"]
        out[k] = row
    return out


def derive():
    import rstar_shortfall_by_beta as grid
    pts = load_points(grid)
    return {
        "inputs": {"grid": list(grid.ARTS), "calibration": PHASE_A, "arms": RHEOBASE,
                    "exchange": CENSUS, "y1_alone": RECOVERED, "all_three_loci": ALL_LOCI,
                    "readout_window": TSUB},
        "boundary": boundary(pts),
        "plane_counts": plane_counts(pts),
        "calibration": calibration(),
        "exchange": exchange(),
        "carrier_cost": carrier_cost(),
        "readout_window": readout_window(),
        "threshold_sweep": threshold_sweep(),
    }


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + "/" + str(i))
    else:
        yield p, x


def report(doc):
    b = doc["boundary"]
    for r in b["per_beta"]:
        print("beta %-5s  %.4f (%.4f) -> %.4f (%.4f)   crossing %.4f   floor %.6f   drive %.4f"
              % (r["beta"], r["below"]["ratio"], r["below"]["strict_win_fraction"], r["above"]["ratio"],
                 r["above"]["strict_win_fraction"], r["crossing"], r["floor_at_control_threshold"],
                 r["drive_at_crossing"]))
    print("crossings %.4f to %.4f (x%.4f); floors x%.4f; drive at the crossing %.4f to %.4f (x%.4f)"
          % (b["crossing_min"], b["crossing_max"], b["crossing_max_over_min"], b["floor_max_over_min"],
             b["drive_at_crossing_max"], b["drive_at_crossing_min"], b["drive_at_crossing_max_over_min"]))
    c = doc["plane_counts"]
    print("plane: %d points %s; failing with no strict win %d, with wins %s; at ratio <= 2.8 "
          "%d points, most wins %d; at ratio 1: %s"
          % (c["n_points"], c["by_verdict"], c["failing_with_no_strict_win"], c["failing_with_strict_wins"],
             c["at_ratio_2p8_or_less"]["n_points"], c["at_ratio_2p8_or_less"]["max_strict_wins"],
             ["%s/%s" % (p["wins"], p["n"]) for p in c["at_ratio_1"]]))
    q = doc["calibration"]
    print("floor %.6f, x%.4f the floor with the leak removed (%.6f); closed-form band (%.3f, %.3f), "
          "recorded band %s; %.3f of %.3f active units below the floor (%.4f)"
          % (q["floor"], q["floor_over_floor_with_leak_removed"], q["floor_with_leak_removed"],
             q["graded_band_closed_form"][0], q["graded_band_closed_form"][1],
             q["graded_band_recorded_by_artifacts"], q["active_units_below_floor_per_trial"],
             q["active_units_per_trial"], q["fraction_below_floor"]))
    for y, v in q["per_locus"].items():
        print("  %s median drive per seed %s  gain per seed %s  mean gain %.6f"
              % (y, ["%.6f" % m for m in v["median_drive_per_seed"]], ["%.6f" % g for g in v["gain_per_seed"]],
                 v["gain_mean"]))
    x = doc["exchange"]
    print("iterations: %s; rate, y0 and y2 span %.3f to %.3f over seeds"
          % ({k: round(v, 3) for k, v in x["iterations_mean"].items()}, x["rate_y0_y2_min_over_seeds"],
             x["rate_y0_y2_max_over_seeds"]))
    k = doc["carrier_cost"]
    print("rate: %.3f iterations, loop operations %.1f" % (k["rate"]["iterations"], k["rate"]["loop_macs_per_inference"]))
    for group in ("y1_alone", "all_three_loci"):
        for name, a in k[group].items():
            print("  %-15s %-12s accuracy %.4f  iterations %.3f (x%.3f)  loop spikes %.1f  loop operations x%.3f"
                  % (group, name, a["path_accuracy"], a["iterations"], a["iterations_over_rate"],
                     a["loop_spikes_per_inference"], a["loop_macs_over_rate"]))
    print("  gain factor of the scaled gain repair: %s" % k["a3_scaled_gain_over_control_gain"])
    w = doc["readout_window"]
    print("readout window: %d of %d conditions at accuracy 1.0; wilson lower %.5f on %d of %d; "
          "iterations %.2f to %.2f above one step, %.2f to %.2f at one step (mean %.3f, x%.4f of rate %.3f, "
          "below it on %d seeds)"
          % (w["conditions_at_accuracy_1"], w["conditions"], w["one_window_pooled"]["wilson_lower"],
             w["one_window_pooled"]["k"], w["one_window_pooled"]["n"],
             w["iterations_windows_above_1"]["min"], w["iterations_windows_above_1"]["max"],
             w["iterations_window_1"]["min"], w["iterations_window_1"]["max"], w["iterations_window_1"]["mean"],
             w["window_1_over_rate"], w["rate_iterations"]["mean"], w["seeds_with_window_1_below_rate"]))
    o = w["one_step_window_at_unchanged_gain"]
    print("one-step window: gain %s x median %s / floor %s = ratio %.4f"
          % (o["gain"], o["median_drive_of_active_units"], o["floor_at_t_sub_1"], o["ratio"]))
    for name, a in doc["threshold_sweep"].items():
        print("  %-13s cued block %.4f  ring %.4f  lateral drive %.4f  sub-floor firing %.6f  ring drive zero %.3f"
              % (name, a["cue_block_active_px_mean_over_rate"], a["cue_ring_active_px_mean_over_rate"],
                 a["cue_ring_h_lat_abs_mean_over_rate"], a["frac_of_control_sub_floor_now_firing"],
                 a["cue_ring_frac_trials_h_lat_all_zero"]))


def same(a, b, rel=1e-12):
    # floats within rel: the last digit of a sum varies with the python version
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= rel * max(1.0, abs(a), abs(b))
    return a == b


def main():
    os.chdir(ROOT)
    for p in (PHASE_A, RHEOBASE, CENSUS, RECOVERED, ALL_LOCI, TSUB):
        if not os.path.exists(p):
            print("missing input: %s" % p)
            return 2
    doc = derive()
    report(doc)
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
