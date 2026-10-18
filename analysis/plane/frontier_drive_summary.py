# per-arm summary of the frontier_drive jobs. refuses an arm whose repro gate failed
import argparse
import json
import sys

T_SUB = 6


def spikes(i, beta, vth=0.5, t=T_SUB):
    u, s, k = 0.0, 0, 0
    for _ in range(t):
        u = beta * u + i - s * vth
        s = 1 if u > vth else 0
        k += s
    return k


# r_k = I_k / I_min from the unit's update, not measured
def r_k_table(beta, vth=0.5, t=T_SUB):
    i_min = vth / t if beta >= 1.0 else vth * (1.0 - beta) / (1.0 - beta ** t)
    out = {}
    for kk in range(1, t + 1):
        lo, hi = 0.0, 4.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if spikes(mid, beta, vth, t) >= kk:
                hi = mid
            else:
                lo = mid
        out["r_%d" % kk] = hi / i_min
    return out


def q(b, field, key="q50", over="quantiles"):
    qq = (b.get(over) or {}).get(field)
    return None if qq is None else qq.get(key)


def core(b):
    if not b or not b.get("n_units"):
        return {"n_units": 0}
    return {
        "n_units": b["n_units"], "n_trials": b["n_trials"],
        "frac_of_cal_drive_q10": q(b, "frac_of_cal_drive", "q10"),
        "frac_of_cal_drive_q50": q(b, "frac_of_cal_drive"),
        "frac_of_cal_drive_q90": q(b, "frac_of_cal_drive", "q90"),
        "ratio_to_floor_q50": q(b, "ratio_to_floor"),
        "frac_of_step_median_active_q50": q(b, "frac_of_step_median_active"),
        # I > 0 units only; a mostly undriven block has all-units median 0
        "frac_of_cal_drive_q50_positive_drive": q(b, "frac_of_cal_drive", over="quantiles_positive_drive"),
        "ratio_to_floor_q50_positive_drive": q(b, "ratio_to_floor", over="quantiles_positive_drive"),
        "frac_zero_drive": b["frac_zero_drive"],
        "frac_below_floor": b["frac_below_floor"],
        "k_frac": b["k_frac"],
        "advanced_rate": b["advanced_rate"],
        "frac_fire_not_advanced": b["frac_fire_not_advanced"],
        "frac_above_floor_not_advanced": b["frac_above_floor_not_advanced"],
    }


def chain(b, t_sub=T_SUB):
    if not b or not b.get("n_units"):
        return None
    bk = b["by_k"]
    def grp(ks):
        nwn = sum(bk[str(k)].get("n_with_next", 0) for k in ks)
        nna = sum(bk[str(k)].get("n_not_advanced", 0) for k in ks)
        return {"n_with_next": nwn, "n_not_advanced": nna,
                "advanced_rate": (nwn - nna) / nwn if nwn else None}
    stalled_total = sum(bk[str(k)].get("n_not_advanced", 0) for k in range(t_sub + 1))
    stalled_ge1 = sum(bk[str(k)].get("n_not_advanced", 0) for k in range(1, t_sub + 1))
    stalled_ge2 = sum(bk[str(k)].get("n_not_advanced", 0) for k in range(2, t_sub + 1))
    return {
        "k0": grp([0]), "k1": grp([1]), "k_ge_2": grp(range(2, t_sub + 1)),
        "next_hop_lateral_median_by_k": {k: bk[k].get("next_hop_lateral_median") for k in bk},
        "own_share_to_next_hop_median_by_k": {k: bk[k].get("own_share_to_next_hop_median") for k in bk},
        "next_hop_ratio_to_floor_max_median_by_k": {k: bk[k].get("next_hop_ratio_to_floor_max_median")
                                                    for k in bk},
        "n_stalled": stalled_total,
        "frac_stalled_at_k_ge_2": (stalled_ge2 / stalled_total) if stalled_total else None,
        # k >= 1 in the denominator
        "n_stalled_fired": stalled_ge1,
        "frac_of_fired_stalled_at_k_ge_2": (stalled_ge2 / stalled_ge1) if stalled_ge1 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    arms = {}
    for p in a.jobs:
        doc = json.load(open(p))
        if doc.get("reproduction_gate", {}).get("pass") is not True or doc.get("complete") is not True:
            print("refused %s: repro gate %r complete %r"
                  % (p, doc.get("reproduction_gate", {}).get("pass"), doc.get("complete")))
            return 1
        for lab, arm in doc["arms"].items():
            if lab in arms:
                print("refused: %s in two job files" % lab)
                return 1
            arms[lab] = arm

    rows = []
    for lab, arm in arms.items():
        pt = arm["point"]
        fn, fr = arm["frontier"]["F_new"], arm["frontier"]["F_ring"]
        fn_reg = fn.get("stall_step_by_region") or {}
        rows.append({
            "label": lab, "beta": pt["beta"], "ratio_nominal": pt["ratio_nominal"],
            "plane_verdict": pt["plane_verdict"], "plane_strict_wins_total": pt["plane_strict_wins_total"],
            "n_trials": arm["n_trials"], "n_trials_with_f_new": arm["n_trials_with_f_new"],
            "stall_step_quantiles": arm["stall_step_quantiles"],
            "outer_steps_quantiles": arm["outer_steps_quantiles"],
            "f_new_stall": core(fn["stall_step"]),
            "f_new_stall_per_seed_frac_of_cal_drive_q50":
                {sd: q(r["f_new_stall_step"], "frac_of_cal_drive") for sd, r in arm["per_seed"].items()},
            "f_new_stall_chain": chain(fn["stall_step"]),
            "f_new_stall_by_outcome": {o: core(b) for o, b in fn["stall_step_by_outcome"].items()},
            "f_new_stall_n_units_by_region": {rg: b.get("n_units", 0) for rg, b in fn_reg.items()},
            "f_new_stall_target_path": core(fn_reg.get("target_path")),
            "f_new_stall_target_path_chain": chain(fn_reg.get("target_path")),
            "n_trials_with_f_new_target_path": arm.get("n_trials_with_f_new_target_path"),
            "stall_step_target_path_quantiles": arm.get("stall_step_target_path_quantiles"),
            "f_new_target_path_stall": core(fn.get("target_path_stall_step")),
            "f_new_target_path_stall_chain": chain(fn.get("target_path_stall_step")),
            "f_new_all_steps": core(fn["all_steps"]),
            "f_new_all_steps_chain": chain(fn["all_steps"]),
            "f_ring_stall": core(fr["stall_step"]),
            "f_ring_all_steps": core(fr["all_steps"]),
            "f_ring_all_steps_chain": chain(fr["all_steps"]),
            "derived_r_k": r_k_table(pt["beta"]),
            "seconds_total": arm["seconds_total"], "plane_seconds_total": arm["plane_seconds_total"],
        })
    rows.sort(key=lambda r: (r["beta"], r["ratio_nominal"]))

    def across(verdict, block="f_new_stall", field="frac_of_cal_drive_q50"):
        vals = [(r["beta"], r[block].get(field)) for r in rows
                if r["plane_verdict"] == verdict and r["label"] != "C_gain0.306952"]
        # a median of exactly 0 stays and nulls the ratio
        xs = [v for _, v in vals if v is not None]
        return {"by_beta": vals, "n_missing": sum(1 for _, v in vals if v is None),
                "max_over_min": (max(xs) / min(xs)) if xs and min(xs) > 0 else None}

    def premise_a(block, field):
        return {"FAIL": across("FAIL", block, field), "PASS": across("PASS", block, field)}

    summary = {
        "references_from_the_derivation": {"q_two_spike": 0.2966, "q_four_spike": 0.5778},
        "premise_A_f_new_stall_frac_of_cal_drive_q50": premise_a("f_new_stall", "frac_of_cal_drive_q50"),
        "premise_A_f_new_stall_frac_of_cal_drive_q50_positive_drive":
            premise_a("f_new_stall", "frac_of_cal_drive_q50_positive_drive"),
        "premise_A_f_new_target_path_stall_frac_of_cal_drive_q50":
            premise_a("f_new_target_path_stall", "frac_of_cal_drive_q50"),
        "premise_A_f_new_target_path_stall_frac_of_cal_drive_q50_positive_drive":
            premise_a("f_new_target_path_stall", "frac_of_cal_drive_q50_positive_drive"),
        "arms": rows,
        "seconds_total": round(sum(r["seconds_total"] for r in rows), 2),
        "plane_seconds_total": round(sum(r["plane_seconds_total"] for r in rows), 2),
    }
    with open(a.out, "w") as fh:
        json.dump(summary, fh, indent=1)

    hdr = ("label", "beta", "r", "plane", "F_new@stall n", "frac_cal q50", "ratio q50", "k=1",
           "k>=2", "adv", "fire_not_adv", "stalled k>=2", "adv|k1", "adv|k>=2", "r_2")
    print("%-18s %5s %5s %13s %13s %12s %9s %6s %6s %6s %12s %12s %7s %8s %6s" % hdr)
    f = lambda v, d=3: "-" if v is None else ("%.*f" % (d, v))
    for r in rows:
        c, ch = r["f_new_stall"], r["f_new_stall_chain"] or {}
        kf = c.get("k_frac") or []
        print("%-18s %5.2f %5.2f %13s %13s %12s %9s %6s %6s %6s %12s %12s %7s %8s %6s" % (
            r["label"], r["beta"], r["ratio_nominal"],
            "%s %s" % (r["plane_verdict"], r["plane_strict_wins_total"]),
            c.get("n_units", 0), f(c.get("frac_of_cal_drive_q50"), 4), f(c.get("ratio_to_floor_q50")),
            f(kf[1] if len(kf) > 1 else None), f(sum(kf[2:]) if kf else None), f(c.get("advanced_rate")),
            f(c.get("frac_fire_not_advanced")), f(ch.get("frac_stalled_at_k_ge_2")),
            f((ch.get("k1") or {}).get("advanced_rate")), f((ch.get("k_ge_2") or {}).get("advanced_rate")),
            f(r["derived_r_k"]["r_2"])))
    print("premise A, F_new@stall frac_cal q50 max/min over beta: FAIL %s PASS %s"
          % (f(summary["premise_A_f_new_stall_frac_of_cal_drive_q50"]["FAIL"]["max_over_min"]),
             f(summary["premise_A_f_new_stall_frac_of_cal_drive_q50"]["PASS"]["max_over_min"])))
    tp = summary["premise_A_f_new_target_path_stall_frac_of_cal_drive_q50_positive_drive"]
    print("premise A, target path at its own stall, I > 0 only: FAIL %s PASS %s"
          % (f(tp["FAIL"]["max_over_min"]), f(tp["PASS"]["max_over_min"])))
    print("seconds %s (plane %s)" % (summary["seconds_total"], summary["plane_seconds_total"]))
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
