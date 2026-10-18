"""readings R1-R6 from the perstep jobs. a point needs >= 30 units, pooled and in 2 of 3 seeds;
if PC4, PC6 or repro fails, or a bracket row is missing, every call goes to open."""
import argparse
import json
import math
import sys

MIN_N = 30
PC4_ATTR_MIN = 0.9
K_MAX = 6
SEEDS = ("0", "1", "2")
CONTROL = "C_gain0.306952"
# rho, b, lambda, eps in floor units; bn (pairs) in pre units


def frac(num, den):
    return (num / den) if den else None


def tv(p, q):
    sp, sq = sum(p), sum(q)
    if not sp or not sq:
        return None
    return 0.5 * sum(abs(a / sp - b / sq) for a, b in zip(p, q))


def ge(x, bar):
    return x is not None and x >= bar


def le(x, bar):
    return x is not None and x <= bar


def point_verdict(pooled, seeds, sup, con):
    # pooled and >= 2 seeds, each with n >= MIN_N
    if pooled["n"] < MIN_N:
        return "not_read"
    rs = [s for s in seeds if s is not None and s["n"] >= MIN_N]
    c = con is not None and con(pooled) and sum(1 for s in rs if con(s)) >= 2
    u = sup is not None and sup(pooled) and sum(1 for s in rs if sup(s)) >= 2
    if c:
        return "contradicted"
    if u:
        return "supported"
    return "open"


def overall(verdicts, contra_at=None, support_at=None, support_rule="all_but_one"):
    # default: supported at all but one read point and none contradicted
    read = [v for v in verdicts.values() if v != "not_read"]
    nc = sum(1 for v in read if v == "contradicted")
    ns = sum(1 for v in read if v == "supported")
    out = {"n_read": len(read), "n_supported": ns, "n_contradicted": nc}
    if contra_at is not None and nc >= contra_at:
        out["verdict"] = "contradicted"
    elif support_at is not None:
        out["verdict"] = "supported" if ns >= support_at else "open"
    elif read and ns >= len(read) - 1 and nc == 0:
        out["verdict"] = "supported"
    else:
        out["verdict"] = "open"
    return out


# per-arm stats
def trials_of(arm, seed=None):
    tr = arm["trials"]
    n = len(tr["seed"])
    rows = [{k: tr[k][i] for k in tr} for i in range(n)]
    return [r for r in rows if seed is None or str(r["seed"]) == seed]


def settled_tip_stats(rows):
    # R1: stalled, tip at the halt, not core-only
    st = [r for r in rows if r["stalled"]]
    core = [r for r in st if r["has_tip_H"] and r["core_only_H"]]
    notip = [r for r in st if not r["has_tip_H"]]
    u = [r for r in st if r["has_tip_H"] and not r["core_only_H"]]
    h = [0] * (K_MAX + 1)
    for r in u:
        h[max(0, min(K_MAX, r["s_H"]))] += 1
    n = len(u)
    nsh = [0] * 5
    qh = [0] * 25
    kch = [0, 0, 0, 0]
    for r in u:
        nsh[max(0, min(4, r["lead_ns"]))] += 1
        qh[max(0, min(24, r["lead_Q"]))] += 1
        kch[min(3, r["n_sender_k_changes_W"])] += 1
    return {"n": n, "n_stalled": len(st), "n_core_only_excluded": len(core), "n_no_tip_at_halt": len(notip),
            "s_H_hist_0_to_6": h,
            "pi_1": frac(h[1], n), "pi_ge2": frac(sum(h[2:]), n), "pi_le3": frac(sum(h[1:4]), n),
            "pi_ge4": frac(sum(h[4:]), n), "lead_n_s_hist_0_to_4": nsh, "lead_Q_hist_0_to_24": qh,
            "iterations_in_W_with_a_tip_sender_k_change_hist_0_1_2_ge3": kch}


def advance_stats(block):
    # R2, one advance_events block
    h = block["s_pre_hist"]
    nd = sum(h[1:])
    return {"n": nd, "n_unit_adv": block["n_unit_adv"], "n_no_tip": block["no_tip"],
            "n_core_only_excluded": block["core_only"], "n_beyond_core": block["beyond_core"],
            "n_unattributed_no_firing_tip_receiver": h[0], "s_pre_hist_0_to_6": h,
            "pi1_1": frac(h[1], nd), "pi1_ge2": frac(sum(h[2:]), nd), "pi1_le3": frac(sum(h[1:4]), nd),
            "pi1_ge4": frac(sum(h[4:]), nd), "firing_lead_n_s_hist_0_to_4": block["fl_ns_hist"],
            "firing_lead_Q_hist_0_to_24": block["fl_Q_hist"],
            "firing_lead_baseline_class_hist": dict(zip(("L_short", "b_negative", "b_positive", "vip_saturated"),
                                                        block["fl_bclass_hist"]))}


def receiver_class(r):
    # lead receiver's b and lambda, in floor units
    if r["lead_vipsat"]:
        return "vip_saturated"
    b, eps, lam = r["lead_b"], r["lead_eps"], r["lead_lam"]
    if b is None or eps is None or lam is None:
        return "undefined"
    if abs(b) < eps:
        return "L_short"
    if b <= -eps:
        return "B_short" if lam > 1.0 else "mixed"
    return "B_positive"


def stop_receiver_stats(rows):
    # R3: stalled, tip at the halt, core-only included
    u = [r for r in rows if r["stalled"] and r["has_tip_H"]]
    n = len(u)
    cls = {"L_short": 0, "B_short": 0, "mixed": 0, "B_positive": 0, "vip_saturated": 0, "undefined": 0}
    neg = {"b_F_only": 0, "b_A_only": 0, "both": 0, "neither": 0}
    q_eq_ns = nn = 0
    rhos = []
    for r in u:
        c = receiver_class(r)
        cls[c] += 1
        if c in ("B_short", "mixed"):
            fn, an = (r["lead_bF"] or 0.0) < 0, (r["lead_bA"] or 0.0) < 0
            neg["both" if fn and an else "b_F_only" if fn else "b_A_only" if an else "neither"] += 1
        q_eq_ns += int(r["lead_Q"] == r["lead_ns"])
        nn += int(c == "L_short" and r["lead_ns"] == 1 and r["s_H"] >= 2)
        if r["lead_rho"] is not None:
            rhos.append(r["lead_rho"])
    rhos.sort()

    def q(p):
        return rhos[min(len(rhos) - 1, int(p * (len(rhos) - 1) + 0.5))] if rhos else None
    return {"n": n, "n_core_only_included": sum(1 for r in u if r["core_only_H"]), "classes": cls,
            "frac": {k: frac(v, n) for k, v in cls.items()},
            "frac_B_short_plus_mixed": frac(cls["B_short"] + cls["mixed"], n),
            "negative_part_within_B_short_and_mixed": neg, "frac_Q_equals_n_s": frac(q_eq_ns, n),
            "frac_L_short_n_s_1_s_H_ge2": frac(nn, n),
            "rho_H_q10_q50_q90": [q(0.1), q(0.5), q(0.9)]}


def arm_stats(arm):
    v = arm["point"]["plane_verdict"]
    rows = trials_of(arm)
    out = {"label": arm["point"]["label"], "beta": arm["point"]["beta"], "r": arm["point"]["ratio_nominal"],
           "plane_verdict": v, "n_trials": len(rows),
           "n_stalled": sum(r["stalled"] for r in rows), "n_reached_end": sum(r["reached_end"] for r in rows),
           "n_strict_wins": sum(1 for r in rows if r["outcome"] == 2),
           "seconds_total": arm["seconds_total"], "plane_seconds_total": arm["plane_seconds_total"]}
    if v in ("FAIL", "INDETERMINATE"):
        out["R1_settled_tip"] = {"pooled": settled_tip_stats(rows),
                                 "per_seed": {s: settled_tip_stats(trials_of(arm, s)) for s in SEEDS}}
        out["R3_stop_receiver"] = {"pooled": stop_receiver_stats(rows),
                                   "per_seed": {s: stop_receiver_stats(trials_of(arm, s)) for s in SEEDS}}
    if v in ("PASS", "INDETERMINATE"):
        ae = arm["counts"]["advance_events"]
        out["R2_advance_senders"] = {
            "pooled": advance_stats(ae["pooled"]["all"]),
            "per_seed": {s: advance_stats(ae["per_seed"][s]["all"]) for s in SEEDS if s in ae["per_seed"]},
            "reached_end_trials": advance_stats(ae["pooled"]["reached_end"]),
            "first_spike_every_carrier": arm["counts"]["first_spike"]["pooled"]}
    pc = {}
    tr = rows
    if v == "PASS":
        wins = [r for r in tr if r["outcome"] == 2]
        pc["PC4_i_reached_end_among_wins"] = frac(sum(r["reached_end"] for r in wins), len(wins))
        pc["PC4_ii_silent_then_fire_ge3_among_wins"] = frac(sum(1 for r in wins if r["n_silent_then_fire_d2"] >= 3),
                                                            len(wins))
        aa = arm["counts"]["advance_events"]["pooled"]["all"]
        pc["PC4_iii_advances_attributed"] = frac(aa["beyond_core"] - aa["s_pre_hist"][0], aa["beyond_core"])
        pc["PC4_n_wins"] = len(wins)
        pc["PC4_pass"] = bool(len(wins) >= MIN_N and ge(pc["PC4_i_reached_end_among_wins"], 0.95)
                              and ge(pc["PC4_ii_silent_then_fire_ge3_among_wins"], 0.95)
                              and ge(pc["PC4_iii_advances_attributed"], PC4_ATTR_MIN))
    car = arm["carrier"]
    pc["PC5_frac_active_band_units_m_lt_threshold"] = frac(car["n_active_B_T_units_any_t_m_lt_threshold"],
                                                           car["n_active_B_T_units_any_t"])
    pc["PC5_frac_trials_connected"] = frac(car["n_trials_connected"], car["n_trials"])
    if arm["point"]["label"] == CONTROL:
        pc["PC6_frac_trials_max_D_le_1"] = frac(sum(1 for r in tr if r["max_D"] <= 1), len(tr))
    out["positive_controls"] = pc
    return out


# rows (beta)
def tip_table(blocks):
    by_s = [[0, 0] for _ in range(K_MAX + 1)]
    by_ns = [[[0, 0] for _ in range(K_MAX + 1)] for _ in range(3)]
    by_q = [[0, 0] for _ in range(25)]
    strict = [[0, 0] for _ in range(K_MAX + 1)]
    have_strict = all("by_s_tip_ahead_state_new" in b for b in blocks)
    n = n_behind = n_repeat = 0
    for b in blocks:
        n += b["n_pairs"]
        n_behind += b.get("n_pairs_tip_behind_front", 0)
        n_repeat += b.get("n_pairs_sender_state_repeated", 0)
        for s in range(K_MAX + 1):
            for a in (0, 1):
                by_s[s][a] += b["by_s"][s][a]
                if have_strict:
                    strict[s][a] += b["by_s_tip_ahead_state_new"][s][a]
                for j in range(3):
                    by_ns[j][s][a] += b["by_lead_ns"][j][s][a]
        for qv in range(25):
            for a in (0, 1):
                by_q[qv][a] += b["by_lead_Q"][qv][a]
    return {"n": n, "by_s": by_s, "by_ns": by_ns, "by_Q": by_q,
            "by_s_strict": strict if have_strict else None, "n_behind": n_behind, "n_repeat": n_repeat}


def a_of(cell):
    n = cell[0] + cell[1]
    return {"n": n, "a": frac(cell[1], n), "read": n >= MIN_N}


def s_half_bounds(by_s):
    # s_half = first s with a(s) >= 0.5, 7 if none; cells under MIN_N count as unknown
    ub = 7
    for s in range(1, K_MAX + 1):
        c = a_of(by_s[s])
        if c["read"] and c["a"] >= 0.5:
            ub = s
            break
    lb = ub
    for s in range(1, ub):
        if not a_of(by_s[s])["read"]:
            lb = s
            break
    return lb, ub


def s_half_of(by_s):
    lb, ub = s_half_bounds(by_s)
    return ub if lb == ub else None


def conditional_advance(tb):
    a = {str(s): a_of(tb["by_s"][s]) for s in range(1, K_MAX + 1)}
    le3 = [tb["by_s"][s][0] + tb["by_s"][s][1] for s in (1, 2, 3)]
    n3 = sum(le3)
    adv3 = sum(tb["by_s"][s][1] for s in (1, 2, 3))
    ns_tot = [sum(sum(x) for x in tb["by_ns"][j]) for j in range(3)]
    modal = (ns_tot.index(max(ns_tot)) + 1) if any(ns_tot) else None
    lb, ub = s_half_bounds(tb["by_s"])
    out_strict = None
    if tb.get("by_s_strict") is not None:
        out_strict = {"a_by_s": {str(s): a_of(tb["by_s_strict"][s]) for s in range(1, K_MAX + 1)},
                      "s_half": s_half_of(tb["by_s_strict"])}
    return {"n": tb["n"], "a_by_s": a, "a_le3": {"n": n3, "a": frac(adv3, n3), "read": n3 >= MIN_N},
            "s_half": ub if lb == ub else None, "s_half_lb": lb, "s_half_ub": ub,
            "tip_ahead_state_new_check": out_strict,
            "n_pairs_tip_behind_front": tb.get("n_behind"), "n_pairs_sender_state_repeated": tb.get("n_repeat"),
            "a_by_s_and_lead_n_s": {lab: {str(s): a_of(tb["by_ns"][j][s]) for s in range(1, K_MAX + 1)}
                                    for j, lab in enumerate(("1", "2", "ge3"))},
            "lead_n_s_counts_1_2_ge3": ns_tot, "modal_lead_n_s": modal,
            "a_by_q_identity_check": {str(qv): a_of(tb["by_Q"][qv]) for qv in range(25)}}


def arithmetic_s(points, kernel_arms, m, n_s):
    # ceil(Q*/n_s) per (r, arm weight), Q* the least Q with Q r g w m / (6 I_cal) > 1
    vals = set()
    for p in points:
        for w in kernel_arms:
            delta = p["ratio_nominal"] * p["gain"] * w * m / (6.0 * p["calibration_drive_at_this_gain"])
            qstar = int(math.floor(1.0 / delta)) + 1
            s = int(math.ceil(qstar / float(n_s)))
            vals.add(s if s <= K_MAX else 7)
    return sorted(vals)


def pair_classes(cols, eps_raw, r_f, r_p, seed=None):
    n = len(cols["seed"])
    keep = [i for i in range(n) if cols["P_reached_end"][i] and (seed is None or str(cols["seed"][i]) == seed)]
    c = {"K12": 0, "K34": 0, "N_plus": 0, "B_plus": 0, "R": 0, "N_union": 0, "never": 0,
         "first_spike_at_t0": 0, "other": 0, "R_check_rhoF_scaled_gt_1": 0}
    excl = {"K12": 0, "K34": 0, "N_plus": 0, "B_plus": 0, "R": 0, "other": 0, "never": 0}
    for i in keep:
        g = {k: cols[k][i] for k in cols}
        if not g["P_in_table"] or g["P_t_first"] < 0:
            c["never"] += 1
            excl["never"] += 1
            continue
        if g["P_t_first"] == 0 or g["P_s"] < 0:
            c["first_spike_at_t0"] += 1
            c["other"] += 1
            excl["other"] += 1
            continue
        db = (g["P_bn"] - g["F_bn"]) if (g["P_bn"] is not None and g["F_bn"] is not None) else None
        k12 = g["F_s"] == 1 and g["P_s"] >= 2 and g["P_ns"] <= g["F_ns"]
        k34 = g["F_s"] <= 3 and g["P_s"] >= 4 and g["P_ns"] <= g["F_ns"]
        nplus = g["P_ns"] > g["F_ns"] and g["P_s"] <= g["F_s"]
        bplus = db is not None and g["P_Q"] <= g["F_Q"] and db >= 2 * eps_raw
        rr = db is not None and g["P_Q"] == g["F_Q"] and g["P_ns"] == g["F_ns"] and abs(db) < eps_raw
        c["K12"] += k12
        c["K34"] += k34
        c["N_plus"] += nplus
        c["B_plus"] += bplus
        c["R"] += rr
        c["N_union"] += int(nplus or bplus or rr)
        if rr and g["F_rho"] is not None and g["F_rho"] * r_p / r_f > 1.0:
            c["R_check_rhoF_scaled_gt_1"] += 1
        key = "K12" if k12 else "K34" if k34 else "N_plus" if nplus else "B_plus" if bplus else "R" if rr else "other"
        excl[key] += 1
        if key == "other":
            c["other"] += 1
    nk = len(keep)
    return {"n": nk, "counts_indicator": c, "counts_exclusive_in_order_K12_K34_Nplus_Bplus_R": excl,
            "frac": {k: frac(c[k], nk) for k in ("K12", "K34", "N_plus", "B_plus", "R", "N_union", "never")}}


# readings
def build(jobs):
    arms = {}
    pairs = {}
    for d in jobs:
        for lab, arm in d["arms"].items():
            if lab in arms:
                raise SystemExit("label %s appears in two job files" % lab)
            arms[lab] = arm
        for key, pr in d.get("pairs", {}).items():
            pairs[key] = pr
    rows = {}
    for lab, arm in arms.items():
        if lab == CONTROL:
            continue
        p = arm["point"]
        rows.setdefault(p["beta"], {})[p["plane_verdict"]] = lab
    stats = {lab: arm_stats(arm) for lab, arm in arms.items()}
    fail_pts = {b: r["FAIL"] for b, r in rows.items() if "FAIL" in r}
    pass_pts = {b: r["PASS"] for b, r in rows.items() if "PASS" in r}
    indet = [r["INDETERMINATE"] for r in rows.values() if "INDETERMINATE" in r]

    readings = {}

    # R1: s_H = max spike count of the tip senders at the halt, stalled trials, core-only tips out
    def r1(lab):
        s = stats[lab]["R1_settled_tip"]
        return s["pooled"], [s["per_seed"].get(x) for x in SEEDS]
    blk = {}
    for acc, sup, con, bar, cat in (
            ("T2", lambda d: ge(d["pi_1"], 0.8), lambda d: ge(d["pi_ge2"], 0.5),
             "supported pi_1 >= 0.8; contradicted pi_ge2 >= 0.5; outright if contradicted at >= 5 of 9", 5),
            ("T4", lambda d: ge(d["pi_le3"], 0.8), lambda d: ge(d["pi_ge4"], 0.5),
             "supported pi_le3 >= 0.8; contradicted pi_ge4 >= 0.5; outright if contradicted at >= 5 of 9", 5)):
        vals, ver = {}, {}
        for b, lab in sorted(fail_pts.items()):
            po, se = r1(lab)
            ver[lab] = point_verdict(po, se, sup, con)
            vals[lab] = {"beta": b, "n": po["n"], "pi_1": po["pi_1"], "pi_ge2": po["pi_ge2"], "pi_le3": po["pi_le3"],
                         "pi_ge4": po["pi_ge4"], "per_seed": {x: (se[i] or {}).get("pi_1" if acc == "T2" else "pi_le3")
                                                               for i, x in enumerate(SEEDS)},
                         "verdict": ver[lab]}
        o = overall(ver, contra_at=cat)
        blk[acc] = {"values": vals, **o}
    # R1, N: s_H at F against s_pre at P, same row
    vals, ver = {}, {}
    for b in sorted(fail_pts):
        if b not in pass_pts:
            continue
        fs = stats[fail_pts[b]]["R1_settled_tip"]
        ps = stats[pass_pts[b]]["R2_advance_senders"]

        def mk(f, p):
            if f is None or p is None:
                return None
            t = tv(f["s_H_hist_0_to_6"][1:], p["s_pre_hist_0_to_6"][1:])
            return {"n": min(f["n"], p["n"]), "tv": t, "cap": ge(f["pi_1"], 0.8) or ge(f["pi_le3"], 0.8)}
        po = mk(fs["pooled"], ps["pooled"])
        se = [mk(fs["per_seed"].get(x), ps["per_seed"].get(x)) for x in SEEDS]
        v = point_verdict(po, se, lambda d: le(d["tv"], 0.2), lambda d: ge(d["tv"], 0.5) and d["cap"])
        ver[str(b)] = v
        vals[str(b)] = dict(po, per_seed_tv={x: (se[i] or {}).get("tv") for i, x in enumerate(SEEDS)}, verdict=v)
    blk["N"] = {"values": vals, **overall(ver, contra_at=5, support_at=5)}
    readings["R1"] = blk

    # R2: s_pre = max spike count at t-1 of the senders of the tip receivers firing at t, advances beyond the core
    blk = {}
    for acc, sup, con, bar, cat in (
            ("T2", lambda d: ge(d["pi1_ge2"], 0.8), lambda d: ge(d["pi1_1"], 0.25),
             "supported pi'_ge2 >= 0.8; contradicted pi'_1 >= 0.25; outright if contradicted at >= 3 of 9", 3),
            ("T4", lambda d: ge(d["pi1_ge4"], 0.8), lambda d: ge(d["pi1_le3"], 0.5),
             "supported pi'_ge4 >= 0.8; contradicted pi'_le3 >= 0.5; outright if contradicted at >= 5 of 9", 5)):
        vals, ver = {}, {}
        for b, lab in sorted(pass_pts.items()):
            s = stats[lab]["R2_advance_senders"]
            po, se = s["pooled"], [s["per_seed"].get(x) for x in SEEDS]
            ver[lab] = point_verdict(po, se, sup, con)
            vals[lab] = {"beta": b, "n": po["n"], "pi1_1": po["pi1_1"], "pi1_ge2": po["pi1_ge2"],
                         "pi1_le3": po["pi1_le3"], "pi1_ge4": po["pi1_ge4"],
                         "n_unattributed": po["n_unattributed_no_firing_tip_receiver"], "verdict": ver[lab]}
        blk[acc] = {"values": vals, **overall(ver, contra_at=cat)}
    # no bar for R2 N, read with R4
    blk["N"] = {"values": {}, "verdict": "open", "n_read": 0, "n_supported": 0, "n_contradicted": 0}
    readings["R2"] = blk

    # R3: class of the lead tip receiver at the halt, stalled trials, core-only included
    blk = {}
    specs = (
        ("T2", lambda d: ge(d["L_short"], 0.8) and ge(d["q_eq_ns"], 0.8), lambda d: ge(d["B_short"], 0.5),
         "L-short >= .8 and Q=n_s >= .8 / B-short >= .5, 5 of 9", 5, None),
        ("T4", lambda d: ge(d["L_short"], 0.8), lambda d: ge(d["B_short"], 0.5),
         "supported L-short >= 0.8; contradicted B-short >= 0.5; outright if B-short >= 0.5 at >= 5 of 9", 5, None),
        ("N_b", lambda d: ge(d["B_mixed"], 0.5), lambda d: ge(d["L_short"], 0.8),
         "B+mixed >= .5 / L-short >= .8 per point, supported at 5 of 9", None, 5),
        ("N_n", lambda d: ge(d["nn"], 0.5), None,
         "supported (L-short and n_s = 1 and s_H >= 2) >= 0.5; no contradiction bar", None, None))

    def r3d(s):
        if s is None:
            return None
        return {"n": s["n"], "L_short": s["frac"]["L_short"], "B_short": s["frac"]["B_short"],
                "B_mixed": s["frac_B_short_plus_mixed"], "q_eq_ns": s["frac_Q_equals_n_s"],
                "nn": s["frac_L_short_n_s_1_s_H_ge2"]}
    for acc, sup, con, bar, cat, sat in specs:
        vals, ver = {}, {}
        for b, lab in sorted(fail_pts.items()):
            s = stats[lab]["R3_stop_receiver"]
            po = r3d(s["pooled"])
            se = [r3d(s["per_seed"].get(x)) for x in SEEDS]
            ver[lab] = point_verdict(po, se, sup, con)
            vals[lab] = dict(po, beta=b, verdict=ver[lab])
        blk[acc] = {"values": vals, **overall(ver, contra_at=cat, support_at=sat)}
    readings["R3"] = blk

    # R4: a(s) = P(tip advances at t+1 | s_tip(t) = s), pairs with a tip not core-only, pooled over the row
    row_tabs = {}
    for b, r in sorted(rows.items()):
        labs = [r[k] for k in ("FAIL", "PASS", "INDETERMINATE") if k in r]
        pooled = conditional_advance(tip_table([arms[l]["counts"]["tip_advance"]["pooled"] for l in labs]))
        per_seed = {x: conditional_advance(tip_table([arms[l]["counts"]["tip_advance"]["per_seed"][x]
                                                      for l in labs if x in arms[l]["counts"]["tip_advance"]["per_seed"]]))
                    for x in SEEDS}
        row_tabs[b] = {"labels": labs, "pooled": pooled, "per_seed": per_seed}

    def r4d(c):
        return {"n": c["n"], "a1": c["a_by_s"]["1"]["a"] if c["a_by_s"]["1"]["read"] else None,
                "a_le3": c["a_le3"]["a"] if c["a_le3"]["read"] else None, "s_half": c["s_half"],
                "s_half_lb": c["s_half_lb"], "s_half_ub": c["s_half_ub"]}
    blk = {}
    for acc, sup, con, bar in (
            ("T2", lambda d: le(d["a1"], 0.05) and d["s_half"] == 2,
             lambda d: d["s_half_lb"] >= 3 or ge(d["a1"], 0.25),
             "a1 <= .05 and s_half 2 / s_half >= 3 or a1 >= .25, 5 of 9"),
            ("T4", lambda d: le(d["a_le3"], 0.05) and d["s_half"] == 4, lambda d: d["s_half_ub"] <= 3,
             "a_le3 <= .05 and s_half 4 / s_half <= 3, 5 of 9")):
        vals, ver = {}, {}
        for b, rt in row_tabs.items():
            po = r4d(rt["pooled"])
            se = [r4d(rt["per_seed"][x]) for x in SEEDS]
            ver[str(b)] = point_verdict(po, se, sup, con)
            vals[str(b)] = dict(po, per_seed_s_half={x: se[i]["s_half"] for i, x in enumerate(SEEDS)},
                                verdict=ver[str(b)])
        blk[acc] = {"values": vals, **overall(ver, contra_at=5)}
    # N-r: s_half by row against the quanta arithmetic
    vals, ver = {}, {}
    for b, rt in row_tabs.items():
        po = rt["pooled"]
        labs = rt["labels"]
        pts = [arms[l]["point"] for l in labs]
        ker = next(iter(arms[labs[0]]["lateral_kernel_per_seed"].values()))
        arms_w = [ker[0][1], ker[2][1], ker[1][0], ker[1][2]]
        ms = [m for l in labs for m in arms[l]["trials"]["lead_m"] if m is not None]
        mbar = sum(ms) / len(ms) if ms else 0.999445  # hack: fallback m
        modal = po["modal_lead_n_s"]
        arith = arithmetic_s(pts, arms_w, mbar, modal) if modal else []
        det = po["s_half"] is not None
        cons = po["n"] >= MIN_N and det and any(abs(po["s_half"] - v) <= 1 for v in arith)
        ver[str(b)] = "not_read" if (po["n"] < MIN_N or not det) else ("supported" if cons else "open")
        vals[str(b)] = {"n": po["n"], "s_half": po["s_half"], "s_half_lb": po["s_half_lb"],
                        "s_half_ub": po["s_half_ub"], "modal_lead_n_s": modal,
                        "arithmetic_s_values": arith, "m_used": mbar, "row_consistent": cons, "verdict": ver[str(b)]}
    read_rows = sorted((float(b), v["s_half"]) for b, v in vals.items()
                       if v["n"] >= MIN_N and v["s_half"] is not None)
    inversions = sum(1 for i in range(len(read_rows) - 1) if read_rows[i + 1][1] > read_rows[i][1])
    s1 = dict(read_rows).get(1.0)
    low = [s for b, s in read_rows if b <= 0.25]
    monotone_ok = inversions <= 1
    gap_ok = s1 is not None and bool(low) and all(s >= s1 + 2 for s in low)
    blk["N_r"] = {"values": vals, "n_inversions": inversions,
                  "monotone_ok": monotone_ok, "gap_ok": gap_ok,
                  "n_read": len(read_rows), "n_supported": sum(1 for v in ver.values() if v == "supported"),
                  "n_contradicted": 0, "verdict": "supported" if (monotone_ok and gap_ok) else "open"}
    blk["tables"] = {str(b): rt for b, rt in row_tabs.items()}
    readings["R4"] = blk

    # R5: F's stalled lead receiver at its first spike at P, same scene and seed
    blk = {}
    pr_rows = {}
    for key, pr in sorted(pairs.items(), key=lambda kv: float(kv[0])):
        po = pair_classes(pr["columns"], pr["eps_raw"], pr["r_F"], pr["r_P"])
        se = [pair_classes(pr["columns"], pr["eps_raw"], pr["r_F"], pr["r_P"], seed=x) for x in SEEDS]
        pr_rows[key] = (po, se, pr)
    for acc, sup, con, bar, cat, sat in (
            ("T2", lambda d: ge(d["frac"]["K12"], 0.5), lambda d: le(d["frac"]["K12"], 0.2),
             "consistent K12 >= 0.5; contradicted K12 <= 0.2; outright if contradicted in >= 5 rows read", 5, None),
            ("T4", lambda d: ge(d["frac"]["K34"], 0.5), lambda d: le(d["frac"]["K34"], 0.2),
             "consistent K34 >= 0.5; contradicted K34 <= 0.2; outright if contradicted in >= 5 rows read", 5, None),
            ("N", lambda d: ge(d["frac"]["N_union"], 0.5), None,
             "consistent N+ + B+ + R >= 0.5; supported in >= 5 rows", None, 5)):
        vals, ver = {}, {}
        for key, (po, se, pr) in pr_rows.items():
            ver[key] = point_verdict(po, se, sup, con)
            vals[key] = {"F": pr["F"], "P": pr["P"], "n": po["n"], "frac": po["frac"],
                         "counts_indicator": po["counts_indicator"],
                         "counts_exclusive": po["counts_exclusive_in_order_K12_K34_Nplus_Bplus_R"],
                         "verdict": ver[key]}
        blk[acc] = {"values": vals, **overall(ver, contra_at=cat, support_at=sat)}
    readings["R5"] = blk

    # R6, the indeterminate point: stalled s_H against reached-end s_pre, and TV of s, n_s and b class
    blk = {}
    for lab in indet:
        arm = arms[lab]
        rws = trials_of(arm)

        def r6(seed):
            rr = trials_of(arm, seed) if seed else rws
            st = settled_tip_stats(rr)
            ae = arm["counts"]["advance_events"]
            blkr = (ae["per_seed"][seed]["reached_end"] if seed else ae["pooled"]["reached_end"])
            ad = advance_stats(blkr)
            u = [r for r in rr if r["stalled"] and r["has_tip_H"] and not r["core_only_H"]]
            ns_st = [0] * 5
            bc_st = [0, 0, 0, 0]
            eps_raw = arm["point"]["eps_raw"]
            for r in u:
                ns_st[max(0, min(4, r["lead_ns"]))] += 1
                if r["lead_vipsat"]:
                    bc_st[3] += 1
                elif r["lead_bn"] is not None:
                    bc_st[0 if abs(r["lead_bn"]) < eps_raw else 1 if r["lead_bn"] <= -eps_raw else 2] += 1
            return {"n": min(st["n"], ad["n"]), "n_stalled_units": st["n"], "n_reached_end_advances": ad["n"],
                    "pi_1_stalled": st["pi_1"], "pi_ge2_stalled": st["pi_ge2"], "pi1_ge2_reached": ad["pi1_ge2"],
                    "tv_s": tv(st["s_H_hist_0_to_6"][1:], ad["s_pre_hist_0_to_6"][1:]),
                    "tv_n_s": tv(ns_st[1:], blkr["fl_ns_hist"][1:]),
                    "tv_b": tv(bc_st, blkr["fl_bclass_hist"])}
        po = r6(None)
        se = [r6(x) if x in arm["counts"]["advance_events"]["per_seed"] else None for x in SEEDS]
        vt2 = point_verdict(po, se, lambda d: ge(d["pi_1_stalled"], 0.8) and ge(d["pi1_ge2_reached"], 0.8),
                            lambda d: ge(d["pi_ge2_stalled"], 0.5))
        vn = point_verdict(po, se, lambda d: le(d["tv_s"], 0.2) and (ge(d["tv_n_s"], 0.3) or ge(d["tv_b"], 0.3)), None)
        blk["T2"] = {"values": {lab: po}, "verdict": vt2}
        blk["N"] = {"values": {lab: po}, "verdict": vn}
    readings["R6"] = blk

    # gates: PC4, bracket rows, PC6, repro
    pc4 = {lab: stats[lab]["positive_controls"].get("PC4_pass") for lab in pass_pts.values()}
    missing_rows = 9 - len([b for b in rows if "FAIL" in rows[b] and "PASS" in rows[b]])
    pc6 = stats.get(CONTROL, {}).get("positive_controls", {}).get("PC6_frac_trials_max_D_le_1")
    repro_bad = [lab for lab, arm in arms.items() if (arm.get("reproduction") or {}).get("pass") is not True]
    reasons = []
    if not pc4 or not all(pc4.values()):
        reasons.append("PC4 failed at %s" % [l for l, v in pc4.items() if not v])
    if missing_rows:
        reasons.append("%d of the 9 bracket rows missing" % missing_rows)
    if not ge(pc6, 0.99):
        reasons.append("PC6 %s at the control, need >= 0.99" % pc6)
    if repro_bad:
        reasons.append("repro not passed at %s" % repro_bad)
    read_ok = not reasons
    if not read_ok:
        for rd in readings.values():
            for acc, b in rd.items():
                if isinstance(b, dict) and "verdict" in b:
                    b["verdict_if_read"] = b["verdict"]
                    b["verdict"] = "open"
    return {"arms": stats, "readings": readings,
            "readings_read": read_ok,
            "positive_controls": {"PC4_by_passing_point": pc4, "PC6": pc6},
            "min_n": MIN_N}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = []
    for p in a.jobs:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("complete") is not True:
            raise SystemExit("%s is not complete" % p)
        jobs.append(d)
    out = build(jobs)
    out["inputs"] = a.jobs
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
    for rk, rd in out["readings"].items():
        for acc, b in rd.items():
            if isinstance(b, dict) and "verdict" in b:
                print("%s %-4s %-12s read %s supported %s contradicted %s%s"
                      % (rk, acc, b["verdict"], b.get("n_read"), b.get("n_supported"), b.get("n_contradicted"),
                         ("  (withheld; if read: %s)" % b["verdict_if_read"]) if "verdict_if_read" in b else ""))
    print("readings read: %s" % out["readings_read"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
