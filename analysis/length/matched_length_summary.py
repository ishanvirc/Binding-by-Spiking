"""matched curve-length run: both carriers scored in the same jobs on the same scenes, 66 and 36 grids
p1_ad_* adaptive, p1_cap_* fixed cap, p2_* the 36 grid, nec_cuda_* the cuda refs; p2 is checked against the A3 sweep dir
"""

import argparse
import glob
import hashlib
import json
import math
import os
import re
import statistics
import sys

LENGTHS = (30, 60, 90, 120, 150)
SEEDS = (0, 1, 2, 3, 4)
REF_SEEDS = (0, 1, 2)
P1_ARMS = ("rate", "spiking_all_loci_A2", "spiking_all_loci_A3")
P2_ARMS = ("rate", "spiking_all_loci_A3")
SPIKING = ("spiking_all_loci_A2", "spiking_all_loci_A3")
CEILING_66 = 4800
REF_CEILING_66 = 1316
CAP_36 = 2400
SCENE_SEED_BASE = 9000
N_66 = 100
N_36 = 200
PER_SCENE_KEYS = ("/per_scene", "/per_scene_summary")

CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    return ok


def short(arm):
    return arm.replace("spiking_all_loci_", "")


def fmean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


def fmedian(xs):
    xs = list(xs)
    return float(statistics.median(xs)) if xs else None


def frac(k, n):
    return k / n if n else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + "/" + str(i))
    else:
        yield p, x


def contained(ref, new, allow_extra=()):
    # every leaf of ref present and equal in new; extras only under allow_extra
    r, n = dict(leaves(ref)), dict(leaves(new))
    missing = [k for k in r if k not in n]
    differ = [k for k in r if k in n and r[k] != n[k]]
    extra = [k for k in n if k not in r and not any(k == a or k.startswith(a + "/") for a in allow_extra)]
    return {"reference_leaves": len(r), "missing": len(missing), "differing": len(differ),
            "extra": len(extra), "first": (missing + differ + extra)[:3]}


def arm_stats(arm, where):
    ps = arm["per_scene"]
    sm = arm["per_scene_summary"]
    n = len(ps)
    its = [r["iterations"] for r in ps]
    correct = sum(1 for r in ps if r["correct"])
    st = {
        "n": n,
        "correct": correct,
        "accuracy": frac(correct, n),
        "strict_wins": sum(1 for r in ps if r["strict_win"]),
        "ties": sum(1 for r in ps if r["tie"]),
        "iterations_median": fmedian(its),
        "iterations_mean": fmean(its),
        "iterations_max": max(its),
        # converged false: the loop stops only on an exact zero update, the ceiling or the cap
        "not_settled": sum(1 for r in ps if not r["converged"]),
    }
    st["frac_not_settled"] = frac(st["not_settled"], n)
    bad = []
    if n != arm.get("n_scored"):
        bad.append("n_scored %r, per-scene records %d" % (arm.get("n_scored"), n))
    if abs(correct / n - arm["path_accuracy"]) > 1e-12:
        bad.append("per-scene accuracy %r, path_accuracy %r" % (correct / n, arm["path_accuracy"]))
    if sum(its) != arm.get("outer_loop_steps_total"):
        bad.append("iterations sum %d, counter total %r" % (sum(its), arm.get("outer_loop_steps_total")))
    if abs(sum(its) / n - arm.get("outer_loop_steps_per_inference", -1)) > 1e-9:
        bad.append("mean iterations %r, outer_loop_steps_per_inference %r"
                   % (sum(its) / n, arm.get("outer_loop_steps_per_inference")))
    for key, val in (("iterations_median", st["iterations_median"]), ("iterations_max", st["iterations_max"]),
                     ("n_not_converged", st["not_settled"]), ("strict_wins", st["strict_wins"]),
                     ("ties", st["ties"]), ("n", n)):
        if sm.get(key) != val:
            bad.append("per_scene_summary.%s %r, recomputed %r" % (key, sm.get(key), val))
    if [r["index"] for r in ps] != list(range(n)):
        bad.append("per-scene indices out of order")
    if any(r["strict_win"] and r["tie"] for r in ps):
        bad.append("a scene is both a strict win and a tie")
    check("record consistency: %s" % where, not bad, bad or None)
    return st


def scene_key(r):
    return (tuple(r["cue"]), tuple(r["target_end"]), tuple(r["distractor_end"]))


def seed_block(per_seed_stats, seeds):
    acc = [per_seed_stats[s]["accuracy"] for s in seeds]
    return {
        "accuracy_per_seed": acc,
        "accuracy_mean": fmean(acc),
        "accuracy_min": min(acc),
        "accuracy_max": max(acc),
        "accuracy_pooled": frac(sum(per_seed_stats[s]["correct"] for s in seeds),
                                sum(per_seed_stats[s]["n"] for s in seeds)),
        "strict_wins_per_seed": [per_seed_stats[s]["strict_wins"] for s in seeds],
        "ties_per_seed": [per_seed_stats[s]["ties"] for s in seeds],
        "iterations_median_per_seed": [per_seed_stats[s]["iterations_median"] for s in seeds],
        "iterations_mean_per_seed": [per_seed_stats[s]["iterations_mean"] for s in seeds],
        "iterations_max_per_seed": [per_seed_stats[s]["iterations_max"] for s in seeds],
        "iterations_median_of_seed_medians": fmedian(per_seed_stats[s]["iterations_median"] for s in seeds),
        "iterations_mean_of_seed_means": fmean(per_seed_stats[s]["iterations_mean"] for s in seeds),
        "frac_not_settled_per_seed": [per_seed_stats[s]["frac_not_settled"] for s in seeds],
    }


def paired(cell_by_seed, spk, seeds):
    # spiking minus rate on the same scenes, per seed; discordant counts too
    out = {"seeds": list(seeds), "diff_per_seed": [], "only_spiking_correct": [], "only_rate_correct": [],
           "both_correct": [], "neither_correct": []}
    for s in seeds:
        a, b = cell_by_seed[s]["rate"]["per_scene"], cell_by_seed[s][spk]["per_scene"]
        if [scene_key(r) for r in a] != [scene_key(r) for r in b]:
            check("paired scenes identical: %s seed %d" % (short(spk), s), False)
        n = len(a)
        cr, cs = sum(1 for r in a if r["correct"]), sum(1 for r in b if r["correct"])
        out["diff_per_seed"].append((cs - cr) / n)
        out["only_spiking_correct"].append(sum(1 for x, y in zip(a, b) if y["correct"] and not x["correct"]))
        out["only_rate_correct"].append(sum(1 for x, y in zip(a, b) if x["correct"] and not y["correct"]))
        out["both_correct"].append(sum(1 for x, y in zip(a, b) if x["correct"] and y["correct"]))
        out["neither_correct"].append(sum(1 for x, y in zip(a, b) if not x["correct"] and not y["correct"]))
    out["diff_mean"] = fmean(out["diff_per_seed"])
    out["seeds_positive"] = sum(1 for d in out["diff_per_seed"] if d > 0)
    out["seeds_negative"] = sum(1 for d in out["diff_per_seed"] if d < 0)
    out["seeds_zero"] = sum(1 for d in out["diff_per_seed"] if d == 0)
    return out


def load(path, inputs):
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        print("cannot read %s: %s" % (path, e))
        sys.exit(2)
    inputs.append({"path": path, "sha256": sha256(path)})
    return doc


def cells_of(doc):
    for s, e in doc["per_seed"].items():
        for key, cell in e.get("length_sweep", {}).items():
            yield int(s), int(key[1:]), cell


def gather(paths, inputs, kind):
    # (seed, length) -> (cell, file); each cell exactly once
    out, docs = {}, {}
    for p in paths:
        d = load(p, inputs)
        docs[p] = d
        for s, L, cell in cells_of(d):
            if (s, L) in out:
                check("%s: seed %d length %d in one file only" % (kind, s, L), False,
                      [out[(s, L)][1], os.path.basename(p)])
            out[(s, L)] = (cell, os.path.basename(p))
    want = {(s, L) for s in SEEDS for L in LENGTHS}
    check("%s: cells = seeds 0-4 x lengths 30-150" % kind, set(out) == want,
          {"missing": sorted(want - set(out)), "extra": sorted(set(out) - want)})
    return out, docs


# the 66 x 66 grid
def grid66(ad, cap, ad_docs, cap_docs, refs):
    for p, d in list(ad_docs.items()) + list(cap_docs.items()):
        cfg, sp = d["config"], d["config"].get("sweep_protocol") or {}
        name = os.path.basename(p)
        ok = (d.get("device") == "cuda" and sp.get("grid") == 66 and sp.get("compute_grid") == 330
              and sp.get("scenes") == "misleading" and sp.get("per_scene") is True
              and cfg.get("length_repair") == "A2,A3" and cfg.get("heldout_n") == N_66)
        if p in ad_docs:
            ok = ok and sp.get("length_cap") is None and cfg.get("settle_tmax_override") == CEILING_66
        else:
            ok = ok and cfg.get("settle_tmax_override") is None and isinstance(sp.get("length_cap"), dict)
        check("protocol %s (cuda, 66 grid, misleading, per-scene, A2+A3, %s)"
              % (name, "ceiling 4800" if p in ad_docs else "fixed cap"), ok,
              None if ok else {"device": d.get("device"), "sweep_protocol": sp,
                               "settle_tmax_override": cfg.get("settle_tmax_override")})

    # caps: same in every capped job, and re-derived from the rule
    caps_seen = [d["config"]["sweep_protocol"]["length_cap"] for d in cap_docs.values()]
    fixed = caps_seen[0]
    check("same caps in every capped job", all(c == fixed for c in caps_seen), caps_seen)
    rule = {}
    for arm in P1_ARMS:
        meds = {s: fmedian(r["iterations"] for r in ad[(s, 30)][0][arm]["per_scene"]) for s in REF_SEEDS}
        rule[short(arm)] = {"per_seed_median_length30": [meds[s] for s in REF_SEEDS],
                            "median_over_seeds_0_1_2": fmedian(meds.values()),
                            "cap": int(math.ceil(fmedian(meds.values())))}
    check("cap = ceil(median over seeds 0-2 of the per-seed L30 medians, adaptive)",
          all(rule[k]["cap"] == fixed[k] for k in fixed),
          {k: (rule[k]["cap"], fixed[k]) for k in fixed})
    check("rate cap 116, as in the reference", fixed.get("rate") == 116, fixed.get("rate"))

    scenes = {}
    for L in LENGTHS:
        keys, seeds_attempts = set(), set()
        for s in SEEDS:
            for book in (ad, cap):
                cell = book[(s, L)][0]
                for arm in P1_ARMS:
                    a = cell[arm]
                    keys.add(tuple(scene_key(r) for r in a["per_scene"]))
                    seeds_attempts.add((a.get("scene_seed"), a.get("scene_generation_attempts"), a.get("n_scored")))
                    check("all scenes valid misleading pairs: L%d seed %d %s %s"
                          % (L, s, short(arm), "adaptive" if book is ad else "fixed"),
                          all(r["misleading"] and r["pair_valid"] for r in a["per_scene"]))
        ref_row = {r["len"]: r for r in refs["cuda_adaptive"]["stage_B"]["by_length"]}[L]
        (sseed, att, n), = seeds_attempts if len(seeds_attempts) == 1 else ((None, None, None),)
        check("one scene set at L%d across seeds, arms and budgets" % L,
              len(keys) == 1 and len(seeds_attempts) == 1,
              {"distinct scene lists": len(keys), "seed/attempts/n": sorted(map(str, seeds_attempts))})
        check("scene seed %d, attempts and n match the reference at L%d" % (SCENE_SEED_BASE + L, L),
              sseed == SCENE_SEED_BASE + L and att == ref_row["gen_attempts"] and n == ref_row["n_mislead"] == N_66,
              {"scene_seed": sseed, "attempts": att, "reference_attempts": ref_row["gen_attempts"], "n": n})
        scenes["L%d" % L] = {"scene_seed": sseed, "generation_attempts": att, "n": n}

    out = {"scenes": scenes, "fixed_budget": {"recorded": fixed, "rule": rule}, "adaptive": {}, "fixed": {}}
    for budget, book in (("adaptive", ad), ("fixed", cap)):
        for L in LENGTHS:
            blk = {"arms": {}, "paired": {}, "iteration_ratio": {}}
            per = {}
            for arm in P1_ARMS:
                per[arm] = {}
                for s in SEEDS:
                    cell, fname = book[(s, L)]
                    a = cell[arm]
                    st = arm_stats(a, "66 x 66 %s L%d seed %d %s (%s)" % (budget, L, s, short(arm), fname))
                    sm = a["per_scene_summary"]
                    its = [r["iterations"] for r in a["per_scene"]]
                    if budget == "adaptive":
                        check("ceiling %d recorded, never hit: L%d seed %d %s" % (CEILING_66, L, s, short(arm)),
                              sm.get("t_max") == CEILING_66 and sm.get("fixed_iters") is None
                              and st["not_settled"] == 0 and max(its) < CEILING_66,
                              {"t_max": sm.get("t_max"), "not_settled": st["not_settled"], "max": max(its)})
                        if arm == "rate":
                            check("rate scenes under the reference ceiling %d: L%d seed %d" % (REF_CEILING_66, L, s),
                                  max(its) < REF_CEILING_66, max(its))
                    else:
                        k = fixed[short(arm)]
                        check("every scene ran exactly %d iters: L%d seed %d %s" % (k, L, s, short(arm)),
                              sm.get("fixed_iters") == k and all(i == k for i in its), sm.get("fixed_iters"))
                        # pair with the adaptive run of the same seed and scene; truncated = adaptive went past the cap
                        adp = ad[(s, L)][0][arm]["per_scene"]
                        trunc = [i for i, r in enumerate(adp) if r["iterations"] > k]
                        st["truncated"] = len(trunc)
                        st["frac_truncated"] = frac(len(trunc), len(adp))
                        st["correct_among_truncated"] = sum(1 for i in trunc if a["per_scene"][i]["correct"])
                        st["correct_among_not_truncated"] = sum(1 for i, r in enumerate(a["per_scene"])
                                                                if r["correct"] and i not in set(trunc))
                        check("not settled == adaptive run over the cap: L%d seed %d %s"
                              % (L, s, short(arm)), st["not_settled"] == len(trunc),
                              {"not_settled": st["not_settled"], "truncated": len(trunc)})
                        same = [i for i, r in enumerate(adp) if r["iterations"] <= k]
                        flips = [i for i in same if a["per_scene"][i]["correct"] != adp[i]["correct"]
                                 or a["per_scene"][i]["selected"] != adp[i]["selected"]]
                        check("untruncated scenes pick the same endpoint under both budgets: "
                              "L%d seed %d %s" % (L, s, short(arm)), not flips, flips[:5] or None)
                    per[arm][s] = st
                agg = seed_block(per[arm], SEEDS)
                agg["per_seed"] = {str(s): per[arm][s] for s in SEEDS}
                if budget == "fixed":
                    agg["budget"] = fixed[short(arm)]
                    agg["frac_truncated_per_seed"] = [per[arm][s]["frac_truncated"] for s in SEEDS]
                else:
                    agg["ceiling"] = CEILING_66
                blk["arms"][short(arm)] = agg
            cells = {s: book[(s, L)][0] for s in SEEDS}
            for spk in SPIKING:
                blk["paired"]["%s_minus_rate" % short(spk)] = paired(cells, spk, SEEDS)
                r_mean = [per["rate"][s]["iterations_mean"] for s in SEEDS]
                s_mean = [per[spk][s]["iterations_mean"] for s in SEEDS]
                blk["iteration_ratio"]["%s_over_rate" % short(spk)] = {
                    "per_seed": [b / a for a, b in zip(r_mean, s_mean)],
                    "of_five_seed_means": fmean(s_mean) / fmean(r_mean)}
            out[budget]["L%d" % L] = blk
    out["adaptive_minus_fixed"] = {}
    for arm in P1_ARMS:
        rows = {}
        for L in LENGTHS:
            a = out["adaptive"]["L%d" % L]["arms"][short(arm)]["per_seed"]
            f = out["fixed"]["L%d" % L]["arms"][short(arm)]["per_seed"]
            d = [(a[str(s)]["correct"] - f[str(s)]["correct"]) / a[str(s)]["n"] for s in SEEDS]
            rows["L%d" % L] = {"diff_per_seed": d, "diff_mean": fmean(d)}
        out["adaptive_minus_fixed"][short(arm)] = rows
    return out


# rate arm against the cuda references (same device as the jobs)
def references(ad, cap, refs):
    out = {"census_rate_equals_cuda_reference": {}}
    for budget, book, rk in (("adaptive", ad, "cuda_adaptive"), ("fixed_116", cap, "cuda_capped116")):
        rows = {r["len"]: r for r in refs[rk]["stage_B"]["by_length"]}
        tab = {}
        for L in LENGTHS:
            per = {}
            for s in REF_SEEDS:
                ps = book[(s, L)][0]["rate"]["per_scene"]
                c1 = round(sum(1 for r in ps if r["correct"]) / len(ps), 4)
                med = round(fmedian(r["iterations"] for r in ps), 1)
                rc, ri = rows[L]["crit1_per_seed"][str(s)], rows[L]["iters_per_seed"][str(s)]
                per[str(s)] = {"census_accuracy": c1, "reference_accuracy": rc,
                               "census_median_iterations": med, "reference_median_iterations": ri,
                               "equal": c1 == rc and med == ri}
            tab["L%d" % L] = per
            check("rate arm == cuda ref (%s) L%d seeds 0-2" % (budget, L),
                  all(v["equal"] for v in per.values()), None)
        out["census_rate_equals_cuda_reference"][budget] = tab
    return out


# the 36 x 36 grid
def subset_stats(ps, pick):
    sub = [r for r in ps if pick(r)]
    k = sum(1 for r in sub if r["correct"])
    return {"n": len(sub), "correct": k, "accuracy": frac(k, len(sub))}


def grid36(p2, p2_docs, a3_dir, inputs):
    for p, d in p2_docs.items():
        cfg, sp = d["config"], d["config"].get("sweep_protocol") or {}
        ok = (d.get("device") == "cuda" and sp.get("grid") == 36 and sp.get("scenes") == "heldout"
              and sp.get("per_scene") is True and sp.get("length_cap") is None
              and cfg.get("settle_tmax_override") == CAP_36 and cfg.get("length_repair") == "A3"
              and cfg.get("heldout_n") == N_36)
        check("protocol %s (cuda, 36 grid, heldout, per-scene, A3, cap 2400)"
              % os.path.basename(p), ok, None if ok else sp)
    # must match the A3 sweep, job by job
    ref_cache = {}
    eq = {}
    for p, d in sorted(p2_docs.items()):
        name = os.path.basename(p)
        rname = name.replace("p2_", "len150_")
        rpath = os.path.join(a3_dir, rname)
        if rpath not in ref_cache:
            ref_cache[rpath] = load(rpath, inputs)
        ref = ref_cache[rpath]
        res = {}
        for s, e in d["per_seed"].items():
            er = ref["per_seed"].get(s)
            if er is None:
                check("%s seed %s has a cell in %s" % (name, s, rname), False)
                continue
            for key in ("warm_active_current_median", "rate", "spike"):
                res["seed %s default census %s" % (s, key)] = contained(er[key], e[key])
            for Lk, cell in e["length_sweep"].items():
                for arm in P2_ARMS:
                    res["seed %s %s %s" % (s, Lk, short(arm))] = contained(
                        er["length_sweep"][Lk][arm], cell[arm], allow_extra=PER_SCENE_KEYS)
        ok = all(v["missing"] == 0 and v["differing"] == 0 and v["extra"] == 0 for v in res.values())
        check("%s == %s on every leaf, both arms and the default census"
              % (name, "length_sweep_to150_A3/" + rname), ok,
              None if ok else {k: v for k, v in res.items() if v["missing"] or v["differing"] or v["extra"]})
        eq[name] = {"reference": "length_sweep_to150_A3/" + rname,
                    "leaves_compared": sum(v["reference_leaves"] for v in res.values()),
                    "result": "PASS" if ok else "FAIL"}
    out = {"equality_with_A3_sweep": eq, "by_length": {}}
    for L in LENGTHS:
        blk = {"arms": {}, "paired_A3_minus_rate": {}}
        per = {}
        for arm in P2_ARMS:
            per[arm] = {}
            for s in SEEDS:
                cell, fname = p2[(s, L)]
                a = cell[arm]
                st = arm_stats(a, "36 x 36 L%d seed %d %s (%s)" % (L, s, short(arm), fname))
                ps = a["per_scene"]
                st["misleading"] = subset_stats(ps, lambda r: r["misleading"])
                st["misleading_valid_pair"] = subset_stats(ps, lambda r: r["misleading"] and r["pair_valid"])
                st["not_misleading"] = subset_stats(ps, lambda r: not r["misleading"])
                st["misleading_invalid_pair"] = subset_stats(ps, lambda r: r["misleading"] and not r["pair_valid"])
                st["valid_pair"] = subset_stats(ps, lambda r: r["pair_valid"])
                st["invalid_pair"] = subset_stats(ps, lambda r: not r["pair_valid"])
                sm = a["per_scene_summary"]
                check("misleading n and correct match the summary: 36 grid L%d seed %d %s" % (L, s, short(arm)),
                      sm.get("n_misleading") == st["misleading"]["n"]
                      and sm.get("misleading_correct") == st["misleading"]["correct"])
                check("cap %d recorded, never hit: 36 grid L%d seed %d %s" % (CAP_36, L, s, short(arm)),
                      sm.get("t_max") == CAP_36 and st["not_settled"] == 0, {"t_max": sm.get("t_max"),
                                                                             "not_settled": st["not_settled"]})
                per[arm][s] = st
            agg = seed_block(per[arm], SEEDS)
            for sub in ("misleading", "misleading_valid_pair", "misleading_invalid_pair", "not_misleading",
                        "valid_pair", "invalid_pair"):
                accs = [per[arm][s][sub]["accuracy"] for s in SEEDS]
                agg[sub] = {
                    "n_per_seed": [per[arm][s][sub]["n"] for s in SEEDS],
                    "correct_per_seed": [per[arm][s][sub]["correct"] for s in SEEDS],
                    "accuracy_per_seed": accs,
                    "accuracy_mean": fmean(a for a in accs if a is not None) if all(a is not None for a in accs) else None,
                    "accuracy_pooled": frac(sum(per[arm][s][sub]["correct"] for s in SEEDS),
                                            sum(per[arm][s][sub]["n"] for s in SEEDS)),
                }
            agg["per_seed"] = {str(s): per[arm][s] for s in SEEDS}
            blk["arms"][short(arm)] = agg
        for s in SEEDS:
            cell = p2[(s, L)][0]
            same = [scene_key(r) + (r["misleading"], r["pair_valid"]) for r in cell["rate"]["per_scene"]] == \
                   [scene_key(r) + (r["misleading"], r["pair_valid"]) for r in cell["spiking_all_loci_A3"]["per_scene"]]
            check("same scenes in both arms: 36 grid L%d seed %d" % (L, s), same)
        cells = {s: p2[(s, L)][0] for s in SEEDS}
        blk["paired_A3_minus_rate"]["all_scenes"] = paired(cells, "spiking_all_loci_A3", SEEDS)
        mis = {}
        for s in SEEDS:
            a = [r for r in cells[s]["rate"]["per_scene"] if r["misleading"]]
            b = [r for r in cells[s]["spiking_all_loci_A3"]["per_scene"] if r["misleading"]]
            mis[s] = {"rate": {"per_scene": a}, "spiking_all_loci_A3": {"per_scene": b}}
        blk["paired_A3_minus_rate"]["misleading"] = paired(mis, "spiking_all_loci_A3", SEEDS)
        r_mean = [per["rate"][s]["iterations_mean"] for s in SEEDS]
        s_mean = [per["spiking_all_loci_A3"][s]["iterations_mean"] for s in SEEDS]
        blk["iteration_ratio_A3_over_rate"] = {"per_seed": [b / a for a, b in zip(r_mean, s_mean)],
                                              "of_five_seed_means": fmean(s_mean) / fmean(r_mean)}
        out["by_length"]["L%d" % L] = blk
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="dir with the 50 job files")
    ap.add_argument("--eval-dir", default=None, help="default: parent of --dir")
    ap.add_argument("--a3-dir", default=None, help="A3 sweep dir (default <eval-dir>/length_sweep_to150_A3)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = a.dir.rstrip("/")
    ev = a.eval_dir or os.path.dirname(d)
    a3 = a.a3_dir or os.path.join(ev, "length_sweep_to150_A3")
    inputs = []

    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.json")))
    p1_ad = [os.path.join(d, n) for n in names if re.fullmatch(r"p1_ad_L\d{3}_s\d+\.json", n)]
    p1_cap = [os.path.join(d, n) for n in names if re.fullmatch(r"p1_cap_s\d\.json", n)]
    p2 = [os.path.join(d, n) for n in names if re.fullmatch(r"p2_L\d{3}(_s\d)?_cap2400\.json", n)]
    nec = ["nec_cuda_adaptive.json", "nec_cuda_capped116.json"]
    known = set(map(os.path.basename, p1_ad + p1_cap + p2)) | set(nec)
    check("50 job files in the dir, nothing else",
          len(names) == 50 and set(names) == known and len(p1_ad) == 22 and len(p1_cap) == 5 and len(p2) == 21,
          {"files": len(names), "adaptive": len(p1_ad), "fixed": len(p1_cap), "36 x 36": len(p2),
           "unknown": sorted(set(names) - known)})

    refs = {"cuda_adaptive": load(os.path.join(d, nec[0]), inputs),
            "cuda_capped116": load(os.path.join(d, nec[1]), inputs)}
    ad, ad_docs = gather(p1_ad, inputs, "66 x 66 adaptive")
    cap, cap_docs = gather(p1_cap, inputs, "66 x 66 fixed")
    p2c, p2_docs = gather(p2, inputs, "36 x 36")
    torch = sorted({str(x.get("torch_version")) for x in list(ad_docs.values()) + list(cap_docs.values())
                    + list(p2_docs.values())})
    check("one torch build across the jobs", len(torch) == 1, torch)

    doc = {
        "produced_by": "analysis/length/matched_length_summary.py",
        "torch_version": torch[0] if len(torch) == 1 else torch,
        "lengths": list(LENGTHS),
        "seeds": list(SEEDS),
        "grid66": grid66(ad, cap, ad_docs, cap_docs, refs),
        "references_66": references(ad, cap, refs),
        "grid36": grid36(p2c, p2_docs, a3, inputs),
    }
    n_fail = sum(1 for c in CHECKS if c["result"] != "PASS")
    doc["status"] = "PASS" if n_fail == 0 else "FAIL"
    doc["n_checks"] = len(CHECKS)
    doc["n_failed"] = n_fail
    doc["inputs"] = inputs
    with open(a.out, "w", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("%d checks, %d failed -> %s (%s)" % (len(CHECKS), n_fail, a.out, doc["status"]))
    for c in CHECKS:
        if c["result"] != "PASS":
            print("FAIL %s: %s" % (c["check"], c["detail"]))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
