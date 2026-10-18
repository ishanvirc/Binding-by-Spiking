"""length sweep from the census jsons, rate arm vs spiking arm. later input wins a shared (seed, length) cell
exit 1 = a check failed (json still written), 2 = bad input
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys

ARMS = ("rate", "spiking_all_loci_A2")
SPK = "spiking_all_loci_A2"
LOOP_PREFIX = "sidecar."
WILSON_Z = 1.959963984540054


# numerics
def _betacf(a, b, x, itmax=500, eps=3e-16):
    # regularised incomplete beta, continued fraction (modified Lentz)
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            return h
    raise RuntimeError("incomplete beta did not converge (a=%g b=%g x=%g)" % (a, b, x))


def betainc_reg(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * betainc_reg(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p, df):
    # bisection on t_cdf
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# t_{0.975, df} from standard tables, for the self-test
T975_KNOWN = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912,
              8: 2.306004, 10: 2.228139, 20: 2.085963, 30: 2.042272, 100: 1.983972}


def t_selftest():
    rows = []
    worst = 0.0
    for df, ref in sorted(T975_KNOWN.items()):
        got = t_ppf(0.975, df)
        err = abs(got - ref)
        worst = max(worst, err)
        rows.append({"df": df, "computed": got, "table": ref, "abs_err": err})
    return {"rows": rows, "worst_abs_err": worst, "pass": worst < 2e-6}


def wilson(k, n, z=WILSON_Z):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    cen = (p + z2 / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / den
    return (cen - half, cen + half)


def sign_test(values):
    # exact binomial, two-sided; zeros dropped
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    n = pos + neg
    if n == 0:
        return {"positive": 0, "negative": 0, "zero": len(values), "p_two_sided": 1.0}
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return {"positive": pos, "negative": neg, "zero": len(values) - n,
            "p_two_sided": min(1.0, 2.0 * p)}


def ols(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    icept = my - slope * mx
    resid = [y - (icept + slope * x) for x, y in zip(xs, ys)]
    df = n - 2
    se = math.sqrt(sum(r * r for r in resid) / df / sxx)
    tc = t_ppf(0.975, df)
    return {"n_points": n, "df": df, "slope": slope, "intercept": icept, "se": se, "t975": tc,
            "ci95": [slope - tc * se, slope + tc * se],
            "ci_contains_zero": (slope - tc * se) <= 0.0 <= (slope + tc * se)}


def mean(v):
    return sum(v) / len(v)


# loading and per-artifact checks
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_cap_from_code():
    # the json carries the cap only when overridden; else regex the default out of config.py
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    while True:
        cand = os.path.join(d, "src", "mvbasnn", "common", "config.py")
        if os.path.exists(cand):
            m = re.search(r"oriented_settle_tmax\s*:\s*int\s*=\s*(\d+)", open(cand).read())
            if m:
                return int(m.group(1)), os.path.relpath(cand, d).replace(os.sep, "/") + " (working tree)"
            return None, None
        parent = os.path.dirname(d)
        if parent == d:
            return None, None
        d = parent


def close(a, b, rel=1e-9, ab=1e-6):
    return abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))


def check_cell(tag, L, cell, n_layers, errors):
    out = {}
    for arm in ARMS:
        if arm not in cell:
            errors.append("%s L%d: arm %s missing" % (tag, L, arm))
            return None
    for arm in ARMS:
        a = cell[arm]
        req = ("path_accuracy", "n_scored", "stimuli_excluded_by_solvability_filter",
               "outer_loop_steps_per_inference", "outer_loop_steps_total", "forward_calls",
               "stimulus_length", "wilson95", "loci", "totals")
        miss = [k for k in req if k not in a]
        if miss:
            errors.append("%s L%d %s: fields missing %s" % (tag, L, arm, miss))
            return None
        if a["stimulus_length"] != L:
            errors.append("%s L%d %s: stimulus_length=%r does not match the cell key"
                          % (tag, L, arm, a["stimulus_length"]))
        n = a["n_scored"]
        if a["forward_calls"] != n:
            errors.append("%s L%d %s: forward_calls=%d != n_scored=%d"
                          % (tag, L, arm, a["forward_calls"], n))
        k_float = a["path_accuracy"] * n
        k = int(round(k_float))
        if abs(k_float - k) > 1e-6:
            errors.append("%s L%d %s: path_accuracy*n_scored=%r is not an integer count"
                          % (tag, L, arm, k_float))
        lo, hi = wilson(k, n)
        if not (close(lo, a["wilson95"][0]) and close(hi, a["wilson95"][1])):
            errors.append("%s L%d %s: recomputed Wilson [%r, %r] != recorded %r"
                          % (tag, L, arm, lo, hi, a["wilson95"]))
        if a["forward_calls"] and not close(a["outer_loop_steps_total"] / a["forward_calls"],
                                            a["outer_loop_steps_per_inference"]):
            errors.append("%s L%d %s: outer_loop_steps_total/forward_calls != per_inference"
                          % (tag, L, arm))
        loci = a["loci"]
        tot = a["totals"]
        s_all = sum(v["spikes"] for v in loci.values())
        if s_all != tot["spikes_all_loci"]:
            errors.append("%s L%d %s: sum of loci spikes %d != totals.spikes_all_loci %d"
                          % (tag, L, arm, s_all, tot["spikes_all_loci"]))
        loop = sum(v["spikes"] for kk, v in loci.items() if kk.startswith(LOOP_PREFIX))
        loop_pi = loop / a["forward_calls"] if a["forward_calls"] else float("nan")
        if tot.get("spikes_all_loci_per_inference"):
            recovered = tot["spikes_all_loci"] / tot["spikes_all_loci_per_inference"]
            if not close(recovered, a["forward_calls"], rel=1e-6):
                errors.append("%s L%d %s: divisor recovered from totals %r != forward_calls %d"
                              % (tag, L, arm, recovered, a["forward_calls"]))
        rec = {"acc": a["path_accuracy"], "k": k, "n": n,
               "excluded": a["stimuli_excluded_by_solvability_filter"],
               "iters": a["outer_loop_steps_per_inference"],
               "iters_total": a["outer_loop_steps_total"], "loop_spikes_pi": loop_pi,
               "n_loop_loci": sum(1 for kk in loci if kk.startswith(LOOP_PREFIX))}
        if arm == SPK:
            if "all_loci_spiking" not in a:
                errors.append("%s L%d %s: all_loci_spiking missing" % (tag, L, arm))
                return None
            rates = a.get("sidecar_rate_per_locus") or {}
            vals = [v for v in rates.values() if isinstance(v, (int, float))]
            recomputed = len(vals) == n_layers and all(0.0 < v < 1.0 for v in vals)
            if bool(a["all_loci_spiking"]) != recomputed:
                errors.append("%s L%d %s: all_loci_spiking=%r but sidecar_rate_per_locus gives %r"
                              % (tag, L, arm, a["all_loci_spiking"], recomputed))
            rec["all_loci_spiking"] = bool(a["all_loci_spiking"])
            rec["sidecar_rate_per_locus"] = rates
        out[arm] = rec
    r, s = out["rate"], out[SPK]
    if r["n"] != s["n"]:
        errors.append("%s L%d: n_scored differs between arms (rate %d, spiking %d)"
                      % (tag, L, r["n"], s["n"]))
    if r["excluded"] != s["excluded"]:
        errors.append("%s L%d: stimuli_excluded differs between arms (rate %d, spiking %d)"
                      % (tag, L, r["excluded"], s["excluded"]))
    return out


def load_artifact(idx, path, default_cap, cap_src, errors, warnings):
    try:
        doc = json.load(open(path))
    except (OSError, ValueError) as e:
        errors.append("input %d %s: unreadable (%s)" % (idx, path, e))
        return None
    tag = "input%d" % idx
    meta = {"index": idx, "path": path, "sha256": sha256(path), "mode": doc.get("mode"),
            "measured_at_head": doc.get("measured_at_head"),
            "torch_version": doc.get("torch_version"), "device": doc.get("device")}
    cfg = doc.get("config") or {}
    meta["config"] = cfg
    if doc.get("mode") != "real":
        errors.append("%s %s: mode=%r, not a real run" % (tag, path, doc.get("mode")))
    if not cfg.get("length_sweep"):
        errors.append("%s %s: config.length_sweep is not true" % (tag, path))
    if "per_seed" not in doc:
        errors.append("%s %s: no per_seed block" % (tag, path))
        return None
    if cfg.get("settle_tmax_override") is not None:
        meta["cap"], meta["cap_source"] = int(cfg["settle_tmax_override"]), "config.settle_tmax_override"
    else:
        meta["cap"] = default_cap
        meta["cap_source"] = "config.py default"
    cfg_seeds = [str(s) for s in cfg.get("seeds", [])]
    have = sorted(doc["per_seed"], key=int)
    if sorted(cfg_seeds, key=int) != have:
        errors.append("%s %s: config.seeds %s != per_seed keys %s" % (tag, path, cfg_seeds, have))
    lengths_by_seed = {}
    for s in have:
        ls = (doc["per_seed"][s].get("length_sweep") or {})
        lengths_by_seed[s] = sorted(int(k[1:]) for k in ls)
    all_len = sorted(set(L for v in lengths_by_seed.values() for L in v))
    for s, v in lengths_by_seed.items():
        if v != all_len:
            errors.append("%s %s: seed %s has lengths %s, others have %s" % (tag, path, s, v, all_len))
    if cfg.get("lengths_override"):
        want = sorted(int(x) for x in str(cfg["lengths_override"]).split(",") if x.strip())
        if want != all_len:
            errors.append("%s %s: config.lengths_override %s != lengths present %s"
                          % (tag, path, want, all_len))
    meta["seeds"] = [int(s) for s in have]
    meta["lengths"] = all_len
    n_layers = len(cfg.get("layers") or [])
    cells = {}
    for s in have:
        for L in lengths_by_seed[s]:
            c = check_cell("%s seed %s" % (tag, s), L, doc["per_seed"][s]["length_sweep"]["L%d" % L],
                           n_layers, errors)
            if c is not None:
                cells[(int(s), L)] = c
    meta["calibration"] = doc.get("calibration")
    return meta, cells


# main
def parse_list(s):
    return [int(x) for x in s.split(",") if x.strip()] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("artifacts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-mixed-head", action="store_true",
                    help="warn, don't fail, when measured_at_head / torch_version differ")
    ap.add_argument("--fit-lengths", default=None,
                    help="also fit slope, sign test and exponent over these lengths")
    # not inferred from the inputs: a whole missing file would go unnoticed
    ap.add_argument("--expect-seeds", required=True, help="seeds, comma separated")
    ap.add_argument("--expect-lengths", required=True, help="lengths, comma separated")
    ap.add_argument("--default-cap", type=int, default=None,
                    help="cap for jsons without settle_tmax_override")
    ap.add_argument("--cap-flag-frac", type=float, default=0.8)
    ap.add_argument("--note", default=None, help="free text, echoed in the report")
    ap.add_argument("--arm", default="A2", choices=["A2", "A3"],
                    help="spiking arm repair, reads spiking_all_loci_<arm>")
    a = ap.parse_args(argv)
    global ARMS, SPK
    SPK = "spiking_all_loci_" + a.arm
    ARMS = ("rate", SPK)

    errors, warnings = [], []
    st = t_selftest()
    if not st["pass"]:
        errors.append("t quantile self-test failed: worst abs error %g" % st["worst_abs_err"])

    if a.default_cap is not None:
        default_cap, cap_src = a.default_cap, "--default-cap"
    else:
        default_cap, cap_src = default_cap_from_code()
        if default_cap is None:
            print("cannot find src/mvbasnn/common/config.py for the default cap; pass --default-cap",
                  file=sys.stderr)
            return 2

    metas, versions = [], {}
    for i, p in enumerate(a.artifacts):
        if not os.path.exists(p):
            print("no such file: %s" % p, file=sys.stderr)
            return 2
        got = load_artifact(i, p, default_cap, cap_src, errors, warnings)
        if got is None:
            continue
        meta, cells = got
        metas.append(meta)
        for key, c in cells.items():
            versions.setdefault(key, []).append((i, c))

    # cross-input consistency
    heads = sorted(set(str(m["measured_at_head"]) for m in metas))
    torches = sorted(set(str(m["torch_version"]) for m in metas))
    devices = sorted(set(str(m["device"]) for m in metas))
    for name, vals in (("measured_at_head", heads), ("torch_version", torches)):
        if len(vals) > 1:
            msg = "inputs differ in %s: %s" % (name, vals)
            (warnings if a.allow_mixed_head else errors).append(
                msg + (" (allowed by --allow-mixed-head)" if a.allow_mixed_head else
                       " (pass --allow-mixed-head to accept)"))
    if len(devices) > 1:
        warnings.append("inputs differ in device: %s" % devices)
    for fld in ("layers", "heldout_n"):
        vals = sorted(set(json.dumps(m["config"].get(fld)) for m in metas))
        if len(vals) > 1:
            errors.append("inputs differ in config.%s: %s" % (fld, vals))
    cals = sorted(set(json.dumps(m["calibration"], sort_keys=True) for m in metas))
    if len(cals) > 1:
        errors.append("inputs differ in calibration block: %s" % cals)

    exp_seeds = sorted(parse_list(a.expect_seeds))
    exp_lengths = sorted(parse_list(a.expect_lengths))
    for L in exp_lengths:
        for s in exp_seeds:
            if (s, L) not in versions:
                errors.append("missing cell: seed %d length %d in every input" % (s, L))
    extra = sorted(set(k for k in versions if k[0] not in exp_seeds or k[1] not in exp_lengths))
    if extra:
        warnings.append("cells present but not expected, ignored: %s" % extra)

    cap_of = {m["index"]: m["cap"] for m in metas}
    name_of = {m["index"]: os.path.basename(m["path"]) for m in metas}

    # overlaps: same cell in more than one input
    overlaps = []
    for key in sorted(versions):
        vs = versions[key]
        if len(vs) < 2:
            continue
        for x in range(len(vs)):
            for y in range(x + 1, len(vs)):
                (i, ci), (j, cj) = vs[x], vs[y]
                row = {"seed": key[0], "length": key[1], "inputs": [i, j],
                       "caps": [cap_of[i], cap_of[j]]}
                for arm in ARMS:
                    row[arm] = {
                        "iters_total": [ci[arm]["iters_total"], cj[arm]["iters_total"]],
                        "acc": [ci[arm]["acc"], cj[arm]["acc"]],
                        "iterations_identical": ci[arm]["iters_total"] == cj[arm]["iters_total"],
                        "accuracy_identical": ci[arm]["acc"] == cj[arm]["acc"]}
                overlaps.append(row)
    overlap_summary = {}
    for row in overlaps:
        k = "L%d inputs %d->%d caps %d->%d" % (row["length"], row["inputs"][0], row["inputs"][1],
                                               row["caps"][0], row["caps"][1])
        d = overlap_summary.setdefault(k, {arm: {"seeds": [], "iterations_identical_all": True,
                                                 "accuracy_identical_all": True} for arm in ARMS})
        for arm in ARMS:
            d[arm]["seeds"].append(row["seed"])
            d[arm]["iterations_identical_all"] &= row[arm]["iterations_identical"]
            d[arm]["accuracy_identical_all"] &= row[arm]["accuracy_identical"]

    # merged view: later input wins
    merged = {k: vs[-1] for k, vs in versions.items()}
    rows = []
    complete_lengths = [L for L in exp_lengths if all((s, L) in merged for s in exp_seeds)]
    for L in complete_lengths:
        srcs = sorted(set(merged[(s, L)][0] for s in exp_seeds))
        if len(srcs) > 1:
            warnings.append("length %d draws its seeds from more than one input %s" % (L, srcs))
        caps = sorted(set(cap_of[i] for i in srcs))
        row = {"length": L, "sources": [name_of[i] for i in srcs], "source_inputs": srcs,
               "cap": caps[0] if len(caps) == 1 else caps,
               "seed_source": {str(s): merged[(s, L)][0] for s in exp_seeds}}
        for arm in ARMS:
            recs = [(s, merged[(s, L)][1][arm], cap_of[merged[(s, L)][0]]) for s in exp_seeds]
            K = sum(r["k"] for _, r, _ in recs)
            N = sum(r["n"] for _, r, _ in recs)
            fr = [r["iters"] / c for _, r, c in recs]
            ar = {"acc_per_seed": [r["acc"] for _, r, _ in recs],
                  "acc_mean": mean([r["acc"] for _, r, _ in recs]),
                  "n_per_seed": [r["n"] for _, r, _ in recs],
                  "excluded_per_seed": [r["excluded"] for _, r, _ in recs],
                  "pooled_k": K, "pooled_n": N, "pooled_wilson95": list(wilson(K, N)),
                  "iters_per_seed": [r["iters"] for _, r, _ in recs],
                  "iters_mean": mean([r["iters"] for _, r, _ in recs]),
                  "iters_frac_of_cap_per_seed": fr, "iters_frac_of_cap_max": max(fr),
                  "cap_flag": any(f > a.cap_flag_frac for f in fr)}
            if arm == SPK:
                ar["loop_spikes_pi_per_seed"] = [r["loop_spikes_pi"] for _, r, _ in recs]
                ar["loop_spikes_pi_mean"] = mean(ar["loop_spikes_pi_per_seed"])
                ar["all_loci_spiking_per_seed"] = [r["all_loci_spiking"] for _, r, _ in recs]
                ar["all_loci_spiking_every_seed"] = all(ar["all_loci_spiking_per_seed"])
            row[arm] = ar
        per_seed_ratio = [s_ / r_ for s_, r_ in zip(row[SPK]["iters_per_seed"],
                                                    row["rate"]["iters_per_seed"])]
        row["iter_ratio_spk_over_rate_of_means"] = row[SPK]["iters_mean"] / row["rate"]["iters_mean"]
        row["iter_ratio_per_seed"] = per_seed_ratio
        row["diff_per_seed"] = [x - y for x, y in zip(row[SPK]["acc_per_seed"],
                                                      row["rate"]["acc_per_seed"])]
        row["diff_mean"] = mean(row["diff_per_seed"])
        rows.append(row)

    def paired(lengths, label):
        sel = [r for r in rows if r["length"] in lengths]
        if len(sel) != len(lengths) or not sel:
            return {"label": label, "lengths": lengths, "available": False}
        per_seed_mean = [mean([r["diff_per_seed"][j] for r in sel]) for j in range(len(exp_seeds))]
        xs = [r["length"] for r in sel]
        out = {"label": label, "lengths": xs, "available": True,
               "per_seed_mean_diff": dict(zip([str(s) for s in exp_seeds], per_seed_mean)),
               "sign_test": sign_test(per_seed_mean),
               "slope_mean_diff_vs_length": ols(xs, [r["diff_mean"] for r in sel]),
               "loglog_exponent_loop_spikes": None,
               "mean_diff_nonnegative_at_every_length": all(r["diff_mean"] >= 0 for r in sel)}
        ys = [r[SPK]["loop_spikes_pi_mean"] for r in sel]
        if all(y > 0 for y in ys):
            out["loglog_exponent_loop_spikes"] = ols([math.log(x) for x in xs], [math.log(y) for y in ys])
        return out

    stats = [paired(complete_lengths, "all lengths analysed")]
    fit = parse_list(a.fit_lengths)
    if fit:
        stats.append(paired(fit, "--fit-lengths"))

    status = "FAIL" if errors else "PASS"
    result = {"status": status,
              "inputs": [{k: m[k] for k in ("index", "path", "sha256", "mode", "measured_at_head",
                                            "torch_version", "device", "cap", "cap_source",
                                            "seeds", "lengths")} for m in metas],
              "expected_seeds": exp_seeds, "expected_lengths": exp_lengths,
              "cap_flag_frac": a.cap_flag_frac, "t_quantile_selftest": st,
              "rows": rows, "paired": stats, "overlaps": overlaps,
              "overlap_summary": overlap_summary}
    if a.note:
        print("note: %s" % a.note)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")

    # plain-text report
    P = print
    P("inputs (later wins per cell)")
    for m in metas:
        P("  [%d] %s  head=%s torch=%s device=%s cap=%s seeds=%s lengths=%s"
          % (m["index"], os.path.basename(m["path"]), m["measured_at_head"], m["torch_version"],
             m["device"], m["cap"], m["seeds"], m["lengths"]))
        P("      cap source: %s" % m["cap_source"])
    P("t quantile self-test: worst |err| vs table %.2e over df %s -> %s"
      % (st["worst_abs_err"], sorted(T975_KNOWN), "ok" if st["pass"] else "FAIL"))
    P("")
    f3 = lambda v: " ".join("%.3f" % x for x in v)
    for r in rows:
        P("L=%-4d from %s  cap %s" % (r["length"], ",".join("[%d]" % i for i in r["source_inputs"]),
                                     r["cap"]))
        for arm in ARMS:
            x = r[arm]
            lbl = "rate" if arm == "rate" else "spk "
            P("  %s acc %s  mean %.4f  n %s  excl %s  Wilson(pooled %d/%d) [%.4f, %.4f]"
              % (lbl, f3(x["acc_per_seed"]), x["acc_mean"], x["n_per_seed"],
                 x["excluded_per_seed"], x["pooled_k"], x["pooled_n"], *x["pooled_wilson95"]))
            P("       iters %s  mean %.2f  max frac of cap %.3f%s"
              % (" ".join("%.2f" % v for v in x["iters_per_seed"]), x["iters_mean"],
                 x["iters_frac_of_cap_max"],
                 "  cap flag (> %.2f of cap)" % a.cap_flag_frac if x["cap_flag"] else ""))
            if arm == SPK:
                P("       loop spikes/inf %s  mean %s  all loci spiking every seed: %s"
                  % (" ".join("{:,.0f}".format(v) for v in x["loop_spikes_pi_per_seed"]),
                     "{:,.2f}".format(x["loop_spikes_pi_mean"]), x["all_loci_spiking_every_seed"]))
        P("  diff spk-rate %s  mean %+.4f   iter ratio spk/rate (of means) %.4f  per seed %s"
          % (" ".join("%+.3f" % v for v in r["diff_per_seed"]), r["diff_mean"],
             r["iter_ratio_spk_over_rate_of_means"], f3(r["iter_ratio_per_seed"])))
    P("")
    for s in stats:
        P("paired over %s: %s" % (s["label"], s["lengths"]))
        if not s["available"]:
            P("  not available: not every requested length is complete")
            continue
        P("  per-seed mean diff %s" % " ".join("s%s %+.5f" % kv for kv in s["per_seed_mean_diff"].items()))
        sg = s["sign_test"]
        P("  sign test: %d positive, %d negative, %d zero; two-sided p = %.4f"
          % (sg["positive"], sg["negative"], sg["zero"], sg["p_two_sided"]))
        P("  five-seed mean diff non-negative at every length: %s" % s["mean_diff_nonnegative_at_every_length"])
        sl = s["slope_mean_diff_vs_length"]
        if sl:
            P("  slope of mean diff vs length: %+.6f per cell, 95%% CI [%+.6f, %+.6f] (df %d, t %.4f)%s"
              % (sl["slope"], sl["ci95"][0], sl["ci95"][1], sl["df"], sl["t975"],
                 "  contains 0" if sl["ci_contains_zero"] else "  excludes 0"))
        ex = s["loglog_exponent_loop_spikes"]
        if ex:
            P("  log-log exponent of loop spikes/inf: %.4f, 95%% CI [%.4f, %.4f] (df %d)"
              % (ex["slope"], ex["ci95"][0], ex["ci95"][1], ex["df"]))
    if overlap_summary:
        P("")
        P("same cell in more than one input")
        for k, d in overlap_summary.items():
            for arm in ARMS:
                P("  %s %-4s seeds %s: iterations identical %s, accuracy identical %s"
                  % (k, "rate" if arm == "rate" else "spk", d[arm]["seeds"],
                     d[arm]["iterations_identical_all"], d[arm]["accuracy_identical_all"]))
    P("")
    for w in warnings:
        P("WARNING: %s" % w)
    for e in errors:
        P("ERROR: %s" % e)
    P("status %s  (%d error(s), %d warning(s))  -> %s" % (status, len(errors), len(warnings), a.out))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
