# (beta, r) plane from the phase records, one row per beta: r*, its bracket, every point
# A and B plus plane_refinement/D*; C (the gain sweep at beta 0.25) left out
import collections, glob, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = os.path.join(REPO, "results")
DDIR = os.path.join(ART, "plane_refinement")


def load(path, phase):
    with open(path) as f:
        d = json.load(f)
    return [dict(phase=phase, beta=round(p["beta"], 4), r=round(p["ratio_nominal"], 4), wins=p["strict_wins_total"],
                 n=p["n_total"]) for p in d["points"]]


def verdict(w, n):
    # 360 / 240 of 600
    f = w / n
    return "pass" if f >= 0.60 else ("fail" if f <= 0.40 else "indeterminate")


def main():
    pts = load(os.path.join(ART, "beta_r_plane_A.json"), "A") + load(os.path.join(ART, "beta_r_plane_B.json"), "B")
    dfiles = sorted(glob.glob(os.path.join(DDIR, "beta_r_plane_D*.json")))
    for f in dfiles:
        pts += load(f, os.path.basename(f).split("_")[-1].split(".")[0])
    rows = collections.defaultdict(dict)
    for p in pts:
        rows[p["beta"]][p["r"]] = p
    out_rows, counts = [], collections.Counter()
    zeros = mids = 0
    for b in sorted(rows):
        r = sorted(rows[b].items())
        # r*: first adjacent pair whose win fraction rises through 0.5, linear interpolation
        x, pair = None, None
        for (r0, p0), (r1, p1) in zip(r, r[1:]):
            f0, f1 = p0["wins"] / p0["n"], p1["wins"] / p1["n"]
            if f0 < 0.5 <= f1:
                x = r0 + (r1 - r0) * (0.5 - f0) / (f1 - f0); pair = [(r0, p0["wins"]), (r1, p1["wins"])]; break
        # bracket: (highest failing ratio, lowest passing ratio]
        fails = [v for v, p in r if verdict(p["wins"], p["n"]) == "fail"]
        passes = [v for v, p in r if verdict(p["wins"], p["n"]) == "pass"]
        indet = [v for v, p in r if verdict(p["wins"], p["n"]) == "indeterminate"]
        out_rows.append(dict(beta=b, n_points=len(r), r_star=(round(x, 4) if x is not None else None),
                             interpolated_between=pair, bracket_low_exclusive=(max(fails) if fails else None),
                             bracket_high_inclusive=(min(passes) if passes else None), indeterminate=indet,
                             points=[dict(r=v, wins=p["wins"], n=p["n"], phase=p["phase"], verdict=verdict(p["wins"], p["n"])) for v, p in r]))
        for v, p in r:
            vd = verdict(p["wins"], p["n"]); counts[vd] += 1
            if vd == "fail":
                zeros += (p["wins"] == 0); mids += (1 <= p["wins"] <= 203)
    summary = dict(n_points=sum(counts.values()), n_rows=len(out_rows), **counts, failures_at_zero=zeros,
                   failures_with_1_to_203=mids,
                   phase_files=[os.path.relpath(f, REPO).replace(os.sep, "/") for f in dfiles])
    doc = dict(summary=summary, rows=out_rows)
    out = os.path.join(DDIR, "plane_data.json")
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(summary))
    for row in out_rows:
        print("beta %-5g n %2d  r* %s  bracket (%s, %s]  indeterminate %s" % (row["beta"], row["n_points"], row["r_star"], row["bracket_low_exclusive"], row["bracket_high_inclusive"], row["indeterminate"]))
    print("wrote", os.path.relpath(out, REPO).replace(os.sep, "/"))


if __name__ == "__main__":
    main()
