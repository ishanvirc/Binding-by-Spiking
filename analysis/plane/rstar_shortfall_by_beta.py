# r* per beta from the phase grid: only known to lie in (highest FAIL, lowest PASS above it], the grid can't do better
# ceiling: max reachable by gain = V_th/S, S >= median
import json
import os
import sys

ARTS = ["results/beta_r_plane_A.json",
        "results/beta_r_plane_B.json",
        "results/beta_r_plane_C.json"]
OUT = "results/rstar_shortfall_by_beta.json"
T_SUB = 6


def load_points():
    pts = []
    for a in ARTS:
        d = json.load(open(a))
        for p in d.get("points", []):
            n = p.get("n_total") or 0
            pts.append({"beta": p["beta"], "ratio": p["ratio_nominal"],
                        "verdict": p["verdict"],
                        "frac": (p.get("strict_wins_total") or 0) / n if n else 0.0})
    assert_unique_coordinates(pts)
    return pts


def assert_unique_coordinates(pts):
    # strict filter vs half-open bracket only agree with one point per (beta, ratio)
    seen = {}
    for q in pts:
        key = (q["beta"], q["ratio"])
        if key in seen:
            raise AssertionError(
                "duplicate point beta=%r ratio=%r (%r, %r)" % (q["beta"], q["ratio"], seen[key], q["verdict"]))
        seen[key] = q["verdict"]
    return pts


def brackets_from(pts):
    out = {}
    for b in sorted({p["beta"] for p in pts}):
        fails = [p["ratio"] for p in pts if p["beta"] == b and p["verdict"] == "FAIL"]
        if not fails:
            continue
        hi = max(fails)
        ps = [p["ratio"] for p in pts if p["beta"] == b and p["verdict"] == "PASS" and p["ratio"] > hi]
        if ps:
            out[b] = (hi, min(ps))
    return out


def indeterminate_inside(pts, beta, lo, hi):
    # listed in the output; they don't move the bracket
    return sorted(p["ratio"] for p in pts
                  if p["beta"] == beta and p["verdict"] not in ("PASS", "FAIL")
                  and lo < p["ratio"] < hi)


def ceiling(beta, t_sub=T_SUB):
    if beta >= 1.0:
        return float(t_sub)
    return (1.0 - beta ** t_sub) / (1.0 - beta)


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(root)
    pts = load_points()
    br = brackets_from(pts)
    print("%d scored points across %d artifacts; %d betas bracketed\n" % (len(pts), len(ARTS), len(br)))

    lo_b, hi_b = min(br), max(br)

    rows = []
    print("%-7s %-18s %-10s %-22s" % ("beta", "r* bracket", "ceiling", "shortfall r*/ceiling"))
    for b in sorted(br):
        lo, hi = br[b]
        c = ceiling(b)
        ind = indeterminate_inside(pts, b, lo, hi)
        rows.append({"beta": b, "r_star_bracket_low_exclusive": lo, "r_star_bracket_high_inclusive": hi,
                     "ceiling": c, "shortfall_low": lo / c, "shortfall_high": hi / c,
                     "family_can_reach_frontier": hi <= c,
                     "n_indeterminate_inside_bracket": len(ind),
                     "indeterminate_ratios_inside_bracket": ind})
        print("%-7s (%.1f, %.1f]%6s %-10.4f %.3fx - %.3fx%s%s"
              % (b, lo, hi, "", c, lo / c, hi / c, "" if hi > c else "   ceiling clears it",
                 "   [indeterminate inside: %s]" % (ind,) if ind else ""))

    doc = {"t_sub": T_SUB, "sources": ARTS, "n_points": len(pts),
           "n_indeterminate_inside_brackets": sum(r["n_indeterminate_inside_bracket"] for r in rows),
           "per_beta": rows}
    if "--write" not in sys.argv:
        ref = json.load(open(OUT))
        same = ref.get("per_beta") == doc["per_beta"]
        print("\nper_beta %s the tracked %s (--write to overwrite)"
              % ("equals" if same else "differs from", OUT))
        return 0 if same else 1
    with open(OUT, "w", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    print("\n-> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
