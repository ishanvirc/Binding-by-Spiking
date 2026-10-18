# staircase levels r_k(beta), plus r* copied from plane_data.json
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ART = os.path.join(REPO, "results")
PLANE = os.path.join(ART, "plane_refinement", "plane_data.json")
OUT = os.path.join(ART, "plane_refinement", "staircase_data.json")
# LIF defaults from src/mvbasnn/rate_loop/loop_neuron.py (lif_v_threshold, lif_n_steps)
VTH, TSUB = 0.5, 6
CURVE_BETAS = [0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]


def spikes(drive, beta):
    # strict >, reset by subtraction
    u, s, n = 0.0, 0, 0
    for _ in range(TSUB):
        u = beta * u + drive - s * VTH
        s = 1 if u > VTH else 0
        n += s
    return n


def i_min(beta):
    # smallest constant drive giving one spike in the window
    return VTH / TSUB if beta == 1 else VTH * (1 - beta) / (1 - beta ** TSUB)


def r_k(beta, k):
    # r_k = I_k / I_min, I_k the least drive giving at least k spikes; bisection on the ratio
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if spikes(mid * i_min(beta), beta) >= k:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    levels = []
    print("levels r_k(beta), k = 1..6")
    print("beta   " + "  ".join("k=%d   " % k for k in range(1, 7)))
    for b in CURVE_BETAS:
        row = [r_k(b, k) for k in range(1, 7)]
        levels.append({"beta": b, "r_k": [round(x, 4) for x in row]})
        print("%-6g " % b + "  ".join("%.4f" % x for x in row))
    # r* and brackets as computed for plane_data
    with open(PLANE) as f:
        rows = json.load(f)["rows"]
    crossings = []
    print("\ncrossings r* and brackets")
    for r in rows:
        crossings.append({"beta": r["beta"], "r_star": r["r_star"], "bracket_low_exclusive": r["bracket_low_exclusive"],
                          "bracket_high_inclusive": r["bracket_high_inclusive"], "n_points": r["n_points"], "indeterminate": r["indeterminate"]})
        print("beta %-5g r* = %.4f  bracket (%g, %g]" % (r["beta"], r["r_star"], r["bracket_low_exclusive"], r["bracket_high_inclusive"]))
    with open(OUT, "w") as f:
        json.dump({"unit": {"V_th": VTH, "T_sub": TSUB},
                   "levels": levels, "crossings": crossings,
                   "sources": ["src/mvbasnn/rate_loop/loop_neuron.py",
                               "results/plane_refinement/plane_data.json"]},
                  f, indent=1)
    print("\nwrote", os.path.relpath(OUT, REPO).replace(os.sep, "/"))


if __name__ == "__main__":
    main()
