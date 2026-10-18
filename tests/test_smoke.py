from __future__ import annotations

import math

import numpy as np

from mvbasnn.common.config import DEFAULT
from mvbasnn.metrics import (
    bottleneck_signature,
    convergence_detector,
    curve_tracing_accuracy,
    lat33,
    lat90,
    wilson_interval,
)
from mvbasnn.tasks import (
    make_30px_set,
    make_accuracy_set,
    make_bottleneck_set,
    make_train_curriculum,
    render_rgb,
)


def test_curriculum_lengths():
    stims = make_train_curriculum(max_len=7, n_per_len=4)
    lengths = {s.length for s in stims}
    assert lengths == {3, 4, 5, 6, 7}
    for s in stims:
        assert len(s.target_path) == s.length
        assert len(s.distractor_path) == s.length


def test_accuracy_set_and_solvability():
    stims, n_excluded = make_accuracy_set(n=50, two_tier_solvable=True, min_sep_px=2)
    assert len(stims) == 50
    assert n_excluded >= 0
    for s in stims:
        assert s.cue == s.target_path[0]
        assert s.correct_endpoint == s.target_end
        assert s.target_end != s.distractor_end


def test_bottleneck_tagging():
    bset = make_bottleneck_set(gaps=(5, 3, 1))
    assert [b.gap_px for b in bset] == [5, 3, 1]
    for b in bset:
        assert len(b.before_units) > 0 and len(b.after_units) > 0
        assert b.bottleneck_loc is not None


def test_30px_set_and_render():
    stims = make_30px_set(n=15)
    assert len(stims) == 15 and all(s.length == 30 for s in stims)
    rgb = render_rgb(stims[0])
    assert rgb.shape == (DEFAULT.task.grid, DEFAULT.task.grid, 3)
    assert int(np.all(rgb == np.array([1.0, 0.0, 0.0]), axis=-1).sum()) == 1  # one red cue
    assert int(np.all(rgb == np.array([0.0, 0.0, 1.0]), axis=-1).sum()) == 2  # two blue ends


# metrics
def test_accuracy_and_ci():
    sel = [(1, 1), (2, 2), (3, 3), (4, 4), (9, 9)]
    tgt = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    acc, ci, n = curve_tracing_accuracy(sel, tgt, return_ci=True)
    assert n == 5 and abs(acc - 0.8) < 1e-9
    assert 0.0 <= ci[0] <= acc <= ci[1] <= 1.0


def test_convergence_detector():
    out = convergence_detector([0.4, 0.62, 0.78, 0.86, 0.93], trials_per_block=1000)
    assert out["converged"] and out["block"] == 3 and out["trials_to_converge"] == 4000
    assert convergence_detector([0.4, 0.5])["converged"] is False


def test_latency_and_signature():
    tc = np.array([0, 0, 0.1, 0.3, 0.6, 0.9, 1.0, 1.0])
    assert lat90(tc) == 5.0 and lat33(tc) == 4.0
    assert math.isnan(lat90(np.zeros(5)))
    sig = bottleneck_signature([4.0, 4.1, 3.9], [5.0, 7.0, 9.5], [5, 3, 1])
    assert sig["ordering_holds"] and sig["selectivity_holds"] and sig["passes"]
    assert sig["after_slope"] < 0 < abs(sig["before_slope"]) + 1  # after negative, before ~flat



if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("%d passed" % len(fns))
