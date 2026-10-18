# curve-tracing stimuli as in mollard 2026. red cue on the target, blue on both far ends
from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from ..common.config import DEFAULT, TaskConfig
from ..common.seeding import make_rng

Coord = Tuple[int, int]

_NEIGHBORS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# 4-connected growth like the ref make_curves; the ff pretrain's straight label relies on it
_NEIGHBORS4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]

_BG = (0.0, 0.0, 0.0)
# bodies green (ch1) as in the ref draw_stimulus. white would put every body pixel in ch0 too and the net
# can't find the cue, drops to chance
_CURVE = (0.0, 1.0, 0.0)
_RED = (1.0, 0.0, 0.0)
_BLUE = (0.0, 0.0, 1.0)


@dataclass
class Stimulus:
    grid: int
    target_path: List[Coord]
    distractor_path: List[Coord]
    cue: Coord  # red, start of the target
    target_end: Coord  # blue, the answer
    distractor_end: Coord  # blue, the foil
    length: int
    kind: str = "curve"  # "curve" | "bottleneck" | "gen30"
    gap_px: Optional[int] = None
    bottleneck_loc: Optional[Coord] = None
    before_units: List[Coord] = field(default_factory=list)  # target pixels before the pinch
    after_units: List[Coord] = field(default_factory=list)

    @property
    def correct_endpoint(self) -> Coord:
        return self.target_end

    @property
    def blue_options(self) -> List[Coord]:
        return [self.target_end, self.distractor_end]


def _halo(pixels: Set[Coord]) -> Set[Coord]:
    # 4-neighbour halo. curves may not share an edge, corner contact is fine (as in the ref)
    out: Set[Coord] = set()
    for (r, c) in pixels:
        for dr, dc in _NEIGHBORS4:
            out.add((r + dr, c + dc))
    return out


def _grow_path(
    rng: np.random.Generator,
    grid: int,
    length: int,
    blocked: Set[Coord],
    max_tries: int = 400,
) -> Optional[List[Coord]]:
    # self-avoiding 4-connected path of length px, off blocked and its halo, no self edge-touch. None if nothing fits
    blocked_halo = blocked | _halo(blocked)
    for _ in range(max_tries):
        start = (int(rng.integers(0, grid)), int(rng.integers(0, grid)))
        if start in blocked_halo:
            continue
        path = [start]
        occ: Set[Coord] = {start}
        ok = True
        for _step in range(length - 1):
            r, c = path[-1]
            prev = path[-2] if len(path) >= 2 else None
            occ_halo = _halo(occ - {(r, c)})  # earlier pixels' halo
            cand: List[Coord] = []
            order = list(range(4))
            rng.shuffle(order)
            for idx in order:
                dr, dc = _NEIGHBORS4[idx]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < grid and 0 <= nc < grid):
                    continue
                p = (nr, nc)
                if p in occ or p in blocked_halo or p in occ_halo:
                    continue
                if p == prev:
                    continue
                cand.append(p)
            if not cand:
                ok = False
                break
            path.append(cand[0])
            occ.add(cand[0])
        if ok and len(path) == length:
            return path
    return None


def _make_two_curves(
    rng: np.random.Generator, grid: int, length: int, max_attempts: int = 60
) -> Optional[Tuple[List[Coord], List[Coord]]]:
    for _ in range(max_attempts):
        target = _grow_path(rng, grid, length, blocked=set())
        if target is None:
            continue
        distractor = _grow_path(rng, grid, length, blocked=set(target))
        if distractor is None:
            continue
        return target, distractor
    return None


def make_curve_stimulus(
    rng: np.random.Generator, length: int, grid: int = DEFAULT.task.grid, kind: str = "curve"
) -> Stimulus:
    curves = _make_two_curves(rng, grid, length)
    if curves is None:
        raise RuntimeError(
            f"failed to place two non-touching curves of length {length} on a {grid}x{grid} grid"
        )
    target, distractor = curves
    return Stimulus(
        grid=grid,
        target_path=target,
        distractor_path=distractor,
        cue=target[0],
        target_end=target[-1],
        distractor_end=distractor[-1],
        length=length,
        kind=kind,
    )


def min_curve_separation(stim: Stimulus) -> int:
    # chebyshev, over all target x distractor pairs
    t = np.asarray(stim.target_path)
    d = np.asarray(stim.distractor_path)
    dr = np.abs(t[:, None, 0] - d[None, :, 0])
    dc = np.abs(t[:, None, 1] - d[None, :, 1])
    cheb = np.maximum(dr, dc)
    return int(cheb.min())


def is_two_tier_solvable(stim: Stimulus, min_sep_px: int = 2) -> bool:
    # proxy for "the two coarsest tiers can tell the curves apart"
    # TODO tie min_sep_px to the pooling rf sizes, 2 is a placeholder
    return min_curve_separation(stim) >= min_sep_px


def make_train_curriculum(
    max_len: int = DEFAULT.task.curriculum_max_len,
    min_len: int = DEFAULT.task.curriculum_min_len,
    n_per_len: int = 64,
    grid: int = DEFAULT.task.grid,
    seed: int = 0,
) -> List[Stimulus]:
    rng = make_rng(seed)
    out: List[Stimulus] = []
    for length in range(min_len, max_len + 1):
        for _ in range(n_per_len):
            out.append(make_curve_stimulus(rng, length, grid, kind="curve"))
    return out


def make_accuracy_set(
    n: int = DEFAULT.task.n_test_trials,
    two_tier_solvable: bool = True,
    min_len: int = DEFAULT.task.curriculum_min_len,
    max_len: int = DEFAULT.task.curriculum_max_len,
    min_sep_px: int = 2,
    grid: int = DEFAULT.task.grid,
    seed: int = 1,
) -> Tuple[List[Stimulus], int]:
    # held-out set, lengths 3-7. trials failing is_two_tier_solvable are redrawn and counted in n_excluded
    rng = make_rng(seed)
    out: List[Stimulus] = []
    n_excluded = 0
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > 50 * n + 1000:
            raise RuntimeError("accuracy set did not fill; loosen the filter")
        length = int(rng.integers(min_len, max_len + 1))
        stim = make_curve_stimulus(rng, length, grid, kind="curve")
        if two_tier_solvable and not is_two_tier_solvable(stim, min_sep_px):
            n_excluded += 1
            continue
        out.append(stim)
    return out, n_excluded


def make_bottleneck_set(
    gaps: Sequence[int] = DEFAULT.task.bottleneck_gaps_px,
    curve_len: int = 24,
    grid: int = DEFAULT.task.grid,
    seed: int = 2,
    placement_seed: Optional[int] = None,
    approach_angle_deg: Optional[float] = None,
) -> List[Stimulus]:
    # one trial per gap, curves pinch to gap px at one column. placement_seed None = centred, angle None = 45 deg
    # TODO seed is unused, kept for the signature
    out: List[Stimulus] = []
    if placement_seed is None:
        c0 = (grid - curve_len) // 2
        cb_idx = curve_len // 2
        r_t = grid // 2
    else:
        prng = make_rng(int(placement_seed))  # separate from seed
        c0 = int(prng.integers(0, (grid - curve_len) + 1))
        lo = max(2, curve_len // 4)
        hi = min(curve_len - 3, (3 * curve_len) // 4)
        cb_idx = int(prng.integers(lo, hi + 1))  # both populations non-empty
        max_sep = int(max(gaps)) + max(cb_idx, curve_len - 1 - cb_idx)
        r_hi = grid - 1 - max_sep  # room for the widest distractor excursion
        r_lo = max(1, r_hi - 6)
        r_t = int(prng.integers(r_lo, r_hi + 1)) if r_hi >= r_lo else max(1, r_hi)
    if approach_angle_deg is None:
        slope: Optional[float] = None  # unit slope, integer exact
    else:
        _a = float(approach_angle_deg)
        if not (0.0 < _a < 90.0):
            raise ValueError(
                f"approach_angle_deg must be in (0, 90); got {_a}, tan diverges at 90"
            )
        slope = math.tan(math.radians(_a))
    cols = list(range(c0, c0 + curve_len))
    c_b = cols[cb_idx]
    for gap in gaps:
        # distractor below the target, sep(c) = gap + |c - c_b|, capped to stay on grid
        target = [(r_t, c) for c in cols]
        distractor: List[Coord] = []
        for c in cols:
            if slope is None:
                sep = gap + abs(c - c_b)
            else:
                sep = gap + int(round(slope * abs(c - c_b)))
            r_d = min(r_t + sep, grid - 1)
            distractor.append((r_d, c))
        before = [(r_t, c) for c in cols if c < c_b]
        after = [(r_t, c) for c in cols if c > c_b]
        out.append(
            Stimulus(
                grid=grid,
                target_path=target,
                distractor_path=distractor,
                cue=target[0],
                target_end=target[-1],
                distractor_end=distractor[-1],
                length=curve_len,
                kind="bottleneck",
                gap_px=int(gap),
                bottleneck_loc=(r_t, c_b),
                before_units=before,
                after_units=after,
            )
        )
    return out


def make_30px_set(
    n: int = DEFAULT.task.gen_n, grid: int = DEFAULT.task.grid, seed: int = 3
) -> List[Stimulus]:
    # generalization test, 15 curves of length 30
    rng = make_rng(seed)
    return [make_curve_stimulus(rng, DEFAULT.task.gen_len, grid, kind="gen30") for _ in range(n)]


def render_rgb(stim: Stimulus) -> np.ndarray:
    img = np.zeros((stim.grid, stim.grid, 3), dtype=np.float32)
    for (r, c) in stim.target_path:
        img[r, c] = _CURVE
    for (r, c) in stim.distractor_path:
        img[r, c] = _CURVE
    img[stim.target_end] = _BLUE
    img[stim.distractor_end] = _BLUE
    img[stim.cue] = _RED
    return img


# oriented render (lamme 1995 style texture curve). each cell is an elem_px block with a 3 px line,
# body at theta_fig, ground random other orientation
_N_ORIENT = 4


def _oriented_offsets(orient: int, elem_px: int) -> List[Coord]:
    # 0 horizontal, 1 45deg, 2 vertical, 3 135deg. needs elem_px >= 5 for a 1 px margin.
    # centre pixel always lit so a block-centre read lands on the element
    c = elem_px // 2
    if orient == 0:
        return [(c, c - 1), (c, c), (c, c + 1)]
    if orient == 1:
        return [(c + 1, c - 1), (c, c), (c - 1, c + 1)]
    if orient == 2:
        return [(c - 1, c), (c, c), (c + 1, c)]
    return [(c - 1, c - 1), (c, c), (c + 1, c + 1)]


def _stim_salt(stim: Stimulus) -> int:
    # stimulus-stable seed for the ground orientation draw
    cr, cc = stim.cue
    return (cr * 131 + cc * 97 + stim.length * 31 + stim.grid * 7) & 0x7FFFFFFF


def render_oriented(stim: Stimulus, elem_px: Optional[int] = None, theta_fig: int = 0) -> np.ndarray:
    # (grid*elem_px, grid*elem_px, 3). body and ground green, cue a red theta_fig element, endpoints blue
    if elem_px is None:
        elem_px = DEFAULT.task.elem_px
    g = stim.grid
    H = g * elem_px
    img = np.zeros((H, H, 3), dtype=np.float32)
    rng = np.random.default_rng(_stim_salt(stim))
    body = set(stim.target_path) | set(stim.distractor_path)
    markers = {stim.cue: _RED, stim.target_end: _BLUE, stim.distractor_end: _BLUE}
    offs = [_oriented_offsets(o, elem_px) for o in range(_N_ORIENT)]
    other = [o for o in range(_N_ORIENT) if o != theta_fig]  # ground orientations
    for r in range(g):
        for c in range(g):
            cell = (r, c)
            if cell in markers:
                orient, color = theta_fig, markers[cell]
            elif cell in body:
                orient, color = theta_fig, _CURVE
            else:  # ground
                orient, color = int(other[int(rng.integers(0, _N_ORIENT - 1))]), _CURVE
            for (dr, dc) in offs[orient]:
                img[r * elem_px + dr, c * elem_px + dc] = color
    return img


# render-mode dispatch, 'luminance' is plain render_rgb
_RENDER_MODE = DEFAULT.task.render
_RENDER_ELEM_PX = DEFAULT.task.elem_px


def set_render_mode(mode: str, elem_px: Optional[int] = None) -> None:
    global _RENDER_MODE, _RENDER_ELEM_PX
    assert mode in ("luminance", "oriented"), f"unknown render mode {mode!r}"
    _RENDER_MODE = mode
    if elem_px is not None:
        _RENDER_ELEM_PX = int(elem_px)


@contextmanager
def active_render(mode: str, elem_px: Optional[int] = None):
    # restores the prior mode on exit
    global _RENDER_MODE, _RENDER_ELEM_PX
    prev = (_RENDER_MODE, _RENDER_ELEM_PX)
    set_render_mode(mode, elem_px)
    try:
        yield
    finally:
        _RENDER_MODE, _RENDER_ELEM_PX = prev


def active_elem_px() -> int:
    # 1 under luminance, elem_px under oriented
    return _RENDER_ELEM_PX if _RENDER_MODE == "oriented" else 1


def compute_grid(geometry_grid: int) -> int:
    return geometry_grid * active_elem_px()


def render(stim: Stimulus) -> np.ndarray:
    if _RENDER_MODE == "oriented":
        return render_oriented(stim, _RENDER_ELEM_PX)
    return render_rgb(stim)


# geometry <-> compute grid, shared by crit1 and crit2 scoring
def argmax_to_geometry(flat_idx: int, compute_grid_size: int, elem_px: int = 1) -> Coord:
    pr, pc = divmod(int(flat_idx), int(compute_grid_size))
    return (pr // elem_px, pc // elem_px)


def cell_to_block_center(unit: Coord, elem_px: int = 1) -> Coord:
    # (5r+2, 5c+2) at elem_px 5
    r, c = unit
    return (r * elem_px + elem_px // 2, c * elem_px + elem_px // 2)


def _ascii_preview(stim: Stimulus) -> str:
    grid = stim.grid
    chars = [["." for _ in range(grid)] for _ in range(grid)]
    for (r, c) in stim.target_path:
        chars[r][c] = "o"
    for (r, c) in stim.distractor_path:
        chars[r][c] = "x"
    chars[stim.target_end[0]][stim.target_end[1]] = "B"
    chars[stim.distractor_end[0]][stim.distractor_end[1]] = "b"
    chars[stim.cue[0]][stim.cue[1]] = "R"
    return "\n".join("".join(row) for row in chars)


def _demo() -> None:
    rng = make_rng(0)
    s = make_curve_stimulus(rng, length=7)
    print("grid %d len %d cue %s target_end %s distractor_end %s" % (s.grid, s.length, s.cue, s.target_end, s.distractor_end))
    print("min separation %d px, two_tier_solvable %s" % (min_curve_separation(s), is_two_tier_solvable(s)))
    print(_ascii_preview(s))
    print()
    bset = make_bottleneck_set()
    for b in bset:
        print("gap %dpx before %d after %d loc %s" % (b.gap_px, len(b.before_units), len(b.after_units), b.bottleneck_loc))
    rgb = render_rgb(s)
    n_red = int(np.all(rgb == np.array(_RED), axis=-1).sum())
    n_blue = int(np.all(rgb == np.array(_BLUE), axis=-1).sum())
    print("\nrender_rgb %s %s, red %d (expect 1) blue %d (expect 2)" % (rgb.shape, rgb.dtype, n_red, n_blue))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="curve-tracing stimulus generator")
    parser.add_argument("--demo", action="store_true", help="print a demo stimulus")
    args = parser.parse_args()
    if args.demo:
        _demo()
    else:
        parser.print_help()
