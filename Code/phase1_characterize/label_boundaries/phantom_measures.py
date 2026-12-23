#!/usr/bin/env python3
"""How well do the measures on the masks return a known geometry? Tubes of known width, narrowing, and gap.

    python phantom_measures.py --out phantom_measures.csv [--scenes 720] [--workers 3]

Each scene is a straight vessel in two labels that meet halfway. Its width, ellipse, narrowing, gap, tilt against the body axis, voxel size, and position on
the grid are drawn from a Latin hypercube, so every property covers its whole range independently of the others:

width 8 to 20 mm, longer over shorter diameter 1 to 1.8, narrowing 0 to 75%, tilt 0 to 60 degrees in any direction, voxels of 0.5 to 1.5 mm in the plane and
1 to 5 mm along the body. A third of the scenes have a gap of 0.5 to 10 mm between the labels and no narrowing.

Compared with the truth: the smallest diameter near the junction and the narrowing (examination_measures.py), the largest ball that passes from one label
to the other, the gap, and the connection. The size of the ball rests on distances between the centers of voxels.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import label_experiment as LE  # noqa: E402

EM2 = LE.EM2
SEED, HALF_MM, FLAT_MM, SHOULDER_MM, SIDE_MM = 20261223, 95.0, 6.0, 8.0, 34.0
RANGES = {"width_mm": (8, 20), "ratio": (1, 1.8), "narrowing_pct": (0, 75), "gap_mm": (0.5, 10), "tilt": (0, 60), "turn": (0, 360), "roll": (0, 180), "plane_mm": (0.5, 1.5), "slice_mm": (1, 5),
          "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)}
NAMES = LE.VESSELS["left_vein"]
Scene = namedtuple("Scene", RANGES)


def scenes(n):
    unit = qmc.LatinHypercube(d=len(RANGES), seed=SEED).random(n)
    d = pd.DataFrame({k: low + unit[:, j] * (high - low) for j, (k, (low, high)) in enumerate(RANGES.items())})
    gapped = np.arange(n) % 3 == 2
    d.loc[gapped, "narrowing_pct"], d.loc[~gapped, "gap_mm"] = 0.0, 0.0
    return d


def turn(tilt, about, roll):
    a, b, c = np.radians((tilt, about, roll))
    rz = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])   # noqa: E731
    return rz(b) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ rz(c)


def draw(r):
    """The label map and its affine. The axis of the vessel passes the origin, where the labels meet."""
    step = np.array([r.plane_mm, r.plane_mm, r.slice_mm])
    frame = turn(r.tilt, r.turn, r.roll)
    reach = np.abs(frame[:, 2]) * HALF_MM + SIDE_MM / 2
    n = np.ceil(reach / step).astype(int)
    grid = np.meshgrid(*[(np.arange(-k, k + 1) + shift) * s for k, s, shift in zip(n, step, (r.x, r.y, r.z))], indexing="ij")
    u, v, s = (sum(frame[k, j] * grid[k] for k in range(3)) for j in range(3))
    part = np.clip((np.abs(s) - FLAT_MM / 2) / SHOULDER_MM, 0, 1)
    width = r.width_mm * (1 - r.narrowing_pct / 100 * (1 - part))
    inside = ((u / np.sqrt(r.ratio)) ** 2 + (v * np.sqrt(r.ratio)) ** 2 <= (width / 2) ** 2) & (np.abs(s) <= HALF_MM) & (np.abs(s) >= r.gap_mm / 2)
    labels = np.where(inside, np.where(s > 0, LE.INDEX[NAMES[0]], LE.INDEX[NAMES[1]]), 0).astype(np.uint8)
    return labels, np.diag([*step, 1.0])


def one(task):
    number, r = task
    labels, affine = draw(r)
    spacing = tuple(np.diag(affine)[:3])
    masks = [labels == LE.INDEX[n] for n in NAMES]
    out = {"scene": number, **r._asdict(), "true_smallest_mm": r.width_mm * (1 - r.narrowing_pct / 100), "true_ball_mm": 0.0 if r.gap_mm else r.width_mm * (1 - r.narrowing_pct / 100) / np.sqrt(r.ratio)}
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    union = masks[0] | masks[1]
    ball = EM2.GC.bottleneck_radius(a, b, union, spacing)
    out.update(ball_mm=0.0 if np.isnan(ball) else 2 * ball, measured_gap_mm=EM2.bridging_gap(union, a, b, spacing)[0], largest_step_mm=max(spacing))
    q = LE.diameter(labels, affine, NAMES)
    out.update(disconnected=q.get("class26") == "disconnected", smallest_mm=q.get("minimum_d_mm"), distal_mm=q.get("reference_d_mm"), measured_narrowing_pct=q.get("narrowing_pct"))
    return out


def summary(d):
    """Error of each measure, overall and by the slice interval and the width of the vessel."""
    rows, whole = [], d[d.gap_mm.eq(0)]
    groups = [("all", whole), ("slices of 2 mm or less", whole[whole.slice_mm <= 2]), ("slices of more than 2 to 3.5 mm", whole[whole.slice_mm.gt(2) & whole.slice_mm.le(3.5)]), ("slices of more than 3.5 mm", whole[whole.slice_mm > 3.5]),
              ("width below 12 mm", whole[whole.width_mm < 12]), ("width of 12 mm or more", whole[whole.width_mm >= 12]), ("tilt of 30 degrees or less", whole[whole.tilt <= 30]), ("tilt above 30 degrees", whole[whole.tilt > 30])]
    for group, g in groups:
        rows.append({"group": group, "measure": "joined labels read as joined, percent", "n": len(g), "value": 100 * float((~g.disconnected.astype(bool)).mean())})
        for name, seen, true in (("smallest diameter, mm", "smallest_mm", "true_smallest_mm"), ("distal diameter, mm", "distal_mm", "width_mm"), ("largest ball that passes, mm", "ball_mm", "true_ball_mm"), ("narrowing, points", "measured_narrowing_pct", "narrowing_pct")):
            e = (pd.to_numeric(g[seen]) - g[true]).dropna()
            rows.append({"group": group, "measure": name, "n": len(e), "value": e.median(), "p5": e.quantile(0.05), "p95": e.quantile(0.95), "absolute": e.abs().median(), "mean": e.mean()})
        use = g[pd.to_numeric(g.measured_narrowing_pct).notna()]
        for low, high in ((0, 40), (40, 60), (60, 75.01)):
            part = use[use.narrowing_pct.ge(low) & use.narrowing_pct.lt(high)]
            rows.append({"group": group, "measure": f"above or below 50 percent as the truth, narrowing of {low} to {high:.0f} percent, percent", "n": len(part), "value": 100 * float((part.measured_narrowing_pct.astype(float).gt(50) == part.narrowing_pct.gt(50)).mean())})
    gap = d[d.gap_mm.gt(0)]
    for low, high in ((0.5, 1.5), (1.5, 3), (3, 5), (5, 10.01)):
        g = gap[gap.gap_mm.ge(low) & gap.gap_mm.lt(high)]
        rows.append({"group": f"gap of {low} to {high:.0f} mm", "measure": "read as disconnected, percent", "n": len(g), "value": 100 * float(g.disconnected.mean())})
        e = (g.measured_gap_mm - g.gap_mm)[g.disconnected.astype(bool)]
        rows.append({"group": f"gap of {low} to {high:.0f} mm", "measure": "gap where disconnected, mm", "n": len(e), "value": e.median(), "p5": e.quantile(0.05), "p95": e.quantile(0.95), "absolute": e.abs().median(), "mean": e.mean()})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", type=int, default=720)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    with ProcessPoolExecutor(args.workers) as pool:
        d = pd.DataFrame(pool.map(one, [(k, Scene(*values)) for k, values in enumerate(scenes(args.scenes)[list(RANGES)].to_numpy())], chunksize=4))
    out = pathlib.Path(args.out)
    d.to_csv(out.with_name(out.stem + "_scenes.csv"), index=False, float_format="%.6g")
    s = summary(d)
    s.to_csv(out, index=False, float_format="%.6g")
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
