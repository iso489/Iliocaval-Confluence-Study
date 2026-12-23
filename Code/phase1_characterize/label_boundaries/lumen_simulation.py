#!/usr/bin/env python3
"""Does the width read from the CT (ct_lumen.py) find a stenosis, and does it ignore a mask that is falsely narrow? Simulated vessels.

    python lumen_simulation.py --out lumen_simulation.csv [--added] [--workers 3] [--repeats 6]

An inferior vena cava of 22 mm divides into two iliac veins of 14 mm, in muscle, on a grid of 0.9 x 0.9 x 2.0 mm. The veins part at
an angle of 60 degrees or, in every second scene, of 34 degrees, so that they run side by side for longer. The left vein
is flattened from front to back to a known width over 10 mm, either at its mouth or farther along. The CT has 60 HU in muscle and
90 or 45 HU more in the veins (the measurement needs 40), a blur of 0.7 mm and noise of 25 HU. The mask follows the true lumen, or it is pinched
to 3 mm where the labels meet although the lumen is not. Every scene is repeated with other noise and another position of the grid.

With --added, further conditions are simulated: stenoses of 40, 55 and 60%, slices of 3 and 5 mm (averaged over their thickness), a bright
artery of 10 mm that crosses in front of the vein and indents it, and a mask whose neck of 3 mm lies 4 mm in front of the axis of the vein,
which displaces the centerline.
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ct_lumen", HERE / "ct_lumen.py")
CL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CL)

INDEX = {name: k for k, name in enumerate(tuple(CL.EM2.VEINS) + tuple(CL.VESSELS["artery"]) + ("vertebrae_L5",), 1)}
SPACING, MUSCLE_HU, CONTRAST_HU, NOISE_HU, BLUR_MM = (0.9, 0.9, 2.0), 60.0, (90.0, 45.0), 25.0, 0.7
SIDEWAYS_MM = (55.0, 29.0)              # how far each iliac vein moves to its side while it descends 95 mm
CAVA_MM, ILIAC_MM, PINCH_MM, LENGTH_MM, SHOULDER_MM = 22.0, 14.0, 3.0, 10.0, 4.0
ARTERY_MM, ARTERY_HU, OFFSET_MM = 10.0, 190.0, 4.0
TRUE_MM, PLACES, SEED = (14.0, 10.0, 7.0, 5.0, 3.0), {"at the mouth": 0.0, "10 mm farther along": 10.0}, 20261222


def axis_position(points, start, end):
    """Position along a straight axis and distance from it, in mm."""
    direction = (end - start) / np.linalg.norm(end - start)
    along = (points - start) @ direction
    return along, np.linalg.norm(points - start - along[..., None] * direction, axis=-1)


def scene(true_mm, place, pinched, contrast, seed, slice_mm=2.0, artery=False, offset=0.0):
    """(labels, CT, affine). `place` is the distance of the flattened part from the mouth of the left vein."""
    rng = np.random.default_rng([SEED, seed])
    parts = max(int(round(slice_mm)), 1) if slice_mm != 2.0 else 1             # thick slices are averages of planes 1 mm apart
    spacing = (*SPACING[:2], slice_mm)
    fine = (*SPACING[:2], slice_mm / parts)
    shape = tuple(int(d / s) for d, s in zip((130, 60, 190), spacing))
    shape = (*shape[:2], shape[2] * parts)
    shift = rng.uniform(-0.5, 0.5, 3) * spacing
    points = np.stack(np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, fine)], indexing="ij"), -1) + shift
    fork = np.array([60.0, 30.0, 110.0])
    _, trunk = axis_position(points, fork, fork + [0, 0, 60])
    cava = (trunk <= CAVA_MM / 2) & (points[..., 2] >= fork[2])
    left_s, left_r = axis_position(points, fork, fork + [SIDEWAYS_MM[seed % 2], 0, -95.0])
    _, right_r = axis_position(points, fork, fork + [-SIDEWAYS_MM[seed % 2], 0, -95.0])
    below = points[..., 2] < fork[2] + 4
    left, right = (left_r <= ILIAC_MM / 2) & below & (left_s >= 0), (right_r <= ILIAC_MM / 2) & below
    axis = fork + np.arange(0, 100, 0.25)[:, None] * (np.array([SIDEWAYS_MM[seed % 2], 0, -95.0]) / np.hypot(SIDEWAYS_MM[seed % 2], 95.0))
    inside = (axis_position(axis, fork, fork + [-SIDEWAYS_MM[seed % 2], 0, -95.0])[1] <= ILIAC_MM / 2) | (axis[:, 2] >= fork[2])
    mouth = 0.25 * (np.flatnonzero(inside)[-1] + 1)                          # where the axis of the left vein leaves the two others
    far = np.maximum(np.abs(left_s - (mouth + place + LENGTH_MM / 2)) - LENGTH_MM / 2, 0) / SHOULDER_MM
    half = (true_mm + (ILIAC_MM - true_mm) * np.minimum(far, 1)) / 2
    vessel = np.zeros(shape, bool)
    if artery:                                                              # pressed from the front; the back wall stays where it is
        left &= points[..., 1] <= fork[1] - ILIAC_MM / 2 + 2 * half
        level = fork[2] - (mouth + place + LENGTH_MM / 2) * 95.0 / np.hypot(SIDEWAYS_MM[seed % 2], 95.0)
        front = fork[1] - ILIAC_MM / 2 + true_mm + 0.5 + ARTERY_MM / 2
        vessel = np.hypot(points[..., 1] - front, points[..., 2] - level) <= ARTERY_MM / 2
        cava, left, right = cava & ~vessel, left & ~vessel, right & ~vessel
    else:
        left &= np.abs(points[..., 1] - fork[1]) <= half
    lumen = cava | left | right
    labels = np.zeros(shape, np.uint8)
    labels[right], labels[left & ~right], labels[cava] = INDEX["iliac_vena_right"], INDEX["iliac_vena_left"], INDEX["inferior_vena_cava"]
    if pinched:                                                             # the end of the caval label, down to a neck of 3 mm
        away = np.hypot(points[..., 0] - fork[0], points[..., 1] - fork[1] - offset) if offset else trunk
        neck = (points[..., 2] >= fork[2]) & (points[..., 2] < fork[2] + 6) & (away > PINCH_MM / 2)
        labels[neck & (labels > 0)] = 0
    labels[vessel] = INDEX["iliac_artery_right"]
    image = np.where(lumen, MUSCLE_HU + contrast, MUSCLE_HU)
    image[vessel] = MUSCLE_HU + ARTERY_HU
    ct = ndi.gaussian_filter(image, [BLUR_MM / s for s in fine])
    if parts > 1:
        ct = ct.reshape(*shape[:2], -1, parts).mean(axis=3)
        labels = labels.reshape(*shape[:2], -1, parts)[..., parts // 2]
    ct = ct + rng.normal(0, NOISE_HU, ct.shape)
    return labels, ct.astype(np.float32), np.diag([*spacing, 1.0])


CONDITIONS = {"slices of 2 mm": {}, "slices of 3 mm": {"slice_mm": 3.0}, "slices of 5 mm": {"slice_mm": 5.0}, "bright artery in front": {"artery": True},
              "displaced centerline": {"offset": OFFSET_MM}}


def one(task):
    contrast, true_mm, name, pinched, seed, *condition = task
    labels, ct, affine = scene(true_mm, PLACES[name], pinched, contrast, seed, **(CONDITIONS[condition[0]] if condition else {}))
    record = CL.vessel(labels, INDEX, ct, affine, "vein", MUSCLE_HU)
    row = {**({"condition": condition[0]} if condition else {}), "contrast_hu": contrast, "angle": "wide" if seed % 2 == 0 else "narrow", "true_mm": true_mm, "place": name, "mask": "pinched to 3 mm where the labels meet" if pinched else "true lumen", "seed": seed, "state": record["state"],
           "true_narrowing_pct": 100 * (1 - true_mm / ILIAC_MM)}
    for name_, width, source in (("ct", "local", "ct"), ("strict", "local", "strict"), ("front", "front", "ct"), ("front_strict", "front", "strict")):
        c = CL.compare(record, width, source)
        source = name_
        row.update({f"{source}_mm": c.get("ct_minimum_mm"), f"{source}_narrowing_pct": c.get("ct_narrowing_pct"), f"{source}_farther_mm": c.get("ct_reference_mm"),
                    "mask_mm": c.get("mask_mm"), "mask_narrowing_pct": c.get("mask_narrowing_pct")})
    return row


ADDED = [("slices of 2 mm", (8.4, 6.3, 5.6), (False, True))] + [(name, (14.0, 10.0, 7.0, 5.6, 5.0, 3.0), (False, True)) for name in ("slices of 3 mm", "slices of 5 mm", "bright artery in front")] + [
    ("displaced centerline", (14.0, 10.0, 7.0, 5.6, 5.0, 3.0), (True,))]


def added(args):
    tasks = [(c, w, p, k, s, name) for name, widths, masks in ADDED for c in CONTRAST_HU for w in widths for p in PLACES for k in masks for s in range(args.repeats)]
    with ProcessPoolExecutor(args.workers) as pool:
        d = pd.DataFrame(pool.map(one, tasks, chunksize=4))
    rows = []
    for key, g in d.groupby(["condition", "true_mm"], sort=False):
        ok = g[g.state.eq("measured")]
        rows.append(dict(zip(("condition", "true_mm"), key), true_narrowing_pct=g.true_narrowing_pct.iloc[0], n=len(g), measured=len(ok), front_mm=ok.front_mm.astype(float).median(),
                         front_narrowing_pct=ok.front_narrowing_pct.astype(float).median(), front_above_50=int((ok.front_narrowing_pct > 50).sum()),
                         front_strict_mm=ok.front_strict_mm.astype(float).median(), front_strict_narrowing_pct=ok.front_strict_narrowing_pct.astype(float).median(),
                         front_strict_above_50=int((ok.front_strict_narrowing_pct > 50).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, float_format="%.6g")
    print(out.round(1).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--added", action="store_true")
    args = parser.parse_args()
    if args.added:
        return added(args)
    tasks = [(c, w, p, k, s) for c in CONTRAST_HU for w in TRUE_MM for p in PLACES for k in (False, True) for s in range(args.repeats)]
    with ProcessPoolExecutor(args.workers) as pool:
        d = pd.DataFrame(pool.map(one, tasks))
    rows = []
    for key, g in d.groupby(["angle", "place", "true_mm"], sort=False):
        row = dict(zip(("angle", "place", "true_mm"), key), true_narrowing_pct=g.true_narrowing_pct.iloc[0], n=len(g), measured=int(g.state.eq("measured").sum()))
        for column in ("mask_mm", "mask_narrowing_pct", "ct_farther_mm", "ct_mm", "ct_narrowing_pct", "strict_farther_mm", "strict_mm", "strict_narrowing_pct", "front_farther_mm", "front_mm", "front_narrowing_pct", "front_strict_mm", "front_strict_narrowing_pct"):
            v = g[column].astype(float)
            row.update({column: v.median(), f"{column}_q1": v.min(), f"{column}_q3": v.max()})
        pinched = g["mask"].str.startswith("pinched")
        row.update(ct_above_50=int((g.ct_narrowing_pct > 50).sum()), strict_above_50=int((g.strict_narrowing_pct > 50).sum()), front_above_50=int((g.front_narrowing_pct > 50).sum()), front_strict_above_50=int((g.front_strict_narrowing_pct > 50).sum()), pinched=int(pinched.sum()),
                   pinched_above_50=int((g.mask_narrowing_pct[pinched] > 50).sum()), largest_change_by_the_mask_mm=float((g[~pinched].set_index(["contrast_hu", "seed"]).ct_mm.astype(float) - g[pinched].set_index(["contrast_hu", "seed"]).ct_mm.astype(float)).abs().max()))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, float_format="%.6g")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
