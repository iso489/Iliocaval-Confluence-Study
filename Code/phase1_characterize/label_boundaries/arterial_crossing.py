#!/usr/bin/env python3
"""How far the boundary of the vein labels lies from the crossing of the right common iliac artery.

    python arterial_crossing.py --manifest M --grid-root ROOT --out OUT.jsonl --workers W

On the 1.5-mm inference grid. The boundary is the middle of the shortest segments between the trunk of the vena cava label and that
of the left iliac vein label. The crossing is the level at which the right common iliac artery, followed downward, passes from the left
to the right of this point. It uses no other part of the vein labels, because an axis that changes from one label to the other would
draw the crossing toward the place of the change. The distance from the boundary to the surface of the artery is recorded as well, with
the same distance for the center of the left iliac vein 30 mm farther down as the comparison.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EM2)
FARTHER_MM = 30.0


def centers(mask, affine):
    """The center of a mask in every plane that it reaches, in patient coordinates (x to the patient's right), from the lowest plane up."""
    points = EM2.world(np.argwhere(mask), affine)
    plane = np.argwhere(mask)[:, 2]
    n = np.bincount(plane)
    found = np.flatnonzero(n)
    out = np.stack([np.bincount(plane, points[:, k])[found] / n[found] for k in range(3)], axis=1)
    return out[np.argsort(out[:, 2])]


def crossing(artery, point):
    """The level at which the artery, followed downward, passes from the left to the right of a point."""
    z = np.arange(artery[-1, 2], artery[0, 2] - 1e-9, -0.5)
    side = np.interp(z, artery[:, 2], artery[:, 0]) - point[0]
    if side[0] > 0:
        return "the artery begins to the right of the boundary", None
    after = np.flatnonzero(side > 0)
    if not len(after):
        return "no crossing in the scan", None
    return "ok", float(z[after[0]])


def nearest(points, point, spacing):
    """The distance from a point to the surface of a set of voxels (half a voxel is taken off along the direction of the nearest one)."""
    away = points - np.asarray(point)
    return float(np.sqrt((np.maximum(np.abs(away) - np.asarray(spacing) / 2, 0) ** 2).sum(axis=1).min()))


def measure(volume, index, affine):
    box = ndi.find_objects(np.isin(volume, [index[name] for name in (*EM2.VEINS, "iliac_artery_right")]).astype(np.uint8))
    if box:                                                          # the vessels alone; the same result in a tenth of the time
        shift = np.eye(4)
        shift[:3, 3] = [s.start for s in box[0]]
        volume, affine = volume[box[0]], affine @ shift
    masks = tuple(volume == index[name] for name in EM2.VEINS)
    artery = volume == index["iliac_artery_right"]
    if not masks[0].any() or not masks[1].any():
        return {"state": "a vein label is absent"}
    if not artery.any():
        return {"state": "the artery label is absent"}
    spacing = EM2.GC.spacing_from_affine(affine)
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    pieces, _ = ndi.label(artery, EM2.CUBE)
    artery = pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])
    segments = np.asarray(EM2.GC.closest_pairs(a, b, spacing)["minimizers"], float)
    boundary = EM2.world(segments.reshape(-1, 3), affine).mean(axis=0)
    points, left = EM2.world(np.argwhere(artery), affine), centers(b, affine)
    state, level = crossing(centers(artery, affine), boundary)
    out = {"state": state, "class26": EM2.MCG.classify_topology(masks)["class26"], "boundary": [float(x) for x in boundary], "artery_mm": nearest(points, boundary, spacing)}
    if level is not None:
        out["above_mm"] = level - float(boundary[2])
    farther = boundary[2] - FARTHER_MM
    if left[0, 2] <= farther <= left[-1, 2]:
        out["artery_farther_mm"] = nearest(points, [np.interp(farther, left[:, 2], left[:, k]) for k in (0, 1)] + [farther], spacing)
    return out


def worker(task):
    row, root = task
    started, record = time.time(), {k: task[0][k] for k in ("cohort", "case", "participant")}
    try:
        folder = pathlib.Path(root) / row["cohort"] / row["case"]
        image = nib.load(str(folder / "internal_multilabel.nii.gz"))
        record.update(measure(np.asanyarray(image.dataobj).astype(np.uint8), EM2.total_index(folder), np.asarray(image.affine, float)), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    rows, failed = json.load(open(args.manifest)), 0
    rows = rows[:args.limit] if args.limit else rows
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(worker, [(r, args.grid_root) for r in rows], chunksize=4):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
