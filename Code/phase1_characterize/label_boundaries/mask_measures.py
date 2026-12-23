#!/usr/bin/env python3
"""Connectivity rules, contact area, and closely spaced offsets on the label maps of both grids.

    python mask_measures.py grids    --manifest cases.json --grid-root ROOT --out OUT.jsonl  [--shard I --shards N --workers W]
    python mask_measures.py offsets  --manifest cases.json --grid-root ROOT --out OUT.jsonl  [--shard I --shards N --workers W]

grids    for the left and the right iliac vein and the left common iliac artery, on both grids: the class of the connection when voxels count
         as neighbors by faces, edges, or corners (26), by faces or edges (18), and by faces only (6), and the area of the faces that the label of
         the trunk shares with the labels of its branches.
offsets  for the native masks with a slice interval of 1.5 mm or less: the mask sampled every 2.5, 3, and 5 mm from 16 evenly spaced starts, and,
         where the labels are apart, how many empty planes lie between them.

The empty planes give a reference without a free parameter. Two labels that lie above one another and are apart by e mm along the body axis touch
after sampling every s mm if no sampled plane falls into the gap. With a random start this happens with probability 1 - e/s (0 if e exceeds s).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arterial_control as AC  # noqa: E402
import sampling_experiment as SE  # noqa: E402

EM2, FS, MCG = AC.EM2, SE.FS, SE.MCG
VESSELS = {"left_vein": EM2.VEINS if hasattr(EM2, "VEINS") else SE.VEINS, "right_vein": AC.VESSELS["right_vein"], "left_artery": AC.VESSELS["left_artery"]}
RULES = {26: 3, 18: 2, 6: 1}
STARTS = tuple(k / 16 for k in range(16))


def classes(masks, a=None, b=None):
    """Direct, through the other branch, or disconnected, under each rule. The ends are the largest pieces, as in the main analysis."""
    if a is None:
        a, b = MCG.largest_component26(masks[0])[0], MCG.largest_component26(masks[1])[0]
    out = {}
    for rule, order in RULES.items():
        structure = ndi.generate_binary_structure(3, order)
        joined = lambda union: MCG.share_component(ndi.label(union, structure)[0], a, b)   # noqa: B023,E731
        out[f"class{rule}"] = "direct" if joined(masks[0] | masks[1]) else "right_iliac_mediated" if joined(masks[0] | masks[1] | masks[2]) else "disconnected"
    return out


def shared_faces(a, b, affine):
    """The area in mm2 of the voxel faces that two labels share, on a grid of any orientation."""
    steps, area = np.asarray(affine, float)[:3, :3], 0.0
    for axis in range(3):
        x, y = [slice(None)] * 3, [slice(None)] * 3
        x[axis], y[axis] = slice(1, None), slice(None, -1)
        x, y = tuple(x), tuple(y)
        face = np.linalg.norm(np.cross(*(steps[:, k] for k in range(3) if k != axis)))
        area += float(((a[x] & b[y]) | (b[x] & a[y])).sum() * face)
    return area


def one_grid(volume, index, affine):
    out = {}
    for vessel, names in VESSELS.items():
        codes = [index[n] for n in names]
        used = np.isin(volume, codes)
        if not (volume == codes[0]).any() or not (volume == codes[1]).any():
            out[vessel] = {"state": "a label is absent"}
            continue
        box = tuple(slice(int(k.min()), int(k.max()) + 1) for k in np.nonzero(used))
        masks = [volume[box] == c for c in codes]
        out[vessel] = {"state": "ok", **classes(masks), "contact_mm2": shared_faces(masks[0], masks[1] | masks[2], affine), "contact_branch_mm2": shared_faces(masks[0] | masks[2], masks[1], affine)}
    return out


def empty_planes(a, b, limit=60):
    """The smallest number of empty planes between two sets of voxels that lie above one another (at most one voxel apart in the plane)."""
    square = np.ones((3, 3, 1), bool)
    wide = ndi.binary_dilation(a, square)
    for n in range(limit + 1):
        k = n + 1
        if k >= a.shape[2]:
            return None
        if (wide[:, :, k:] & b[:, :, :-k]).any() or (wide[:, :, :-k] & b[:, :, k:]).any():
            return n
    return None


def offsets_of(masks, interval):
    a, b = MCG.largest_component26(masks[0])[0], MCG.largest_component26(masks[1])[0]
    base = classes(masks, a, b)
    out = {"native_spacing_mm": interval, **{f"baseline_{k}": v for k, v in base.items()}, "samples": []}
    if base["class26"] == "disconnected":
        labels, _ = ndi.label(masks[0] | masks[1] | masks[2], np.ones((3, 3, 3)))
        side = [np.isin(labels, np.setdiff1d(np.unique(labels[m]), [0])) for m in (a, b)]     # everything that is joined to either end
        n = empty_planes(*side)
        out["empty_planes"], out["empty_mm"] = n, None if n is None else n * interval
    for target in SE.TARGETS_MM:
        for start in STARTS:
            planes = FS.nearest_neighbor_plane_indices(masks[0].shape[2], interval, target, start)
            sampled = [m[:, :, planes] for m in masks]
            sa, sb = a[:, :, planes], b[:, :, planes]
            record = {"target_spacing_mm": target, "start": start}
            if not sampled[0].any() or not sampled[1].any() or not sa.any() or not sb.any():
                record["lost"] = True
            else:
                record.update(lost=False, **classes(sampled, sa, sb))
            out["samples"].append(record)
    return out


def worker(task):
    step, row, root = task
    started = time.time()
    record = {k: row[k] for k in ("cohort", "case", "participant")}
    try:
        folder = pathlib.Path(root) / row["cohort"] / row["case"]
        index = EM2.total_index(folder)
        if step == "grids":
            for grid, name in (("native", "native_multilabel"), ("inference", "internal_multilabel")):
                image = nib.load(str(folder / f"{name}.nii.gz"))
                record[grid] = one_grid(np.asanyarray(image.dataobj).astype(np.uint8), index, image.affine)
        else:
            image = nib.load(str(folder / "native_multilabel.nii.gz"))
            interval = float(np.linalg.norm(image.affine[:3, 2]))
            if interval > SE.LIMIT_MM + 1e-3:
                return None
            volume = np.asanyarray(image.dataobj).astype(np.uint8)
            masks = [volume == index[name] for name in SE.VEINS]
            if not masks[0].any() or not masks[1].any():
                return None
            used = np.argwhere(masks[0] | masks[1] | masks[2])
            low, high = used[:, :2].min(axis=0), used[:, :2].max(axis=0) + 1
            record.update(offsets_of([m[low[0]:high[0], low[1]:high[1]] for m in masks], interval))   # every plane is kept, so the starts keep their origin
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("grids", "offsets"))
    for name in ("manifest", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name, default in (("shard", 0), ("shards", 1), ("workers", 1)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args(argv)
    rows = json.load(open(args.manifest))[args.shard::args.shards]
    out, n, failed = pathlib.Path(args.out), 0, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(worker, [(args.step, r, args.grid_root) for r in rows]):
            if record is None:
                continue
            n, failed = n + 1, failed + (record["status"] != "ok")
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(str(out) + ".partial", out)
    print(f"finished: {n} of {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
