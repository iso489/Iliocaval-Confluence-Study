#!/usr/bin/env python3
"""How large the contact between neighboring labels is, in the annotation and in the prediction of the same released CT.

    python contact_area.py --released-zip ZIP --predictions DIR --out OUT.jsonl --workers W

Input and grid are those of gap_origin.py. The 16 junctions are those of structure_junctions.PAIRS whose labels all come from the
vascular network of TotalSegmentator. One JSON line per CT; for each junction and source:

n           voxels of the two labels
area_mm2    total area of the voxel faces that the two labels share
touch       whether a voxel of one label has a voxel of the other among its 26 neighbors
"""
from __future__ import annotations

import importlib.util
import itertools
import pathlib
import sys
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


GO, SJ = _module("gap_origin"), _module("structure_junctions")
PAIRS = tuple(pair for pair in SJ.ALL if set(pair) <= set(GO.GV.CARDIAC))
NAMES = tuple(dict.fromkeys(name for pair in PAIRS for name in pair))
OFFSETS = tuple(o for o in itertools.product((-1, 0, 1), repeat=3) if o > (0, 0, 0))         # one of each opposite pair of neighbors


def neighbors(volume, offset):
    """Every voxel and its neighbor at the offset, for the voxels that have one."""
    first = tuple(slice(max(0, -o), n - max(0, o)) for o, n in zip(offset, volume.shape))
    second = tuple(slice(max(0, o), n - max(0, -o)) for o, n in zip(offset, volume.shape))
    return volume[first], volume[second]


def contacts(volume, spacing, count):
    """Area of shared faces in mm2 and whether they touch, for every two of the labels 1 to `count`."""
    area, touch = np.zeros((count + 1, count + 1)), np.zeros((count + 1, count + 1), bool)
    for offset in OFFSETS:
        a, b = neighbors(volume, offset)
        both = (a > 0) & (b > 0) & (a != b)
        found = np.bincount(a[both].astype(np.int64) * (count + 1) + b[both], minlength=(count + 1) ** 2).reshape(count + 1, -1)
        found = found + found.T
        touch |= found > 0
        if np.abs(offset).sum() == 1:
            area += found * float(np.prod([s for s, o in zip(spacing, offset) if not o]))
    return area, touch


def case(task):
    record = {"cohort": "released", "case": task[3]}
    try:
        truth, predicted, _, _, affine = GO.load(task, NAMES)
        spacing = GO.GV.grid_spacing(affine)
        record["junctions"] = {SJ.key(pair): {} for pair in PAIRS}
        for source, volume in (("annotation", truth), ("prediction", predicted)):
            size = np.bincount(volume.ravel(), minlength=len(NAMES) + 1)
            area, touch = contacts(volume, spacing, len(NAMES))
            for pair in PAIRS:
                i, j = (NAMES.index(name) + 1 for name in pair)
                record["junctions"][SJ.key(pair)][source] = {"n": [int(size[i]), int(size[j])], "area_mm2": round(float(area[i, j]), 2), "touch": bool(touch[i, j])}
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


if __name__ == "__main__":
    raise SystemExit(GO.main(case=case, description=__doc__))
