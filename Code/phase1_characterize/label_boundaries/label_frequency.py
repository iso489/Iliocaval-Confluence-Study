#!/usr/bin/env python3
"""How often do the annotations label each place around the boundary as vein?

    python label_frequency.py --released-zip ZIP --predictions DIR --out OUT.jsonl --workers W
    python label_frequency.py --summarize OUT.jsonl --out TABLE.csv

Each released CT is turned into one frame: the origin is the middle of the shortest segments between the trunk (vena cava or aorta)
and the left iliac vessel, the first axis runs from the trunk to the iliac vessel, and the second lies as near front to back as it
can. The merged labels are read in this frame every millimeter, for the annotation, for the prediction in the frame of the
annotation, and for the prediction in its own frame. The mean over CTs is the frequency with which a place is labeled. A
network that learns the majority of its labels would label the places where this frequency is at least one half. The artery
shows how much of any narrowing of that region comes from differences in anatomy between people. One JSON line per CT, with
the packed masks.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import pathlib
import sys
import traceback
import zlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if "gap_origin" not in sys.modules:                  # one copy only, because worker processes find its functions by name
    _spec = importlib.util.spec_from_file_location("gap_origin", HERE / "gap_origin.py")
    sys.modules["gap_origin"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["gap_origin"])
GO = sys.modules["gap_origin"]
EM2 = GO.EM2
TREES = {"vein": ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"), "artery": ("aorta", "iliac_artery_left", "iliac_artery_right")}
ALONG, ACROSS, NEAR_MM = 30, 20, 15.0        # half sizes of the box and the reach of the two centroids, mm
SHAPE = (2 * ALONG + 1, 2 * ACROSS + 1, 2 * ACROSS + 1)
KINDS = ("annotation", "prediction", "prediction, own frame")


def frame(first, second, affine, spacing):
    """Origin and axes (rows, world mm) at the boundary of two labels, and whether they are nearer than 1 mm."""
    a, b = EM2.GC.dominant_components(first, second)
    points = np.asarray(EM2.GC.closest_pairs(a, b, spacing)["minimizers"], float).reshape(-1, 3)
    origin = points.mean(axis=0) @ affine[:3, :3].T + affine[:3, 3]
    ends = []
    for mask in (a, b):
        xyz = np.argwhere(mask) @ affine[:3, :3].T + affine[:3, 3]
        away = np.linalg.norm(xyz - origin, axis=1)
        ends.append(xyz[away <= away.min() + NEAR_MM].mean(axis=0))          # from the nearest voxel on, so that a wide gap has a frame too
    u = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    v = np.array([0.0, 1.0, 0.0]) - u[1] * u
    v /= np.linalg.norm(v)
    return origin, np.stack([u, v, np.cross(u, v)])


def read(mask, affine, origin, axes):
    """The mask in the frame, one value per millimeter; False outside the image."""
    steps = np.stack(np.meshgrid(*(np.arange(-(n // 2), n // 2 + 1) for n in SHAPE), indexing="ij"), axis=-1)
    index = np.rint((origin + steps @ axes - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T).astype(int)
    inside = ((index >= 0) & (index < mask.shape)).all(axis=-1)
    out = np.zeros(SHAPE, bool)
    out[inside] = mask[tuple(index[inside].T)]
    return out


def pack(mask):
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes(), 9)).decode()


def unpack(text):
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(text)), np.uint8))[:np.prod(SHAPE)].reshape(SHAPE).astype(bool)


def tree(names, truth, predicted, affine, spacing):
    codes = [GO.VESSELS.index(n) + 1 for n in names]
    if any(not (labels == c).any() for labels in (truth, predicted) for c in codes[:2]):
        return {"state": "a label is absent"}
    t, p = np.isin(truth, codes), np.isin(predicted, codes)
    shared, own = frame(truth == codes[0], truth == codes[1], affine, spacing), frame(predicted == codes[0], predicted == codes[1], affine, spacing)
    joined = {}
    for name, labels, merged in (("annotation", truth, t), ("prediction", predicted, p)):
        a, b = EM2.GC.dominant_components(labels == codes[0], labels == codes[1])
        joined[name] = bool(EM2.linked(merged, a, b))
    return {"state": "ok", "joined": joined, **{kind: pack(read(mask, affine, *place)) for kind, mask, place in zip(KINDS, (t, p, p), (shared, shared, own))}}


def case(task):
    record = {"cohort": "released", "case": task[3]}
    try:
        truth, predicted, _, _, affine = GO.load(task)
        spacing = GO.GV.grid_spacing(affine)
        record.update({key: tree(names, truth, predicted, np.asarray(affine, float), spacing) for key, names in TREES.items()}, status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def width(region):
    """Diameter (mm) of the circle with the area of the region, for each plane across the vessel, counted within 15 mm of the axis."""
    grid = np.indices(SHAPE[1:]) - ACROSS
    return 2 * np.sqrt((region & (np.hypot(*grid) <= 15)).sum(axis=(1, 2)) / np.pi)


def long_enough(mask):
    """The annotation reaches 20 mm to either side of the boundary, so that no plane is empty because the scan or the label ends."""
    return bool(mask[ALONG - 20].any() and mask[ALONG + 20].any())


def summarize(records, n_boot=1000, seed=20261222):
    """Frequency at the boundary and 10 to 20 mm to either side of it, and the width of the region labeled in at least half of the CTs."""
    rows, rng = [], np.random.default_rng(seed)
    beside = np.flatnonzero((np.abs(np.arange(SHAPE[0]) - ALONG) >= 10) & (np.abs(np.arange(SHAPE[0]) - ALONG) <= 20))
    for key in TREES:
        use = [r[key] for r in records if r[key]["state"] == "ok" and long_enough(unpack(r[key]["annotation"]))]
        for group, part in (("all", use), ("annotation joined", [r for r in use if r["joined"]["annotation"]])):
            for kind in KINDS:
                stack = np.stack([unpack(r[kind]) for r in part])
                flat = stack.reshape(len(stack), -1).astype(np.float32)

                def read_out(weight):
                    mean = (weight @ flat).reshape(SHAPE) / weight.sum()          # noqa: B023
                    w = width(mean >= 0.5 - 1e-6)
                    return [100 * mean[ALONG, ACROSS, ACROSS], 100 * mean[ALONG].max(), w[ALONG - 2:ALONG + 3].min(), np.median(w[beside])]
                full = read_out(np.ones(len(stack), np.float32))
                boot = np.array([read_out(np.bincount(rng.integers(0, len(stack), len(stack)), minlength=len(stack)).astype(np.float32)) for _ in range(n_boot)])
                own = np.stack([width(m) for m in stack])
                extra = [np.median(own[:, ALONG - 2:ALONG + 3].min(axis=1)), np.median(np.median(own[:, beside], axis=1))]
                for name, value, draws in zip(("labeled at the center, percent", "labeled most often in the plane of the boundary, percent", "majority region at the boundary, mm", "majority region beside it, mm"), full, boot.T):
                    rows.append({"tree": key, "group": group, "source": kind, "quantity": name, "n": len(stack), "value": value, "lo": np.percentile(draws, 2.5), "hi": np.percentile(draws, 97.5)})
                ratio = 100 * boot[:, 2] / np.maximum(boot[:, 3], 1e-9)
                rows.append({"tree": key, "group": group, "source": kind, "quantity": "majority region, boundary as percent of beside", "n": len(stack), "value": 100 * full[2] / max(full[3], 1e-9), "lo": np.percentile(ratio, 2.5), "hi": np.percentile(ratio, 97.5)})
                rows += [{"tree": key, "group": group, "source": kind, "quantity": name, "n": len(stack), "value": v} for name, v in zip(("median width of single masks at the boundary, mm", "median width of single masks beside it, mm"), extra)]
    return rows


if __name__ == "__main__":
    if "--summarize" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--summarize", required=True)
        parser.add_argument("--out", required=True)
        args = parser.parse_args()
        import pandas as pd
        lines = [json.loads(line) for line in open(args.summarize)]
        if any(r["status"] != "ok" for r in lines):
            raise SystemExit("a CT failed")
        table = pd.DataFrame(summarize(lines))
        table.to_csv(args.out, index=False, float_format="%.6g")
        print(table.round(2).to_string())
    else:
        raise SystemExit(GO.main(case=case, description=__doc__))
