#!/usr/bin/env python3
"""The scores of the network where the annotation holds vein at the boundary of the labels and the prediction does not.

    python pinch_scores.py --released-zip ZIP --predictions DIR --scores DIR --out OUT.jsonl --workers W

For the released CTs whose annotation joins the vena cava and the left iliac vein. `--scores` holds the archives of
gap_scores.py --released-zip, with the added score of the three vein labels at every voxel. Voxels that the annotation labels as
vein and the prediction does not are read in two places: within 10 mm of the boundary of the annotated labels, and farther than
20 mm from it, along the ordinary edge of the vein. A network that averages labels that disagree would give scores between those
of vein and background at the boundary. One JSON line per CT.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import io
import pathlib
import sys
import tarfile
import traceback

import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
if "gap_origin" not in sys.modules:                  # one copy only, because worker processes find its functions by name
    _spec = importlib.util.spec_from_file_location("gap_origin", HERE / "gap_origin.py")
    sys.modules["gap_origin"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["gap_origin"])
GO = sys.modules["gap_origin"]
EM2 = GO.EM2
CODES = [GO.VESSELS.index(n) + 1 for n in EM2.VEINS]
NEAR_MM, FAR_MM = 10.0, 20.0


def summary(values):
    if not len(values):
        return {"n": 0}
    q = np.percentile(values, (25, 50, 75))
    return {"n": len(values), "median": float(q[1]), "q1": float(q[0]), "q3": float(q[2]), "mean": float(values.mean()),
            "between_20_and_80": float(((values >= 0.2) & (values <= 0.8)).mean()), "below_10": float((values < 0.1).mean())}


def measure(truth, predicted, score, spacing):
    """`score` is the added vein score, NaN where it was not stored."""
    t, p = np.isin(truth, CODES), np.isin(predicted, CODES)
    masks = [truth == c for c in CODES]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    if not EM2.linked(t, a, b):
        return {"state": "the annotation is not joined"}
    center = np.asarray(EM2.GC.closest_pairs(a, b, spacing)["minimizers"], float).reshape(-1, 3).mean(axis=0)
    away = np.linalg.norm((np.indices(t.shape).reshape(3, -1).T - center) * spacing, axis=1).reshape(t.shape)
    pa, pb = EM2.GC.dominant_components(predicted == CODES[0], predicted == CODES[1])
    out, known = {"state": "ok", "prediction_joined": bool(EM2.linked(p, pa, pb))}, np.isfinite(score)
    for place, zone in (("boundary", away <= NEAR_MM), ("elsewhere", away > FAR_MM)):
        inner = ndi.binary_erosion(t, EM2.CUBE)      # not at the edge of the annotated vein, where any score is uncertain
        for kind, voxels in (("missed", t & ~p), ("missed, inside", inner & ~p), ("found", t & p), ("annotated", t)):
            out[f"{place}, {kind}"] = {**summary(score[voxels & zone & known]), "without_score": int((voxels & zone & ~known).sum())}
    return out


def stored(folder):
    """Which archive holds the scores of a CT."""
    out = {}
    for path in sorted(pathlib.Path(folder).glob("*.tar")):
        with tarfile.open(path) as tar:
            out.update({m.name.split("/")[-1][:-4]: (str(path), m.name) for m in tar.getmembers() if m.size})
    return out


def case(task, scores):
    record = {"cohort": "released", "case": task[3]}
    try:
        if task[3] not in scores:
            return {**record, "status": "ok", "state": "no scores stored"}
        truth, predicted, _, _, affine = GO.load(task)
        path, name = scores[task[3]]
        with tarfile.open(path) as tar, np.load(io.BytesIO(tar.extractfile(name).read())) as kept:
            vein, start, turned = kept["vein"], kept["start"], kept["affine"]
        if not np.allclose(turned, affine, atol=0.02):
            raise ValueError("the scores and the labels do not share a grid")
        score = np.full(truth.shape, np.nan, np.float32)
        score[tuple(slice(s, s + n) for s, n in zip(start, vein.shape))] = vein / 250.0
        record.update(measure(truth, predicted, score, np.asarray(GO.GV.grid_spacing(affine), float)), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scores", required=True)
    known, rest = parser.parse_known_args()
    raise SystemExit(GO.main(rest, case=functools.partial(case, scores=stored(known.scores)), description=__doc__))
