#!/usr/bin/env python3
"""Do metrics that respond to topology show a gap between two labels?

    python topology_metrics.py --released-zip ZIP --predictions DIR --out OUT.jsonl --workers W

The labels of one vessel tree are merged (vena cava and both common iliac veins; aorta and both common iliac arteries), and each
prediction is compared with the annotation of the same released CT: Dice, centerline Dice, the share of the surfaces within
1.5 mm of each other, and the number of separate pieces (the zeroth Betti number) of either mask, with and without pieces of
less than 30 voxels (0.1 ml). One JSON line per CT.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import traceback

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

HERE = pathlib.Path(__file__).resolve().parent
if "gap_origin" not in sys.modules:                  # one copy only, because worker processes find its functions by name
    _spec = importlib.util.spec_from_file_location("gap_origin", HERE / "gap_origin.py")
    sys.modules["gap_origin"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["gap_origin"])
GO = sys.modules["gap_origin"]
EM2 = GO.EM2
TREES = {"vein": ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"), "artery": ("aorta", "iliac_artery_left", "iliac_artery_right")}
TOLERANCE_MM, SPECK = 1.5, 30


def pieces(mask):
    labels, n = ndi.label(mask, EM2.CUBE)
    return n, int((np.bincount(labels.ravel())[1:] >= SPECK).sum())


def surface(mask):
    return mask & ~ndi.binary_erosion(np.pad(mask, 1), ndi.generate_binary_structure(3, 1))[1:-1, 1:-1, 1:-1]


def metrics(truth, predicted, spacing):
    st, sp = skeletonize(truth) > 0, skeletonize(predicted) > 0
    if not st.any() or not sp.any():
        raise ValueError("the skeleton of a mask is empty")          # possible for a perfectly even block, not expected for a vessel
    precision, sensitivity = (sp & truth).sum() / sp.sum(), (st & predicted).sum() / st.sum()
    et, ep = surface(truth), surface(predicted)
    near = (ndi.distance_transform_edt(~ep, sampling=spacing)[et] <= TOLERANCE_MM + 1e-6).sum() + (ndi.distance_transform_edt(~et, sampling=spacing)[ep] <= TOLERANCE_MM + 1e-6).sum()
    (nt, lt), (np_, lp) = pieces(truth), pieces(predicted)
    return {"dice": float(2 * (truth & predicted).sum() / (truth.sum() + predicted.sum())),
            "centerline_dice": float(2 * precision * sensitivity / (precision + sensitivity)) if precision + sensitivity else 0.0,
            "surface_share": float(near / (et.sum() + ep.sum())), "skeleton": {"annotation": int(st.sum()), "prediction": int(sp.sum())}, "pieces": {"annotation": nt, "prediction": np_}, "large_pieces": {"annotation": lt, "prediction": lp}}


def joined(labels, codes):
    masks = [labels == c for c in codes]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    return bool(EM2.linked(masks[0] | masks[1] | masks[2], a, b))


def tree(names, truth, predicted, spacing):
    codes = [GO.VESSELS.index(n) + 1 for n in names]
    if any(not (labels == c).any() for labels in (truth, predicted) for c in codes[:2]):
        return {"state": "a label is absent"}
    box = EM2.bbox(np.isin(truth, codes) | np.isin(predicted, codes), spacing, 6.0)
    t, p = truth[box], predicted[box]
    return {"state": "ok", "joined": {"annotation": joined(t, codes), "prediction": joined(p, codes)}, **metrics(np.isin(t, codes), np.isin(p, codes), spacing)}


def case(task):
    record = {"cohort": "released", "case": task[3]}
    try:
        truth, predicted, _, _, affine = GO.load(task)
        spacing = GO.GV.grid_spacing(affine)
        record.update({key: tree(names, truth, predicted, spacing) for key, names in TREES.items()}, status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


if __name__ == "__main__":
    raise SystemExit(GO.main(case=case, description=__doc__))
