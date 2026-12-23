#!/usr/bin/env python3
"""How wide the mask is where the label of the trunk meets that of the branch: annotation and prediction of the same released CTs.

    python boundary_profile.py --released-zip ZIP --predictions DIR --out OUT.jsonl --workers W

Input, grid, and the three junctions are those of gap_origin.py. One JSON line per CT; for each junction and source, whether the
labels are joined and, where they are, the diameter of the mask every 1 mm along the centerline of the main measurement, with the
label at each point.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gap_origin", HERE / "gap_origin.py")
GO = importlib.util.module_from_spec(_spec)
sys.modules["gap_origin"] = GO
_spec.loader.exec_module(GO)
EM2 = GO.EM2


def junction(names, labels, affine, spacing):
    codes = [GO.VESSELS.index(n) + 1 for n in names]
    if not (labels == codes[0]).any() or not (labels == codes[1]).any():
        return {"state": "a label is absent"}
    box = EM2.bbox(np.isin(labels, codes), spacing, 25.0)
    vol, where = labels[box], EM2.crop_affine(affine, box)
    masks = [vol == c for c in codes]
    union = masks[0] | masks[1] | masks[2]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    out = {"state": "ok", "joined": bool(EM2.linked(union, a, b))}
    if out["joined"]:
        index = dict(zip(EM2.VEINS, codes))
        _, path = EM2.centerline(union, a, b, vol, index, where, spacing)
        if path is not None:
            kept = EM2.diameter_profile(path, union, vol, index, where)
            out["path"] = {k: kept[k] for k in ("s_mm", "d_mm", "label")}
    return out


def case(task):
    record = {"cohort": "released", "case": task[3]}
    try:
        truth, predicted, _, _, affine = GO.load(task)
        spacing = GO.GV.grid_spacing(affine)
        record["junctions"] = {key: {source: junction(names, labels, affine, spacing) for source, labels in (("annotation", truth), ("prediction", predicted))}
                               for key, names in GO.JUNCTIONS.items()}
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


if __name__ == "__main__":
    raise SystemExit(GO.main(case=case, description=__doc__))
