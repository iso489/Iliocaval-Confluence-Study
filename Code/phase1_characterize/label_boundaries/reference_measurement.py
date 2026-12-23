#!/usr/bin/env python3
"""The diameter measurement of the left iliac junction with another label of the inferior vena cava (AMOS).

    python reference_measurement.py --manifest cases.json --grid-root ROOT --study-root STUDY --out OUT.jsonl [--workers N]

Three masks are measured on the native grid with the same code: the predicted veins; the predicted iliac veins with the
vena cava label that radiologists corrected in place of the predicted one; and both vena cava labels together. If the
apparent narrowing came from the vein and not from the label, a better label should leave it as it is.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import traceback
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RC, BT = _module("reference_checks"), _module("build_tables")
EM2 = RC.EM2


def measure(masks, index, affine):
    """Class, path and apparent narrowing for the masks (vena cava, left iliac vein, right iliac vein)."""
    if not masks[0].any() or not masks[1].any():
        return {"class26": "nonmeasurable"}
    spacing = EM2.GC.spacing_from_affine(affine)
    box = EM2.bbox(masks[0] | masks[1] | masks[2], spacing, 25.0)
    parts, where = tuple(m[box] for m in masks), EM2.crop_affine(affine, box)
    volume = np.zeros(parts[0].shape, np.uint8)
    for name, part in zip(EM2.VEINS, parts):
        volume[part] = index[name]
    union = volume > 0
    a, b = EM2.GC.dominant_components(parts[0], parts[1])
    route, path = EM2.centerline(union, a, b, volume, index, where, spacing)
    out = {"class26": EM2.MCG.classify_topology(parts)["class26"], "path": path is not None}
    if path is not None:
        route["profile"] = EM2.diameter_profile(path, union, volume, index, where)
        out.update({k: None if v != v else v for k, v in BT.narrowing(route).items()})
    return out


def case(row, root, study):
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    index = EM2.total_index(folder)
    native = nib.load(str(folder / "native_multilabel.nii.gz"))
    affine = np.asarray(native.affine, float)
    predicted = np.asanyarray(native.dataobj).astype(np.uint8)
    truth = RC.on_grid(RC.amos_manual_path(study, row["case"]), native) == RC.AMOS_IVC
    ivc, left, right = (predicted == index[name] for name in EM2.VEINS)
    return {"predicted": measure((ivc, left, right), index, affine),
            "reference": measure((truth, left & ~truth, right & ~truth), index, affine) if truth.any() else {"class26": "nonmeasurable"},
            "both": measure((ivc | truth, left & ~truth, right & ~truth), index, affine)}


def worker(task):
    row, root, study = task
    record = {"cohort": row["cohort"], "case": row["case"]}
    try:
        record.update(case(row, root, study), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "study-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    rows = [r for r in json.load(open(args.manifest)) if r["cohort"] == "AMOS" and RC.amos_manual_path(args.study_root, r["case"])]
    failed = 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(worker, [(r, args.grid_root, args.study_root) for r in rows]):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
