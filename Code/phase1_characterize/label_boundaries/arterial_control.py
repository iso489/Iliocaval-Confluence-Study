#!/usr/bin/env python3
"""The diameter profile of other junctions, as controls for the left iliac vein.

    python arterial_control.py --manifest cases.json --grid-root ROOT --out FILE --vessel left_artery|right_vein

Same network output, same grids and same functions as the left venous path (centerline, sections and
narrowing across the junction); only the three labels differ. left_artery is the aorta with the left common
iliac artery: labels that meet across the full width of the vessel should show little narrowing. right_vein is
the inferior vena cava with the right iliac vein, which the right common iliac artery does not press on the spine.

The junctions of the upper body (UPPER) are measured by the same functions after the body axis is reversed, because
their branches lie above the parent vessel and not below it. other_confluences.py runs them.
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

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EM2, BT = _module("examination_measures"), _module("build_tables")
VESSELS = {"left_artery": ("aorta", "iliac_artery_left", "iliac_artery_right"),
           "right_vein": ("inferior_vena_cava", "iliac_vena_right", "iliac_vena_left")}
UPPER = {"left_brachiocephalic_vein": ("superior_vena_cava", "brachiocephalic_vein_left", "brachiocephalic_vein_right"),
         "right_brachiocephalic_vein": ("superior_vena_cava", "brachiocephalic_vein_right", "brachiocephalic_vein_left"),
         "brachiocephalic_trunk": ("aorta", "brachiocephalic_trunk", "common_carotid_artery_left"),
         "left_carotid_artery": ("aorta", "common_carotid_artery_left", "brachiocephalic_trunk"),
         "right_carotid_artery": ("brachiocephalic_trunk", "common_carotid_artery_right", "subclavian_artery_right")}
VESSELS.update(UPPER)
ABOVE_MM = 70.0          # part of the parent vessel kept above the iliac labels


def reversed_axis(volume, affine):
    """The same labels with the body axis reversed: what was above is below, and every distance is unchanged."""
    flip = np.eye(4)
    flip[2, 2], flip[2, 3] = -1.0, volume.shape[2] - 1
    return volume[:, :, ::-1], np.diag([1.0, 1.0, -1.0, 1.0]) @ np.asarray(affine, float) @ flip


def one_grid(volume, index, affine, vessel="left_artery"):
    if vessel in UPPER:
        volume, affine = reversed_axis(volume, affine)
    spacing = EM2.GC.spacing_from_affine(affine)
    codes = [index[n] for n in VESSELS[vessel]]
    iliac = np.isin(volume, codes[1:])
    if not (volume == codes[0]).any() or not (volume == codes[1]).any():
        return {"status": "empty label"}
    box = list(EM2.bbox(iliac, spacing, 25.0))
    box[2] = slice(box[2].start, min(volume.shape[2], int(box[2].stop + ABOVE_MM / spacing[2])))
    lateral = EM2.bbox(np.isin(volume[:, :, box[2]], codes), spacing, 10.0)
    box = (lateral[0], lateral[1], box[2])
    vol, aff = volume[box], EM2.crop_affine(affine, box)
    masks = tuple(vol == c for c in codes)
    if not masks[0].any():
        return {"status": "the parent vessel lies outside the crop"}
    union = masks[0] | masks[1] | masks[2]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    renamed = dict(zip(EM2.VEINS, codes))
    route, path = EM2.centerline(union, a, b, vol, renamed, aff, spacing)
    out = {"status": "measured", "class26": EM2.MCG.classify_topology(masks)["class26"], "path": route["path"]}
    if path is not None:
        route["profile"] = EM2.diameter_profile(path, union, vol, renamed, aff)
        out["bottleneck_radius_mm"] = EM2.GC.bottleneck_radius(a, b, union, spacing)      # the largest ball that passes, without a centerline
        out.update(BT.narrowing(route))
    return out


def worker(task):
    row, root, vessel = task
    started = time.time()
    record = {k: row[k] for k in ("cohort", "case", "participant")}
    try:
        folder = pathlib.Path(root) / row["cohort"] / row["case"]
        index = EM2.total_index(folder)
        for grid, name in (("native", "native_multilabel"), ("inference", "internal_multilabel")):
            image = nib.load(str(folder / f"{name}.nii.gz"))
            record[grid] = one_grid(np.asanyarray(image.dataobj).astype(np.uint8), index, np.asarray(image.affine, float), vessel)
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name, default in (("shard", 0), ("shards", 1), ("workers", 1), ("limit", 0)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--vessel", choices=list(VESSELS), default="left_artery")
    args = parser.parse_args(argv)
    rows = json.load(open(args.manifest))[args.shard::args.shards]
    rows = rows[:args.limit] if args.limit else rows
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(str(out) + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for k, record in enumerate(pool.map(worker, [(r, args.grid_root, args.vessel) for r in rows]), 1):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["case"], record["status"], record["seconds"],
                  record.get("native", {}).get("narrowing_pct"), record.get("inference", {}).get("narrowing_pct"), record.get("error", ""), flush=True)
    os.replace(str(out) + ".partial", out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
