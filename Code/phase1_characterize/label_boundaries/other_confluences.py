#!/usr/bin/env python3
"""The diameter measurement at the junctions of the upper body.

    python other_confluences.py cohorts  --manifest all.json --grid-root ROOT --out OUT.jsonl [--workers W] [--shard I --shards N]
    python other_confluences.py released --zip ZIP --predictions DIR --out OUT.jsonl [--workers W]
    python other_confluences.py labels   --predictions DIR --out OUT.jsonl [--workers W]

cohorts    the predicted labels of the cohorts, on the native and on the inference grid
released   the released annotations and the predictions on the same CTs (gpu_variants.py, variant `released`)
labels     the label maps that gpu_variants.py kept for another setting or version (all 18 cardiovascular classes)

Five junctions are measured by arterial_control.one_grid, with the functions, lengths and thresholds of the iliocaval
junction: the superior vena cava with each brachiocephalic vein, the aorta with the brachiocephalic trunk and with the left
common carotid artery, and the brachiocephalic trunk with the right common carotid artery. The subclavian arteries are left
out: they turn downward beyond their first part, so the end of the path would not lie at the distal end of the label.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import pathlib
import tarfile
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SR = _module("second_reference")
AC, GV, EM2 = SR.AC, SR.GV, SR.EM2
NAMES = tuple(dict.fromkeys(n for names in AC.UPPER.values() for n in names))


def measure(volume, index, affine):
    return {vessel: AC.one_grid(volume, index, affine, vessel) for vessel in AC.UPPER}


def kept(tar, member):
    with tarfile.open(tar) as archive:
        found = nib.Nifti1Image.from_bytes(gzip.decompress(archive.extractfile(member).read()))
    return np.asanyarray(found.dataobj).astype(np.uint8), SR.square(np.asarray(found.affine, float))


def cohorts_case(task):
    row, root = task
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    index, out = EM2.total_index(folder), {}
    for grid, name in (("native", "native_multilabel"), ("inference", "internal_multilabel")):
        image = nib.load(str(folder / f"{name}.nii.gz"))
        out[grid] = measure(np.asanyarray(image.dataobj).astype(np.uint8), index, np.asarray(image.affine, float))
    return out


def released_case(task):
    path, tar, member, case = task
    index = {name: k for k, name in enumerate(GV.CARDIAC, 1)}
    predicted, affine = kept(tar, member)
    truth = np.zeros(predicted.shape, np.uint8)
    with zipfile.ZipFile(path) as archive:
        for name in NAMES:
            truth[np.asanyarray(SR.image(archive, f"{case}/segmentations/{name}.nii.gz").dataobj) > 0] = index[name]
    return {"annotation": measure(truth, index, affine), "prediction": measure(predicted, index, affine)}


def labels_case(task):
    tar, member, _ = task
    volume, affine = kept(tar, member)
    return {"inference": measure(volume, {name: k for k, name in enumerate(GV.CARDIAC, 1)}, affine)}


def run(task):
    kind, names, work = task
    started, record = time.time(), dict(names)
    try:
        record.update({"cohorts": cohorts_case, "released": released_case, "labels": labels_case}[kind](work), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return {**record, "seconds": round(time.time() - started, 1)}


def tasks(args):
    if args.source == "cohorts":
        return [("cohorts", {k: r[k] for k in ("cohort", "case", "participant")}, (r, args.grid_root)) for r in json.load(open(args.manifest))]
    out = []
    for tar in sorted(pathlib.Path(args.predictions).glob("*.tar")):
        with tarfile.open(tar) as archive:
            for member in archive.getnames():
                variant, cohort, name = member.split("/")
                case = name.replace(".nii.gz", "")
                work = (args.zip, str(tar), member, case) if args.source == "released" else (str(tar), member, case)
                out.append((args.source, {"variant": variant, "cohort": cohort, "case": case}, work))
    if len({(n["cohort"], n["case"]) for _, n, _ in out}) != len(out):
        raise ValueError("a label map occurs in two archives")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("cohorts", "released", "labels"))
    for name in ("manifest", "grid-root", "zip", "predictions"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--out", required=True)
    for name, default in (("shard", 0), ("shards", 1), ("workers", 1), ("limit", 0)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args(argv)
    todo = tasks(args)[args.shard::args.shards]
    todo = todo[: args.limit or None]
    out, failed = pathlib.Path(args.out), 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(run, todo, chunksize=2):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
    os.replace(f"{out}.partial", out)
    print(f"finished: {len(todo)} examinations, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
