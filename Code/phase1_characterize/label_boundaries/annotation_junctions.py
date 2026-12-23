#!/usr/bin/env python3
"""The vascular junctions in the released TotalSegmentator annotations.

    python annotation_junctions.py --released-zip ZIP --out OUT.jsonl --workers W

One JSON line per released case: for every junction of examination_measures.JUNCTIONS, the size of both labels, whether
their largest components are joined, and whether the label of the branch touches the edge of the image; and the class of
the inferior vena cava with the left iliac vein. The archive is read in place and nothing is extracted.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import pathlib
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EM2)
NAMES = tuple(dict.fromkeys(tuple(EM2.VEINS) + tuple(n for pair in EM2.JUNCTIONS.values() for n in pair)))


def measure(volume, index, spacing):
    out = {"junctions": EM2.junctions(volume, index, spacing), "class26": "nonmeasurable"}
    masks = tuple(volume == index[name] for name in EM2.VEINS)
    if masks[0].any() and masks[1].any():
        box = EM2.bbox(masks[0] | masks[1] | masks[2], spacing, 5.0)
        out["class26"] = EM2.MCG.classify_topology(tuple(m[box] for m in masks))["class26"]
    return out


def case(task):
    path, prefix = task
    record = {"cohort": "released", "case": prefix.rstrip("/").split("/")[-1]}
    try:
        index, volume = {name: k for k, name in enumerate(NAMES, 1)}, None
        with zipfile.ZipFile(path) as archive:
            for name in NAMES:
                image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(f"{prefix}segmentations/{name}.nii.gz")))
                mask = np.asanyarray(image.dataobj) > 0
                if volume is None:
                    volume, spacing = np.zeros(mask.shape, np.uint8), tuple(float(x) for x in np.linalg.norm(image.affine[:3, :3], axis=0))
                volume[mask] = index[name]
        record.update(measure(volume, index, spacing), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--released-zip", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    names = zipfile.ZipFile(args.released_zip).namelist()
    tasks = [(args.released_zip, n[: -len("ct.nii.gz")]) for n in sorted(names) if n.endswith("/ct.nii.gz")]
    tasks, failed = tasks[: args.limit or None], 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(case, tasks, chunksize=4):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(tasks)} cases, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
