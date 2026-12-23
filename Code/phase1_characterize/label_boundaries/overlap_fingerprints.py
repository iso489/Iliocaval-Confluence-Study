#!/usr/bin/env python3
"""Search for shared examinations between the evaluation cohorts and the released training set.

    python overlap_fingerprints.py cohort --manifest cases.json --grid-root ROOT --out cohort_volumes.csv
    python overlap_fingerprints.py released --released-zip ZIP --out released_volumes.csv

The fingerprint of an examination is the set of volumes of its organs and vertebrae that lie wholly inside the
scan, all on a 1.5-mm grid. The distance between two examinations is the median absolute difference of the
log volumes over their shared complete structures. Two positive controls fix the search radius: the same CT
annotated and predicted (released examinations), and the same person scanned twice (repeat autoPET
examinations). Bone volumes change little between two scans of one adult, so they are also used alone.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

BONES = tuple(f"vertebrae_T{k}" for k in range(6, 13)) + tuple(f"vertebrae_L{k}" for k in range(1, 6)) + (
    "vertebrae_S1", "sacrum", "hip_left", "hip_right")
SOFT = ("spleen", "kidney_right", "kidney_left", "liver", "stomach", "pancreas", "heart", "adrenal_gland_right",
        "adrenal_gland_left", "lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
        "lung_middle_lobe_right", "lung_lower_lobe_right")
STRUCTURES = BONES + SOFT
MIN_SHARED = 6


def border_labels(volume):
    faces = [volume[0], volume[-1], volume[:, 0], volume[:, -1], volume[:, :, 0], volume[:, :, -1]]
    return np.unique(np.concatenate([np.unique(f) for f in faces]))


def fingerprint(volume, affine, index):
    """Volumes in mL of the structures that lie wholly inside a label map; NaN for the others."""
    counts, edge = np.bincount(volume.ravel(), minlength=256), set(border_labels(volume).tolist())
    cc = float(np.abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000
    return {n: counts[index[n]] * cc if counts[index[n]] and index[n] not in edge else np.nan for n in STRUCTURES}


def cohort_case(task):
    row, root = task
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    index = {n: int(i) for i, n in json.loads((folder / "internal_labels.json").read_text())["total_class_map"].items()}
    image = nib.load(str(folder / "internal_multilabel.nii.gz"))
    return {"cohort": row["cohort"], "case": row["case"], "participant": row["participant"],
            **fingerprint(np.asanyarray(image.dataobj).astype(np.uint8), image.affine, index)}


def released_case(task):
    path, prefix = task
    out = {"cohort": "released", "case": prefix.rstrip("/").split("/")[-1]}
    with zipfile.ZipFile(path) as archive:
        for name in STRUCTURES:
            image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(f"{prefix}segmentations/{name}.nii.gz")))
            mask = np.asanyarray(image.dataobj) > 0
            n = int(mask.sum())
            whole = n and not any(f.any() for f in (mask[0], mask[-1], mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1]))
            out[name] = n * float(np.abs(np.linalg.det(image.affine[:3, :3]))) / 1000 if whole else np.nan
    return out


def distances(a, b, names):
    """Median absolute log-volume difference for every pair, NaN below MIN_SHARED shared structures."""
    x, y = np.log(a[list(names)].to_numpy(float)), np.log(b[list(names)].to_numpy(float))
    out = np.full((len(x), len(y)), np.nan, np.float32)
    for i in range(len(x)):
        d = np.abs(y - x[i])
        enough = np.isfinite(d).sum(axis=1) >= MIN_SHARED
        if enough.any():
            out[i, enough] = np.nanmedian(d[enough], axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("cohort", "released"))
    parser.add_argument("--manifest")
    parser.add_argument("--grid-root")
    parser.add_argument("--released-zip")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "cohort":
        tasks, function = [(r, args.grid_root) for r in json.load(open(args.manifest))], cohort_case
    else:
        names = zipfile.ZipFile(args.released_zip).namelist()
        tasks = [(args.released_zip, n[: -len("ct.nii.gz")]) for n in sorted(names) if n.endswith("/ct.nii.gz")]
        function = released_case
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(function, tasks, chunksize=4))
    import pandas as pd                     # not in the environment of gpu_variants.py, which imports this module
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"finished: {len(rows)} examinations")


if __name__ == "__main__":
    main()
