#!/usr/bin/env python3
"""What the vein voxels are that only one of two runs labels: the repeat (vessel network alone) and the standard run.

    python repeat_difference.py --repeat out/control --grid-root RUN --out repeat_difference.csv

The standard run writes the labels of its five networks one after the other, and a later network overwrites an earlier
one. The repeat holds the vessel network only. This script counts, for each vein label and examination, the voxels in one
run only, and how many of those that only the repeat holds carry an iliopsoas label in the standard run.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import tarfile

import nibabel as nib
import numpy as np
import pandas as pd

import examination_measures as EM2
from gpu_variants import CARDIAC


def compare(new, recorded, index):
    """One row per vein. `new` holds the vessel classes numbered 1 to 18, `recorded` the class numbers of the full task."""
    muscle = np.isin(recorded, [index["iliopsoas_left"], index["iliopsoas_right"]])
    rows = []
    for name in EM2.VEINS:
        a, b = new == CARDIAC.index(name) + 1, recorded == index[name]
        extra = a & ~b
        rows.append({"structure": name, "repeat": int(a.sum()), "standard": int(b.sum()), "only_repeat": int(extra.sum()),
                     "only_standard": int((b & ~a).sum()), "only_repeat_in_iliopsoas": int((extra & muscle).sum())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("repeat", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(pathlib.Path(args.repeat).glob("*.tar")):
        with tarfile.open(path) as tar:
            for item in tar:
                _, cohort, name = item.name.split("/")
                case = name.removesuffix(".nii.gz")
                new = np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(tar.extractfile(item).read())).dataobj)
                folder = pathlib.Path(args.grid_root) / cohort / case
                index = {n: int(i) for i, n in json.loads((folder / "internal_labels.json").read_text())["total_class_map"].items()}
                recorded = np.asanyarray(nib.load(folder / "internal_multilabel.nii.gz").dataobj).astype(np.uint8)
                rows += [{"cohort": cohort, "case": case, **row} for row in compare(new, recorded, index)]
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"finished: {len(rows)} rows")


if __name__ == "__main__":
    main()
