#!/usr/bin/env python3
"""The native label maps sampled at wider slice intervals.

    python sampling_experiment.py --manifest cases.json --grid-root ROOT --out sampling.csv --workers 8

Every examination whose slice interval is 1.5 mm or less is sampled at the nearest plane for intervals of 2.5, 3
and 5 mm with four offsets each. The dominant components of the native labels are followed to the sampled labels.
The sampling rule and the classification are the functions of connectivity_statistics.py; this script applies them to
the label maps of the run from which the other tables come. One row per examination, interval,
and offset.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for _p in sorted(pathlib.Path(__file__).resolve().parents[2].iterdir()):
    if _p.is_dir() and _p.name[0] not in "._" and str(_p) not in sys.path:
        sys.path.append(str(_p))

import connectivity_statistics as FS
import measure_collapsed_gap as MCG
import nibabel as nib
import numpy as np

VEINS = ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right")
TARGETS_MM, OFFSETS, LIMIT_MM = (2.5, 3.0, 5.0), (0.0, 0.25, 0.5, 0.75), 1.5


def sample(masks, interval):
    """One record per target interval and offset for three masks whose third axis is the slice axis."""
    baseline = MCG.classify_topology(masks)
    a, b = MCG.largest_component26(masks[0])[0], MCG.largest_component26(masks[1])[0]
    if FS._classify_fixed_grid(masks, a, b)["class26"] != baseline["class26"]:
        raise ValueError("the dominant components do not give the class of the native labels")
    records = []
    for target in TARGETS_MM:
        for offset in OFFSETS:
            planes = FS.nearest_neighbor_plane_indices(masks[0].shape[2], interval, target, offset)
            sampled = [m[:, :, planes] for m in masks]
            fixed = FS._classify_fixed_grid(sampled, a[:, :, planes], b[:, :, planes])
            records.append({"target_spacing_mm": target, "phase_fraction": offset, "sampled_planes": len(planes),
                            "baseline_class26": baseline["class26"], "baseline_class6": baseline["class6"],
                            "fixed_class26": fixed["class26"], "fixed_class6": fixed["class6"],
                            "primary_label_lost": int(not sampled[0].any() or not sampled[1].any())})
    return records


def run(task):
    row, root = task
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    image = nib.load(str(folder / "native_multilabel.nii.gz"))
    interval = float(np.linalg.norm(image.affine[:3, 2]))
    if interval > LIMIT_MM + 1e-3:
        return []
    index = {n: int(i) for i, n in json.loads((folder / "internal_labels.json").read_text())["total_class_map"].items()}
    volume = np.asanyarray(image.dataobj).astype(np.uint8)
    masks = [volume == index[name] for name in VEINS]
    if not masks[0].any() or not masks[1].any():
        return []
    used = np.argwhere(masks[0] | masks[1] | masks[2])
    low, high = used[:, :2].min(axis=0), used[:, :2].max(axis=0) + 1
    masks = [m[low[0]:high[0], low[1]:high[1]] for m in masks]        # every plane is kept, so the offsets keep their origin
    base = {"cohort": row["cohort"], "case": row["case"], "participant": row["participant"], "native_spacing_mm": interval}
    return [{**base, **r} for r in sample(masks, interval)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    import pandas as pd
    tasks = [(row, args.grid_root) for row in json.load(open(args.manifest))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run, tasks, chunksize=4) for r in part]
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"finished: {table[['cohort', 'case']].drop_duplicates().shape[0]} examinations, {len(table)} rows")


if __name__ == "__main__":
    main()
