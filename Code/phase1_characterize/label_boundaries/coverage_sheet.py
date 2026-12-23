#!/usr/bin/env python3
"""Coronal maximum-intensity projections of the examinations excluded for coverage, for a check by eye.

    python coverage_sheet.py --coverage coverage.jsonl --data DATA --out coverage_exclusions.png

Each panel shows the whole scan with its lowest plane at the bottom. The dashed line marks the lowest voxel of the
predicted inferior vena cava. Nothing is measured here; the sheet repeats no exclusion rule.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402


def ct_path(data, row):
    folder = pathlib.Path(data, row["cohort"])
    if row["cohort"] == "SAROS":
        return folder / row["case"] / "image.nii.gz"
    found = [p for p in folder.rglob(row["ct_file"]) if p.parent.name.startswith("images")]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} CTs for {row['case']}")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("coverage", "data", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    rows = [r for r in map(json.loads, open(args.coverage)) if r["reason"] == "excluded for coverage"]
    fig, axes = plt.subplots(4, 8, figsize=(16, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows):
        path = ct_path(args.data, r)
        image = nib.as_closest_canonical(nib.load(path))
        data = np.asanyarray(image.dataobj, dtype=np.float32)
        x, _, z = image.header.get_zooms()[:3]
        view = data.max(axis=1).T[:, ::-1]                       # right side of the participant on the left
        ax.imshow(view, origin="lower", cmap="gray", vmin=-50, vmax=900, extent=(0, view.shape[1] * x, 0, view.shape[0] * z))
        ax.axhline(r["ivc_end_above_scan_end_mm"], color="tab:cyan", ls="--", lw=1.2)
        ax.set_title(f"{r['cohort']} {r['case']}, {view.shape[0] * z:.0f} mm", fontsize=8)
        print(r["case"], path.name, data.shape, flush=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("finished", len(rows))


if __name__ == "__main__":
    main()
