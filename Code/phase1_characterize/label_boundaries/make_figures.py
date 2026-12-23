#!/usr/bin/env python3
"""Draw the seven figures.

    python make_figures.py --places PLACES.json --cases CASES.json --renderings DIR --out OUTDIR [--only 2 4]

PLACES.json: the result tables and the measurements of single examinations (places.json in this folder, read from the root of the repository).
CASES.json:  the folder of each example, by panel (for instance "3a"), and the predictions of the experiment.
renderings:  image2.png to image5.png, the three-dimensional pictures of Figures 2 and 7.
CTs, label maps, and renderings are not distributed, so this script needs your own copies. source_data.py writes what every
chart shows from the published tables and measurements alone.
The numbers of the figures are compared with the result tables first, and nothing is drawn if one differs. Every state that
a picture shows (joined, gap, no path) is computed again from its label map. Figure_N_pictures.json tells how the pictures
of a figure were made.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import platform

import figure_cases
import figure_data
import figure_kept
import figure_new
import figure_pictures
import source_data

FIGURES = {1: figure_cases.figure_1, 2: figure_kept.figure_2, 3: figure_cases.figure_3, 4: figure_new.figure_4, 5: figure_new.figure_5, 6: figure_new.figure_6, 7: figure_kept.figure_7}
KEPT = (2, 7)


def manifest(number, notes):
    """How the pictures of one figure were made. Files are named by their role and their SHA-256 sum, examinations by their public name."""
    sums = {}
    for note in notes:
        folder = note.pop("folder")
        if folder and folder not in sums:
            files = [f for f in sorted(pathlib.Path(folder).glob("*.nii.gz"))]
            sums[folder] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        note["case"] = source_data.short(note["case"].split("/")[-1])
        note["files_sha256"] = sums.get(folder, {})
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "nibabel", "matplotlib", "pyvista", "vtk", "pillow")}
    return {"figure": number, "python": platform.python_version(), "packages": versions, "pictures": notes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("places", "cases", "renderings", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--only", type=int, nargs="*", choices=sorted(FIGURES), default=sorted(FIGURES))
    args = parser.parse_args(argv)
    data = figure_data.Data(json.loads(pathlib.Path(args.places).read_text()))
    print(len(figure_data.check(data)), "numbers agree with the result tables")
    cases = json.loads(pathlib.Path(args.cases).read_text())
    kept = figure_kept.crops(args.renderings) if set(args.only) & set(KEPT) else None
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n in args.only:
        figure_pictures.MANIFEST.clear()
        FIGURES[n](data, *([kept] if n in KEPT else []), cases, out)
        if figure_pictures.MANIFEST:
            (out / f"Figure_{n}_pictures.json").write_text(json.dumps(manifest(n, figure_pictures.MANIFEST), indent=1) + "\n")
        print("Figure", n)


if __name__ == "__main__":
    main()
