#!/usr/bin/env python3
"""Junctions between labels that divide one continuous structure, in reference annotations and in predictions.

    python structure_junctions.py annotations --released-zip ZIP --out OUT.jsonl --workers W
    python structure_junctions.py predictions --manifest M.json --grid-root ROOT --out OUT.jsonl --workers W [--shard I --shards N]

Every pair of PAIRS is one lumen, one tract, or one organ that the label set of TotalSegmentator divides; the list comes
from anatomy. Both sources are read on the 1.5-mm grid on which the network is trained and predicts. One JSON line per
examination holds, for each pair:

n           voxels of the two labels
linked      whether their largest components lie in one 26-connected component of the two labels together
gap_mm      if not, the smallest distance between the two largest components, box metric
between     the share of background on the straight segment between the closest points
end_mm      the distance from the closest points to the nearer end of the scan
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
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EM2)

PAIRS = {
    "great vessels": (("inferior_vena_cava", "iliac_vena_left"), ("inferior_vena_cava", "iliac_vena_right"),
                      ("aorta", "iliac_artery_left"), ("aorta", "iliac_artery_right"),
                      ("superior_vena_cava", "brachiocephalic_vein_left"), ("superior_vena_cava", "brachiocephalic_vein_right"),
                      ("aorta", "brachiocephalic_trunk"), ("aorta", "common_carotid_artery_left"), ("aorta", "subclavian_artery_left"),
                      ("brachiocephalic_trunk", "common_carotid_artery_right"), ("brachiocephalic_trunk", "subclavian_artery_right")),
    "heart": (("heart", "aorta"), ("heart", "superior_vena_cava"), ("heart", "inferior_vena_cava"), ("heart", "pulmonary_vein"),
              ("heart", "atrial_appendage_left")),
    "digestive tract": (("esophagus", "stomach"), ("stomach", "duodenum"), ("duodenum", "small_bowel"), ("small_bowel", "colon")),
    "nervous system": (("brain", "spinal_cord"),)}
ALL = tuple(pair for pairs in PAIRS.values() for pair in pairs)
NAMES = tuple(dict.fromkeys(name for pair in ALL for name in pair))


def key(pair):
    return " to ".join(pair)


def junction(volume, first, second, spacing):
    """One junction of a label map whose third axis runs along the body."""
    a, b = volume == first, volume == second
    out = {"n": [int(a.sum()), int(b.sum())]}
    if not all(out["n"]):
        return out
    spacing = np.asarray(spacing, float)
    box = EM2.bbox(a | b, spacing, 2 * float(max(spacing)))
    a, b = a[box], b[box]
    union = a | b
    a, b = EM2.MCG.largest_component26(a)[0], EM2.MCG.largest_component26(b)[0]
    out["linked"] = EM2.linked(union, a, b)
    if out["linked"]:
        return out
    pa, pb = np.argwhere(EM2.GC._surface(a)), np.argwhere(EM2.GC._surface(b))
    out["gap_mm"] = EM2.box_distance(pa, pb, spacing)
    distance, nearest = cKDTree(pa * spacing).query(pb * spacing)
    k = int(distance.argmin())
    p, q = pa[int(nearest[k])], pb[k]
    steps = np.linspace(0, 1, 4 * int(np.abs(p - q).max()) + 1)[:, None]
    line = np.unique(np.rint(p + steps * (q - p)).astype(int), axis=0)
    values = volume[box][tuple(line.T)]
    inside = values[(values != first) & (values != second)]
    out["between"] = float((inside == 0).mean()) if inside.size else None
    z = np.array([p[2], q[2]]) + box[2].start
    out["end_mm"] = float(min(z.min(), volume.shape[2] - 1 - z.max()) * spacing[2])
    return out


def junctions(volume, index, spacing):
    return {key(pair): junction(volume, index[pair[0]], index[pair[1]], spacing) for pair in ALL}


def annotation(task):
    path, prefix = task
    index, volume = {name: k for k, name in enumerate(NAMES, 1)}, None
    with zipfile.ZipFile(path) as archive:
        found = [n for n in archive.namelist() if n.startswith(f"{prefix}segmentations/") and n.endswith(".nii.gz")]
        names = {pathlib.PurePosixPath(n).name[: -len(".nii.gz")]: n for n in found}
        if set(NAMES) - set(names):
            raise ValueError(f"labels are missing: {sorted(set(NAMES) - set(names))}")
        for name in sorted(names, key=lambda n: n in index):          # the labels of PAIRS are written last
            image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(names[name])))
            mask = np.asanyarray(image.dataobj) > 0
            if volume is None:
                volume, affine = np.zeros(mask.shape, np.uint8), image.affine
            volume[mask] = index.get(name, 255)
    return volume, index, affine


def prediction(task):
    row, root = task
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    image = nib.load(str(folder / "internal_multilabel.nii.gz"))
    return np.asanyarray(image.dataobj).astype(np.uint8), EM2.total_index(folder), image.affine


def case(job):
    source, task, names = job
    record = dict(names)
    try:
        volume, index, affine = (annotation if source == "annotations" else prediction)(task)
        if int(np.argmax(np.abs(np.asarray(affine)[2, :3]))) != 2:
            raise ValueError("the third axis does not run along the body")
        spacing = tuple(float(x) for x in np.linalg.norm(np.asarray(affine)[:3, :3], axis=0))
        record.update(spacing=spacing, length_mm=volume.shape[2] * spacing[2], junctions=junctions(volume, index, spacing), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("annotations", "predictions"))
    parser.add_argument("--released-zip")
    parser.add_argument("--manifest")
    parser.add_argument("--grid-root")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.source == "annotations":
        found = sorted(n for n in zipfile.ZipFile(args.released_zip).namelist() if n.endswith("/ct.nii.gz"))
        jobs = [("annotations", (args.released_zip, n[: -len("ct.nii.gz")]), {"cohort": "released", "case": n.split("/")[-2]}) for n in found]
    else:
        jobs = [("predictions", (r, args.grid_root), {"cohort": r["cohort"], "case": r["case"], "participant": r["participant"]})
                for r in json.load(open(args.manifest))]
    jobs, failed = jobs[args.shard::args.shards][: args.limit or None], 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(case, jobs):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(jobs)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
