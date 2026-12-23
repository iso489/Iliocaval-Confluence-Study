#!/usr/bin/env python3
"""Where the gaps of the network come from: the predictions of TotalSegmentator in the released CTs against the annotations of the same CTs.

    python gap_origin.py --released-zip ZIP --predictions DIR --out OUT.jsonl --workers W

DIR holds the tar files of `gpu_variants.py --variant released` (the label maps on the grid on which the network predicts, which is
the grid of the released CTs). One JSON line per CT, for the inferior vena cava with the left and with the right iliac vein, and for
the aorta with the left common iliac artery as the comparison. In every CT in which both labels exist in both label maps:

joined      whether a path of labeled voxels leads from one trunk to the other, in the annotation and in the prediction. The voxels of
            the third vessel of the confluence count as labeled.
gap         the voxels between the two trunks (the same corridor as in examination_measures.py), without the voxels that are labeled.
content     what the other label map says at these voxels: vessel, no label, or another structure. For the gap of the prediction it tells
            whether the annotation leaves the same voxels empty (the network repeats a gap of its labels) or labels them as vessel (the
            network leaves out what its labels hold).
hu          the attenuation in the gap, beside the gap (moved by 10 mm in four directions, unlabeled voxels), in the core of both trunks
            and in the psoas muscle, all with the outlines of the annotation. It tells whether the labels leave out vessel.
ends        the lower end of the trunk above the junction and the upper end of the branch, along the body axis.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import pathlib
import tarfile
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gpu_variants", HERE / "gpu_variants.py")
GV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GV)
EM2 = GV.EM2

JUNCTIONS = {"left iliac vein": ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"),
             "right iliac vein": ("inferior_vena_cava", "iliac_vena_right", "iliac_vena_left"),
             "left iliac artery": ("aorta", "iliac_artery_left", "iliac_artery_right")}
VESSELS = tuple(dict.fromkeys(name for names in JUNCTIONS.values() for name in names))
MUSCLES = ("iliopsoas_left", "iliopsoas_right")


def read(data):
    return nib.Nifti1Image.from_bytes(gzip.decompress(data))


def trunks(masks, spacing):
    """The two trunks, the labeled voxels of the junction, whether a path leads from one to the other, and the voxels of the gap."""
    union = masks[0] | masks[1] | masks[2]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    joined = EM2.linked(union, a, b)
    gap = np.zeros((0, 3), int)
    if not joined:
        pairs = EM2.GC.closest_pairs(a, b, spacing)
        gap = np.argwhere(EM2.GC.segment_corridor(pairs["minimizers"][:200], a, b) & ~union)
    return a, b, union, joined, gap


def content(voxels, labels, codes):
    values = labels[tuple(voxels.T)]
    return {"n": len(values), "vessel": int(np.isin(values, codes).sum()), "unlabeled": int((values == 0).sum())}


def beside(gap, labels, spacing):
    """The gap moved by 10 mm to each side, to the front and to the back: four sets, each only with voxels without a label."""
    out = []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        shift = np.zeros(3, int)
        shift[axis] = sign * int(round(EM2.CONTROL_SHIFT_MM / spacing[axis]))
        moved = gap + shift
        moved = moved[((moved >= 0) & (moved < labels.shape)).all(axis=1)]
        out.append(moved[labels[tuple(moved.T)] == 0])
    return out


def median(ct, voxels):
    return float(np.median(ct[tuple(voxels.T)])) if len(voxels) else None


def ends(mask, affine):
    z = np.argwhere(mask.any(axis=(0, 1)))[:, 0] * affine[2, 2] + affine[2, 3]
    return [float(z.min()), float(z.max())]


def junction(names, truth, predicted, ct, affine, spacing):
    codes = [VESSELS.index(n) + 1 for n in names]
    masks = {"annotation": [truth == c for c in codes], "prediction": [predicted == c for c in codes]}
    if any(not m[k].any() for m in masks.values() for k in (0, 1)):
        return {"state": "a label is absent", "absent": {s: [bool(not x.any()) for x in m[:2]] for s, m in masks.items()}}
    box = EM2.bbox(np.isin(truth, codes) | np.isin(predicted, codes), spacing, 25.0)
    maps = {"annotation": truth[box], "prediction": predicted[box]}
    values, where = ct[box], EM2.crop_affine(affine, box)
    out = {"state": "ok"}
    for source, other in (("annotation", "prediction"), ("prediction", "annotation")):
        a, b, union, joined, gap = trunks([maps[source] == c for c in codes], spacing)
        part = {"joined": joined, "gap_mm": 0.0 if joined else EM2.bridging_gap(union, a, b, spacing)[0], "voxels": [int(a.sum()), int(b.sum())],
                "trunk_z": ends(a, where), "branch_z": ends(b, where)}
        if len(gap):
            part["gap"] = content(gap, maps[other], codes)
            part["gap_xyz"] = [float(x) for x in EM2.world(gap, where).mean(axis=0)]
            part["hu"] = {"gap": median(values, gap), "beside": [median(values, v) for v in beside(gap, maps[source], spacing)]}
        if source == "annotation":
            cores = [EM2.core_of(m, spacing) for m in (a, b)]
            part["core_hu"] = [median(values, np.argwhere(c)) for c in cores]
            part["core_sd"] = [float(values[c].std()) if c.any() else None for c in cores]
        out[source] = part
    return out


def load(task, vessels=None):
    """Annotation, prediction (both with the codes of `vessels`, by default VESSELS), CT and muscle of one released CT on the grid of the prediction, and its affine."""
    path, archive_of_predictions, member, name = task
    vessels = vessels or VESSELS
    with tarfile.open(archive_of_predictions) as tar:
        image = read(tar.extractfile(member).read())
    lut = np.zeros(len(GV.CARDIAC) + 1, np.uint8)
    for k, vessel in enumerate(vessels, 1):
        lut[GV.CARDIAC.index(vessel) + 1] = k
    predicted = lut[np.asanyarray(image.dataobj)]
    with zipfile.ZipFile(path) as archive:
        prefix = next(n for n in archive.namelist() if n.endswith(f"{name}/ct.nii.gz"))[: -len("ct.nii.gz")]
        ct_image = read(archive.read(prefix + "ct.nii.gz"))
        truth = np.zeros(ct_image.shape, np.uint8)
        for k, vessel in enumerate(vessels, 1):
            truth[np.asanyarray(read(archive.read(f"{prefix}segmentations/{vessel}.nii.gz")).dataobj) > 0] = k
        muscle = np.zeros(ct_image.shape, bool)
        for vessel in MUSCLES:
            muscle |= np.asanyarray(read(archive.read(f"{prefix}segmentations/{vessel}.nii.gz")).dataobj) > 0
    ct = np.asanyarray(ct_image.dataobj).astype(np.float32)
    affine = np.asarray(ct_image.affine, float)
    # the label maps of the network are in the canonical orientation; the annotation is turned to it as well
    turn = nib.orientations.ornt_transform(nib.io_orientation(affine), nib.io_orientation(image.affine))
    moved = affine @ nib.orientations.inv_ornt_aff(turn, ct.shape)
    ct, truth, muscle = (nib.orientations.apply_orientation(x, turn) for x in (ct, truth, muscle.astype(np.uint8)))
    if predicted.shape != ct.shape or not np.allclose(moved, image.affine, atol=0.05):
        raise ValueError(f"the grids differ: {predicted.shape} and {ct.shape}")
    return truth, predicted, ct, muscle > 0, np.asarray(moved, float)


def case(task):
    record = {"cohort": "released", "case": task[3]}
    try:
        truth, predicted, ct, inside, moved = load(task)
        spacing = GV.grid_spacing(moved)
        record["muscle_hu"] = float(np.median(ct[inside])) if inside.sum() >= 100 else None
        record["spacing"] = [float(x) for x in spacing]
        record["junctions"] = {key: junction(names, truth, predicted, ct, moved, spacing) for key, names in JUNCTIONS.items()}
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def main(argv=None, case=case, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--released-zip", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    tasks = []
    for path in sorted(pathlib.Path(args.predictions).glob("*.tar")):
        with tarfile.open(path) as tar:
            tasks += [(args.released_zip, str(path), m.name, m.name.split("/")[-1][: -len(".nii.gz")]) for m in tar.getmembers() if m.size]
    names = [t[3] for t in tasks]
    if len(set(names)) != len(names):
        raise SystemExit("a CT has more than one prediction")
    tasks, failed = tasks[: args.limit or None], 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(case, tasks, chunksize=2):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(tasks)} CTs, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
