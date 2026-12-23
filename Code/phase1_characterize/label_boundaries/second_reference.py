#!/usr/bin/env python3
"""The diameter measurement with a second set of labels, on two more datasets.

    python second_reference.py flare    --zip FLARE22Train.zip --out OUT.jsonl                              (GPU)
    python second_reference.py released --zip ZIP --predictions DIR --out OUT.jsonl [--workers W]           (CPU)
    python second_reference.py labels   --predictions DIR [DIR ...] --out OUT.jsonl [--workers W]           (CPU)

flare      The 50 labeled CTs of the FLARE22 challenge have a label of the inferior vena cava from another
           annotation project. The vessels are predicted, and the diameter is measured as in AMOS
           (reference_measurement.py): with the predicted vena cava, with the reference one in its place, and with both.
released   The released annotations and the predictions on the same CTs (gpu_variants.py, variant `released`), each measured
           with the same code: the left iliac vein from the vena cava, and the left iliac artery from the aorta.
labels     The same two vessels on the label maps that gpu_variants.py and vista3d_run.py kept for the other settings and for
           VISTA3D, on the grid on which each network predicted.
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


RM, AC, GV = _module("reference_measurement"), _module("arterial_control"), _module("gpu_variants")
EM2 = RM.EM2
FLARE = {"aorta": 5, "inferior_vena_cava": 6}
VESSELS = EM2.VEINS + AC.VESSELS["left_artery"]


def image(archive, name):
    return nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(name)))


def square(affine):
    """The same grid without the rounding of its header. A grid along the body axes (cosines below 0.001) becomes exactly
    that; a rotated one gets the nearest matrix with perpendicular axes. grid_spacing refuses axes that are really skewed."""
    affine = np.asarray(affine, float)
    spacing = GV.grid_spacing(affine)
    unit = affine[:3, :3] / spacing
    exact = np.diag(np.sign(np.diag(unit)))
    if np.abs(unit - exact).max() < 1e-3:
        return np.diag([*(spacing * np.diag(exact)), 1.0])
    left, _, right = np.linalg.svd(unit)
    out = affine.copy()
    out[:3, :3] = (left @ right) * spacing
    return out


def low_end(mask, affine):
    """The height of the lower end of the largest component along the body, in mm."""
    points = np.argwhere(EM2.MCG.largest_component26(mask)[0])
    return float((points @ affine[2, :3] + affine[2, 3]).min())


def swap(predicted, truth, index, affine):
    """The three measurements of reference_measurement.case, for a predicted label map and a reference vena cava."""
    ivc, left, right = (predicted == index[name] for name in EM2.VEINS)
    out = {"predicted": RM.measure((ivc, left, right), index, affine),
           "reference": RM.measure((truth, left & ~truth, right & ~truth), index, affine) if truth.any() else {"class26": "nonmeasurable"},
           "both": RM.measure((ivc | truth, left & ~truth, right & ~truth), index, affine),
           "n_predicted": int(ivc.sum()), "n_reference": int(truth.sum()), "ivc_dice": GV.dice(ivc, truth)}
    if ivc.any() and truth.any():
        out["reference_ends_lower_mm"] = low_end(ivc, affine) - low_end(truth, affine)
    return out


def flare(args):
    from totalsegmentator.map_to_binary import class_map
    index, capture, failed = {name: int(k) for k, name in class_map["total"].items()}, GV.Capture(), 0
    archive = zipfile.ZipFile(args.zip)
    images = sorted(n for n in archive.namelist() if n.endswith("_0000.nii.gz") and "__MACOSX" not in n)
    labels = {pathlib.PurePosixPath(n).name: n for n in archive.namelist() if n.endswith(".nii.gz") and "__MACOSX" not in n and n not in images}
    with open(args.out + ".partial", "w") as stream:
        for name in images[: args.limit or None]:
            started, case = time.time(), pathlib.PurePosixPath(name).name.replace("_0000.nii.gz", "")
            record = {"cohort": "FLARE22", "case": case}
            try:
                ct, reference = image(archive, name), image(archive, labels[f"{case}.nii.gz"])
                if ct.shape != reference.shape or not np.allclose(ct.affine, reference.affine, atol=1e-2):
                    raise ValueError("the CT and its labels do not share a grid")
                output, inference = GV.predict_cardiac(ct, capture)
                predicted, affine = np.asanyarray(output.dataobj).astype(np.uint8), square(np.asarray(output.affine, float))
                truth = np.asanyarray(reference.dataobj).astype(np.uint8)
                record["aorta_dice"] = GV.dice(predicted == index["aorta"], truth == FLARE["aorta"])
                record.update(swap(predicted, truth == FLARE["inferior_vena_cava"], index, affine))
                record.update(spacing=[float(x) for x in ct.header.get_zooms()[:3]], status="ok",
                              inference=GV.light_measure(np.asanyarray(inference.dataobj), index, np.asarray(inference.affine, float)))
            except Exception as error:   # kept by case and counted; never hidden
                capture.image, failed = None, failed + 1
                record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
            record["seconds"] = round(time.time() - started, 1)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(images)} examinations, {failed} failed")
    return failed


def both_vessels(volume, index, affine):
    vein = RM.measure(tuple(volume == index[n] for n in EM2.VEINS), index, affine)
    return {"vein": vein, "artery": AC.one_grid(volume, index, affine)}


def released_case(task):
    path, tar, member, case = task
    record = {"cohort": "released", "case": case}
    try:
        index = {name: k for k, name in enumerate(GV.CARDIAC, 1)}
        with tarfile.open(tar) as archive:
            predicted = nib.Nifti1Image.from_bytes(gzip.decompress(archive.extractfile(member).read()))
        truth = np.zeros(predicted.shape, np.uint8)
        with zipfile.ZipFile(path) as archive:
            for name in VESSELS:
                truth[np.asanyarray(image(archive, f"{case}/segmentations/{name}.nii.gz").dataobj) > 0] = index[name]
        affine = square(np.asarray(predicted.affine, float))
        record.update(annotation=both_vessels(truth, index, affine), prediction=both_vessels(np.asanyarray(predicted.dataobj).astype(np.uint8), index, affine), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


VISTA3D_ORDER = ("aorta", "inferior_vena_cava", "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right")


def kept_index(variant):
    """The numbers of the vessels in a kept label map: vista3d_run.py numbers its six prompts, gpu_variants.py the cardiovascular classes."""
    order = VISTA3D_ORDER if variant == "vista3d" else GV.CARDIAC
    index = {name: k for k, name in enumerate(order, 1)}
    for names in EM2.JUNCTIONS.values():        # a name without a label gets a number that never occurs
        for name in names:
            index.setdefault(name, 200 + len(index))
    return index


def kept_labels(task):
    tar, member = task
    variant, cohort, name = member.split("/")
    record = {"variant": variant, "cohort": cohort, "case": name.replace(".nii.gz", "")}
    try:
        with tarfile.open(tar) as archive:
            found = nib.Nifti1Image.from_bytes(gzip.decompress(archive.extractfile(member).read()))
        record.update(both_vessels(np.asanyarray(found.dataobj).astype(np.uint8), kept_index(variant), square(np.asarray(found.affine, float))), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def labels(args):
    tasks = []
    for folder in args.predictions:
        for tar in sorted(pathlib.Path(folder).glob("*.tar")):
            with tarfile.open(tar) as archive:
                tasks += [(str(tar), name) for name in archive.getnames()]
    if len({member for _, member in tasks}) != len(tasks):
        raise ValueError("a label map occurs in two archives")
    failed = 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(kept_labels, tasks[: args.limit or None], chunksize=2):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(tasks)} label maps, {failed} failed")
    return failed


def released(args):
    tasks, failed = [], 0
    for tar in sorted(pathlib.Path(args.predictions[0]).glob("released_*.tar")):
        with tarfile.open(tar) as archive:
            tasks += [(args.zip, str(tar), m, pathlib.PurePosixPath(m).name.replace(".nii.gz", "")) for m in archive.getnames()]
    tasks = tasks[: args.limit or None]
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(released_case, tasks):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(tasks)} examinations, {failed} failed")
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("flare", "released", "labels"))
    parser.add_argument("--zip", help="the archive of the reference labels; not used by `labels`")
    parser.add_argument("--predictions", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.source != "labels" and not args.zip:
        parser.error("--zip is required")
    return 1 if {"flare": flare, "released": released, "labels": labels}[args.source](args) else 0


if __name__ == "__main__":
    raise SystemExit(main())
