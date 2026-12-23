#!/usr/bin/env python3
"""Checks against annotations that do not come from TotalSegmentator.

    python reference_checks.py amos --manifest cases.json --grid-root ROOT --study-root STUDY --out OUT.jsonl
    python reference_checks.py coverage --manifest cases.json --grid-root ROOT --study-root STUDY --out OUT.jsonl

amos      AMOS examinations with public reference labels (training and validation sets). The reference inferior vena
          cava is compared with the predicted one: overlap, caudal end, attenuation of the eroded core; then the
          left iliac junction is tested again with the reference cava in place of the predicted one.
coverage  every AMOS or SAROS examination that was exported but not analyzed for coverage, and every examination
          with an empty left iliac label. The caudal reach of the scan is described by sources that do not use
          the model: reference pelvic organs (AMOS), reference body parts and regions (SAROS), and bone on the CT.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import pathlib
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EM2)

AMOS_AORTA, AMOS_IVC, AMOS_BLADDER, AMOS_PROSTATE = 8, 9, 14, 15
BONE_HU = 200
BASELINE = "Segmentations/Phase1_TotalSegmentator_2.17.0_baseline"


def on_grid(path, like, dtype=np.uint8):
    image = nib.load(str(path))
    if image.shape[:3] != like.shape[:3] or not np.allclose(image.affine, like.affine, atol=1e-2):
        raise ValueError(f"{pathlib.Path(path).name} does not share the CT grid")
    return np.asanyarray(image.dataobj).astype(dtype)


def dice(a, b):
    total = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / total if total else None


def reach(mask, affine):
    planes = np.flatnonzero(mask.any(axis=(0, 1)))
    z = planes * affine[2, 2] + affine[2, 3]
    return [float(z.min()), float(z.max())] if len(z) else None


def amos_manual_path(study, case):
    for folder in ("labelsTr", "labelsVa"):
        path = pathlib.Path(study) / "Data/AMOS/amos22" / folder / f"{case}.nii.gz"
        if path.is_file():
            return path
    return None


def lower_core(mask, affine, spacing, ct):
    main, _, _ = EM2.MCG.largest_component26(mask)
    z = np.argwhere(main) @ affine[2, :3]
    keep = np.zeros_like(mask)
    keep[tuple(np.argwhere(main)[z <= z.min() + EM2.LOWER_SEGMENT_MM].T)] = True
    return EM2.summary(ct.data[EM2.core_of(keep, spacing)])


def amos_case(row, root, study):
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    index = EM2.total_index(folder)
    native = nib.load(str(folder / "native_multilabel.nii.gz"))
    affine = np.asarray(native.affine, float)
    spacing = EM2.GC.spacing_from_affine(affine)
    ct = EM2.CT(row["ct_path"])
    predicted = np.asanyarray(native.dataobj).astype(np.uint8)
    manual = on_grid(amos_manual_path(study, row["case"]), native)
    out = {"slice_mm": float(spacing[2])}
    ivc, truth = predicted == index["inferior_vena_cava"], manual == AMOS_IVC
    left, right = predicted == index["iliac_vena_left"], predicted == index["iliac_vena_right"]
    out["n_manual"], out["n_predicted"] = int(truth.sum()), int(ivc.sum())
    out["aorta_dice"] = dice(predicted == index["aorta"], manual == AMOS_AORTA)
    if not truth.any() or not ivc.any() or not left.any():
        return {**out, "measurable": False}
    out["measurable"] = True
    out["ivc_dice"] = dice(ivc, truth)
    out["manual_z"], out["predicted_z"] = reach(truth, affine), reach(ivc, affine)
    out["left_z"] = reach(left, affine)
    low = out["manual_z"][0]
    planes = np.arange(manual.shape[2]) * affine[2, 2] + affine[2, 3]
    band = (planes >= low) & (planes <= low + 30.0)
    out["ivc_dice_lowest_30mm"] = dice(ivc[:, :, band], truth[:, :, band])
    union = ivc | left | right
    out["manual_not_in_any_vein_label"] = float((truth & ~union).sum() / truth.sum())
    out["manual_called_left_iliac"] = float((truth & left).sum() / truth.sum())
    out["manual_called_right_iliac"] = float((truth & right).sum() / truth.sum())
    predicted_class = EM2.MCG.classify_topology((ivc, left, right))["class26"]
    out["predicted_class"] = predicted_class
    a, b = EM2.GC.dominant_components(ivc, left)
    pairs = EM2.GC.closest_pairs(a, b, spacing)
    out["predicted_gap_mm"] = pairs["d_box"]
    if pairs["d_box"] > 0:
        corridor = EM2.GC.segment_corridor(pairs["minimizers"][:200], a, b)
        n = int(corridor.sum())
        out["corridor_voxels"] = n
        out["corridor_in_manual_ivc"] = float((corridor & truth).sum() / n) if n else None
    # the manual cava replaces the predicted one; iliac voxels inside it keep their iliac label only outside it
    replaced = (truth, left & ~truth, right & ~truth)
    if replaced[1].any():
        out["manual_class"] = EM2.MCG.classify_topology(replaced)["class26"]
        a2, b2 = EM2.GC.dominant_components(replaced[0], replaced[1])
        out["manual_gap_mm"] = EM2.GC.closest_pairs(a2, b2, spacing)["d_box"]
    joined = (ivc | truth, left & ~truth, right & ~truth)
    if joined[1].any():
        out["either_class"] = EM2.MCG.classify_topology(joined)["class26"]
    out["core_manual"] = lower_core(truth, affine, spacing, ct)
    out["core_predicted"] = lower_core(ivc, affine, spacing, ct)
    return out


def bone_reach(ct_data, spacing):
    """Lateral extent of bone in the caudal 15 mm, and the first plane (from below) with wide pelvic bone.

    A lumbar vertebra spans about 100 mm with its transverse processes. Bone more than 65 mm from the midline
    on both sides, within 80 mm behind or in front of the vertebral column, is taken as pelvis or femur.
    """
    n = max(int(round(15.0 / spacing[2])), 1)
    out = {}
    body = ct_data > -300
    widths = []
    for k in range(ct_data.shape[2]):
        labels, count = ndi.label(ndi.binary_opening(body[::2, ::2, k], iterations=2))
        if not count:
            widths.append(None)
            continue
        main = labels == 1 + int(np.argmax(ndi.sum(np.ones_like(labels), labels, range(1, count + 1))))
        x = np.flatnonzero(main.any(axis=1))
        middle = (x.min() + x.max()) / 2
        bone = ndi.binary_opening(ct_data[::2, ::2, k] > BONE_HU, iterations=1) & main
        pieces, m = ndi.label(bone)
        size = ndi.sum(bone, pieces, range(1, m + 1)) if m else []
        mm = 4 * spacing[0] * spacing[1]
        offset = (np.arange(bone.shape[0]) - middle) * 2 * spacing[0]
        big = np.isin(pieces, [i + 1 for i, s in enumerate(size) if s * mm > 300])      # larger than a rib section
        lateral = offset[np.flatnonzero(big.any(axis=1))]
        widths.append([float(lateral.min()), float(lateral.max())] if len(lateral) else None)
    pelvic = [bool(w and w[0] < -65 and w[1] > 65) for w in widths]
    out["planes_with_pelvic_bone"] = int(sum(pelvic))
    out["pelvic_bone_in_lowest_15mm"] = int(sum(pelvic[:n])) if n else 0
    out["mm_of_pelvic_bone"] = float(sum(pelvic) * spacing[2])
    return out


def above_scan_end(mask, affine):
    """Distance in mm from the lowest plane of the scan to the lowest plane of the mask; None if empty."""
    planes = np.flatnonzero(mask.any(axis=(0, 1)))
    if not len(planes):
        return None
    lowest = planes[0] if affine[2, 2] > 0 else mask.shape[2] - 1 - planes[-1]
    return float(lowest * np.linalg.norm(affine[:3, 2]))


def coverage_case(row, root, study):
    study = pathlib.Path(study)
    out = {"reason": row["reason"]}
    if row["cohort"] == "AMOS":
        path = next(p for p in ((study / "Data/AMOS/amos22" / d / f"{row['case']}.nii.gz")
                                for d in ("imagesTr", "imagesVa", "imagesTs")) if p.is_file())
    elif row.get("ct_path"):
        path = pathlib.Path(row["ct_path"])
    else:
        folder = study / "Data/SAROS" / row["case"]
        path = next(p for p in (folder / "image_original.nii.gz", folder / "image.nii.gz") if p.is_file())
    out["ct_file"] = path.name
    ct = EM2.CT(path)
    spacing = EM2.GC.spacing_from_affine(ct.affine)
    if ct.affine[2, 2] < 0:               # stored from head to feet: planes are counted from the feet
        ct.data = ct.data[:, :, ::-1]
    out["length_mm"] = float(ct.data.shape[2] * spacing[2])
    out["bone"] = bone_reach(ct.data, spacing)
    archived = study / BASELINE / row["cohort"] / row.get("mask_case", row["case"])
    if (archived / "segmentation.nii.gz").is_file():
        labels = nib.load(str(archived / "segmentation.nii.gz"))
        volume = np.asanyarray(labels.dataobj).astype(np.uint8)
        index = {k: v for k, v in EM2.total_index(next((pathlib.Path(root) / "AMOS").iterdir())).items()}
        out["levels"] = EM2.levels(volume, index, np.asarray(labels.affine, float))
        out["veins"] = {n: int((volume == index[n]).sum()) for n in EM2.VEINS}
        out["ivc_end_above_scan_end_mm"] = above_scan_end(volume == index["inferior_vena_cava"], labels.affine)
        out["scan_z"] = [float(labels.affine[2, 3]), float(labels.affine[2, 3] + (volume.shape[2] - 1) * labels.affine[2, 2])]
    if row["cohort"] == "AMOS":
        manual = amos_manual_path(study, row["case"])
        if manual:
            data = np.asanyarray(nib.load(str(manual)).dataobj).astype(np.uint8)
            out["manual"] = {"bladder": int((data == AMOS_BLADDER).sum()), "prostate_uterus": int((data == AMOS_PROSTATE).sum()),
                             "ivc": int((data == AMOS_IVC).sum()),
                             "ivc_end_above_scan_end_mm": above_scan_end(data == AMOS_IVC, nib.load(str(manual)).affine)}
    else:
        folder = study / "Data/SAROS" / row["case"]
        out["manual"] = {}
        for name in ("body-parts", "body-regions"):
            file = folder / f"{name}.nii.gz"
            if file.is_file():
                image = nib.load(str(file))
                data = np.asanyarray(image.dataobj).astype(np.int16)
                step = float(np.linalg.norm(image.affine[:3, 2]))
                used = [k for k in range(data.shape[2]) if ((data[:, :, k] > 0) & (data[:, :, k] < 255)).any()]
                low = used if image.affine[2, 2] > 0 else used[::-1]
                out["manual"][name] = {
                    "annotated_planes": len(used), "step_mm": step,
                    "lowest": [sorted(int(v) for v in np.unique(data[:, :, k])) for k in low[:6]],
                    "counts": {str(int(v)): int(c) for v, c in zip(*np.unique(data, return_counts=True))}}
    return out


def tasks(mode, manifest, root, study):
    rows = json.load(open(manifest))
    if mode == "amos":
        return [r for r in rows if r["cohort"] == "AMOS" and amos_manual_path(study, r["case"])]
    study = pathlib.Path(study)
    listed = []
    region = {r["id"]: r["anatomic_region"] for r in csv.DictReader(open(study / "METADATA/SAROS.csv"))}
    kept = {(r["cohort"], r["mask_case"]) for r in rows}
    for cohort in ("AMOS", "SAROS"):
        for case in sorted(os.listdir(study / BASELINE / cohort)):
            if (cohort, case) not in kept and not (cohort == "SAROS" and region[case] == "thorax"):
                listed.append({"cohort": cohort, "case": case, "reason": "excluded for coverage"})
    included = []
    for r in rows:
        qc = EM2.recorded_run(pathlib.Path(root) / r["cohort"] / r["case"])
        if qc["native_topology"]["class26"] == "nonmeasurable":
            listed.append({**r, "reason": "empty label"})
        elif r["cohort"] in ("AMOS", "SAROS"):
            included.append({**r, "reason": "included"})
    controls = np.random.default_rng(20261222).choice(len(included), 120, replace=False)
    return listed + [included[k] for k in sorted(controls)]


def worker(task):
    mode, row, root, study = task
    started = time.time()
    record = {"cohort": row["cohort"], "case": row["case"], "mode": mode}
    try:
        record.update((amos_case if mode == "amos" else coverage_case)(row, root, study), status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("amos", "coverage"))
    for name in ("manifest", "grid-root", "study-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    rows = tasks(args.mode, args.manifest, args.grid_root, args.study_root)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(str(out) + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.mode, r, args.grid_root, args.study_root) for r in rows]
        for k, record in enumerate(pool.map(worker, jobs), 1):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["cohort"], record["case"], record["status"], record["seconds"], record.get("error", ""), flush=True)
    os.replace(str(out) + ".partial", out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
