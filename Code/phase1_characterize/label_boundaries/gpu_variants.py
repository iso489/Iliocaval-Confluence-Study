#!/usr/bin/env python3
"""TotalSegmentator 2.17.0 under other settings.

    python gpu_variants.py --variant {control,ct15,cubic,fast,released,released_full,released_v3,unprocessed,v3} --manifest M --out OUTDIR --shard I --shards N

control   the cardiac submodel (dataset 293) alone on the original CT, compared with the recorded full run;
          it shows that running this submodel alone reproduces the venous labels
cubic     the same submodel after cubic instead of linear interpolation of the CT to 1.5 mm, the default of version 3
ct15      the CT resampled through-plane to 1.5 mm (cubic spline) before the same submodel runs
fast      the official 3-mm model (`fast=True`, dataset 297)
released  the cardiac submodel on the CT of the released annotation set, compared with the annotations
released_full  the complete task on a released CT, for the volumes of organs and bones (overlap_compare.py)
unprocessed  the cardiac submodel on examinations that had no segmentation export, without a comparison
v3        the same submodel of TotalSegmentator 3.0.1 (dataset 833, trained on 1,830 CTs), run by that version of the package
          with its own default settings, on the original CT; the package must come first on PYTHONPATH
released_v3    that submodel on the CT of the released annotation set, compared with the annotations

The label map is taken on the inference grid, just before TotalSegmentator returns it to the input grid, by
wrapping the resampling function that the package calls; the package itself is not modified. Each job writes one
JSON-lines file and one tar file with the label maps (18 cardiovascular classes).
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import pathlib
import tarfile
import time
import traceback
import zipfile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EM2)

_spec = importlib.util.spec_from_file_location("overlap_fingerprints", HERE / "overlap_fingerprints.py")
OF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OF)

TARGET_MM = 1.5
CARDIAC = ("heart", "aorta", "pulmonary_vein", "brachiocephalic_trunk", "subclavian_artery_right",
           "subclavian_artery_left", "common_carotid_artery_right", "common_carotid_artery_left",
           "brachiocephalic_vein_left", "brachiocephalic_vein_right", "atrial_appendage_left",
           "superior_vena_cava", "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left",
           "iliac_artery_right", "iliac_vena_left", "iliac_vena_right")


def resample_through_plane(image, target=TARGET_MM):
    """Cubic-spline interpolation along the third axis only; the first plane keeps its position."""
    data = np.asanyarray(image.dataobj, dtype=np.float32)
    affine = np.asarray(image.affine, float)
    step = float(np.linalg.norm(affine[:3, 2]))
    if step <= target + 1e-3:
        raise ValueError(f"slice interval {step:.3f} mm is already at or below {target} mm")
    position = np.arange(0, (data.shape[2] - 1) * step + 1e-6, target) / step
    coefficients = ndi.spline_filter1d(data, order=3, axis=2, output=np.float32)
    out = np.empty((*data.shape[:2], len(position)), np.float32)
    base = np.floor(position).astype(int)
    t = position - base
    weights = np.stack([(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6,
                        (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6])
    last = data.shape[2] - 1
    for k in range(len(position)):
        total = 0
        for j in range(4):
            plane = abs(base[k] - 1 + j)                      # mirror at both ends, as in the filter
            plane = 2 * last - plane if plane > last else plane
            total = total + weights[j, k] * coefficients[:, :, plane]
        out[:, :, k] = total
    new = affine.copy()
    new[:3, 2] = affine[:3, 2] / step * target
    low, high = float(data.min()), float(data.max())
    return nib.Nifti1Image(np.clip(np.round(out), low, high).astype(np.int16), new)


def grid_spacing(affine):
    """Voxel spacing; axes that are perpendicular up to the rounding of the header are accepted.

    The released training cases have axes with a cosine of up to 0.0005 between them, which changes a distance by less
    than 0.03%. The guard of gap_content_analysis allows 0.00001. A cosine above 0.001 is refused here too.
    """
    axes = np.asarray(affine, float)[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    unit = axes / spacing
    if np.abs(unit.T @ unit - np.eye(3)).max() > 1e-3:
        raise ValueError("label grid is not orthogonal; index-scaled distances would be wrong")
    return EM2.GC.spacing_from_affine(np.diag([*spacing, 1.0]))


def light_measure(volume, index, affine):
    """Connectivity class and gaps on one grid (the functions of examination_measures)."""
    spacing = grid_spacing(affine)
    counts = {name: int((volume == index[name]).sum()) for name in EM2.VEINS}
    out = {"spacing": [float(x) for x in spacing], "voxels": counts,
           "junctions": EM2.junctions(volume, index, spacing)}
    if not counts["inferior_vena_cava"] or not counts["iliac_vena_left"]:
        return {**out, "class26": "nonmeasurable"}
    union = np.isin(volume, [index[name] for name in EM2.VEINS])
    box = EM2.bbox(union, spacing, 2 * max(spacing))
    masks = tuple(volume[box] == index[name] for name in EM2.VEINS)
    topology = EM2.MCG.classify_topology(masks)
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    out.update(class26=topology["class26"], class6=topology["class6"],
               dominant_gap_mm=EM2.GC.closest_pairs(a, b, spacing)["d_box"],
               bridging_gap_mm=EM2.bridging_gap(masks[0] | masks[1] | masks[2], a, b, spacing)[0])
    return out


class Capture:
    """Keeps the label map that TotalSegmentator hands to its final nearest-neighbour resampling."""

    def __init__(self):
        import totalsegmentator.nnunet as module
        self.module, self.original, self.image = module, module.change_spacing, None
        module.change_spacing = self

    def __call__(self, image, spacing, target_shape=None, order=0, dtype=None, **rest):
        if order == 0 and dtype == np.uint8 and target_shape is not None:
            if self.image is not None:
                raise RuntimeError("more than one label map was returned to the input grid")
            self.image = nib.Nifti1Image(np.asanyarray(image.dataobj).astype(np.uint8), image.affine)
        return self.original(image, spacing, target_shape, order=order, dtype=dtype, **rest)

    def take(self):
        image, self.image = self.image, None
        if image is None:
            raise RuntimeError("no label map was captured")
        return image


def predict_cardiac(image, capture, order=1):
    out, _, _ = capture.module.nnUNet_predict_image(
        image, None, [293], model="3d_fullres", folds=[0], trainer="nnUNetTrainerNoMirroring", tta=False,
        multilabel_image=True, resample=1.5, crop=None, task_name="total", nr_threads_resampling=1,
        nr_threads_saving=2, quiet=True, skip_saving=True, device="cuda", resampling_order=order)
    return out, capture.take()


def predict_cubic(image, capture):
    return predict_cardiac(image, capture, order=3)


def predict_v3(image, capture):
    """The call that TotalSegmentator 3.0.1 makes for the cardiac part of its task `total` (map_tasks_config.py)."""
    out, _, _ = capture.module.nnUNet_predict_image(
        image, None, [833], model="3d_fullres", folds=[0], trainer="nnUNetTrainerNoMirroring", tta=False,
        multilabel_image=True, resample=1.5, crop=None, task_name="total", nr_threads_resampling=1,
        nr_threads_saving=2, quiet=True, skip_saving=True, device="cuda", resampling_order=3)
    return out, capture.take()


def predict_fast(image, capture, fast=True):
    from totalsegmentator.python_api import totalsegmentator
    out = totalsegmentator(image, None, ml=True, task="total", fast=fast, device="gpu", quiet=True,
                           nr_thr_resamp=1, nr_thr_saving=2, skip_saving=True, resampling_order=1)
    return out, capture.take()


def dice(a, b):
    total = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / total if total else None


def member(archive, name):
    return nib.Nifti1Image.from_bytes(__import__("gzip").decompress(archive.read(name)))


def add_labels(tar, name, image, index):
    """The cardiovascular classes only, renumbered 1 to 18 in the order of CARDIAC."""
    lut = np.zeros(256, np.uint8)
    for k, label in enumerate(CARDIAC, 1):
        lut[index[label]] = k
    small = nib.Nifti1Image(lut[np.asanyarray(image.dataobj).astype(np.uint8)], image.affine)
    data = __import__("gzip").compress(small.to_bytes(), 4)
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def run_case(row, variant, capture, index, tar, archive, grid_root):
    record = {}
    if variant.startswith("released"):
        prefix = next(n for n in archive.namelist() if n.endswith(f"{row['case']}/ct.nii.gz"))[: -len("ct.nii.gz")]
        image = member(archive, prefix + "ct.nii.gz")
    if variant == "released_full":
        _, inference = predict_fast(image, capture, fast=False)
        volumes = OF.fingerprint(np.asanyarray(inference.dataobj).astype(np.uint8), inference.affine, index)
        return {"volumes": {name: float(v) if np.isfinite(v) else None for name, v in volumes.items()}}
    if variant in ("released", "released_v3"):
        output, inference = (predict_v3 if variant == "released_v3" else predict_cardiac)(image, capture)
        labels = np.asanyarray(output.dataobj).astype(np.uint8)
        record["dice"], truth = {}, np.zeros(labels.shape, np.uint8)
        for name in EM2.VEINS + ("aorta", "iliac_artery_left", "iliac_artery_right"):
            mask = np.asanyarray(member(archive, f"{prefix}segmentations/{name}.nii.gz").dataobj) > 0
            truth[mask] = index[name]
            record["dice"][name] = dice(mask, labels == index[name])
        record["annotation"] = light_measure(truth, index, np.asarray(output.affine, float))
    else:
        image = nib.load(row["ct_path"])
        if variant == "ct15":
            image = resample_through_plane(image)
        output, inference = {"fast": predict_fast, "v3": predict_v3, "cubic": predict_cubic}.get(variant, predict_cardiac)(image, capture)
    record["input_grid"] = light_measure(np.asanyarray(output.dataobj).astype(np.uint8), index, np.asarray(output.affine, float))
    record["inference"] = light_measure(np.asanyarray(inference.dataobj), index, np.asarray(inference.affine, float))
    if variant in ("control", "cubic", "v3"):
        folder = pathlib.Path(grid_root) / row["cohort"] / row["case"]
        recorded = np.asanyarray(nib.load(folder / "internal_multilabel.nii.gz").dataobj).astype(np.uint8)
        new = np.asanyarray(inference.dataobj)
        record["dice_with_record"] = {name: dice(recorded == index[name], new == index[name]) for name in EM2.VEINS}
        record["recorded"] = EM2.recorded_run(folder)["internal_topology"]
    add_labels(tar, f"{variant}/{row.get('cohort', 'released')}/{row['case']}.nii.gz", inference, index)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=("control", "ct15", "cubic", "fast", "released", "released_full", "released_v3", "unprocessed", "v3"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--grid-root", default="")
    parser.add_argument("--released-zip", default="")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    from totalsegmentator.map_to_binary import class_map
    index = {name: int(k) for k, name in class_map["total"].items()}
    if args.variant.endswith("v3") != ("total_v2" in class_map):
        parser.error("the variants v3 and released_v3 need version 3 of the package, and every other variant needs version 2")
    rows = json.load(open(args.manifest))[args.shard::args.shards]
    rows = rows[:args.limit] if args.limit else rows
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.variant}_{args.shard:03d}of{args.shards:03d}"
    capture = Capture()
    archive = zipfile.ZipFile(args.released_zip) if args.released_zip else None
    failed = 0
    with open(out / f"{stem}.jsonl.partial", "w") as stream, tarfile.open(out / f"{stem}.tar.partial", "w") as tar:
        for k, row in enumerate(rows, 1):
            started = time.time()
            record = {"cohort": row.get("cohort", "released"), "case": row["case"], "variant": args.variant}
            try:
                record.update(run_case(row, args.variant, capture, index, tar, archive, args.grid_root), status="ok")
            except Exception as error:   # kept by case and counted; never hidden
                capture.image = None
                failed += 1
                record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
            record["seconds"] = round(time.time() - started, 1)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["case"], record["status"], record["seconds"],
                  record.get("inference", {}).get("class26"), record.get("input_grid", {}).get("class26"),
                  record.get("error", ""), flush=True)
    for suffix in ("jsonl", "tar"):
        os.replace(out / f"{stem}.{suffix}.partial", out / f"{stem}.{suffix}")
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
