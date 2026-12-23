#!/usr/bin/env python3
"""What the network assigned to the gap: a seam between vein labels, or no vein at all.

    python gap_scores.py --manifest M --out OUTDIR --shard I --shards N [--released-zip ZIP]

The cardiac submodel (dataset 293) of TotalSegmentator 2.17.0 predicts a score for each of its 18 vessels and for the
background at every voxel, and the label is the class with the highest score. Three questions are asked on the
1.5-mm inference grid, for the two dominant components A (inferior vena cava) and B (left iliac vein) of the label map:

merged      Do A and B become joined when the scores of the three vein labels are added before the label is chosen?
            If so, the gap was a seam: together the vein classes won, but none of them alone.
bottleneck  The largest value t for which A and B are joined through voxels whose added vein score is at least t.
            A value near 0.5 is a near miss; a value near 0 means that no route with even a weak vein score exists.
gap         The mean scores of the voxels on the straight segments between A and B, and the class that won there.
            The contact zone of joined labels and the same voxels moved by 10 mm are the controls.

With --released-zip, the CTs are those of the released TotalSegmentator dataset; pinch_scores.py reads their stored scores.

The scores are taken in memory from the predictor that TotalSegmentator calls; the package is not modified. The label
map that follows from them must equal the one that TotalSegmentator returns, or the examination is refused.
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
_spec = importlib.util.spec_from_file_location("gpu_variants", HERE / "gpu_variants.py")
GV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GV)
EM2 = GV.EM2

NAMES = ("background",) + GV.CARDIAC                      # class k of the submodel; checked against the package at run time
VEIN = tuple(NAMES.index(name) for name in EM2.VEINS)
OTHER = tuple(k for k in range(1, len(NAMES)) if k not in VEIN)
THRESHOLDS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.01)
FLOOR = 1e-6                                              # below this the scores of the network are not told apart
MARGIN_MM = 20.0
MISMATCH = 25                                             # voxels: ties of the half-precision scores


def softmax(logits):
    z = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)


def bottleneck(vein, a, b, steps=16):
    """Largest t with A and B joined in {vein score >= t} together with A and B, by bisection of log10 t."""
    trunks = a | b
    if EM2.linked(trunks, a, b):
        return 1.0
    if not EM2.linked((vein >= FLOOR) | trunks, a, b):
        return 0.0
    low, high = np.log10(FLOOR), 0.0                      # joined at low; not joined at high unless the score is 1
    if EM2.linked((vein >= 1.0) | trunks, a, b):
        return 1.0
    for _ in range(steps):
        middle = (low + high) / 2
        if EM2.linked((vein >= 10 ** middle) | trunks, a, b):
            low = middle
        else:
            high = middle
    return float(10 ** low)


def profile(p, voxels):
    """Mean score of each group of classes over a set of voxels, and the share won by each group."""
    if not len(voxels):
        return {"n": 0}
    q = p[(slice(None), *voxels.T)]
    winner = q.argmax(axis=0)
    vein = q[list(VEIN)].sum(axis=0)
    return {"n": len(voxels), "background": float(q[0].mean()), "vein": float(vein.mean()), "other": float(q[list(OTHER)].sum(axis=0).mean()),
            **{f"score_{name}": float(q[k].mean()) for name, k in zip(EM2.VEINS, VEIN)}, "vein_highest": float(vein.max()),
            "won_by_background": float((winner == 0).mean()), "won_by_other": float(np.isin(winner, OTHER).mean()),
            "background_at_least_90": float((q[0] >= 0.9).mean()), "merged_vein": float((vein > np.delete(q, VEIN, axis=0).max(axis=0)).mean())}


def measure(p, spacing):
    """All measures of one examination. `p` holds the scores of the classes NAMES in a box around the three veins."""
    label = p.argmax(axis=0)
    masks = tuple(label == k for k in VEIN)
    union = masks[0] | masks[1] | masks[2]
    if not masks[0].any() or not masks[1].any():
        return {"class26": "nonmeasurable"}, None
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    topology = EM2.MCG.classify_topology(masks)
    vein = p[list(VEIN)].sum(axis=0)
    merged = union | (vein > np.delete(p, VEIN, axis=0).max(axis=0))
    pairs = EM2.GC.closest_pairs(a, b, spacing)
    out = {"class26": topology["class26"], "dominant_gap_mm": pairs["d_box"], "bridging_gap_mm": EM2.bridging_gap(union, a, b, spacing)[0],
           "merged_joined": EM2.linked(merged, a, b), "merged_added": float((merged & ~union).sum() / union.sum()), "bottleneck": bottleneck(vein, a, b)}
    lower = {}
    for t in THRESHOLDS:
        grown = union | (vein >= t)
        pieces, _ = ndi.label(grown, EM2.CUBE)
        kept = np.isin(pieces, np.unique(pieces[a | b]))
        lower[f"{t:g}"] = {"joined": EM2.linked(grown, a, b), "added": float((kept & ~union).sum() / union.sum())}
    out["threshold"] = lower
    if pairs["d_box"] > 0:
        gap = np.argwhere(EM2.GC.segment_corridor(pairs["minimizers"][:200], a, b))
        gap = gap[~union[tuple(gap.T)]]                   # pieces of vein on the way are not part of the gap
        out["gap"] = profile(p, gap)
        out["beside"] = []
        for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
            shift = np.zeros(3, int)
            shift[axis] = sign * int(round(EM2.CONTROL_SHIFT_MM / spacing[axis]))
            moved = gap + shift
            moved = moved[((moved >= 0) & (moved < union.shape)).all(axis=1)]
            out["beside"].append(profile(p, moved[~union[tuple(moved.T)]]) if len(moved) else {"n": 0})
    if topology["class26"] == "direct":
        near = np.argwhere((a | b) & (ndi.distance_transform_edt(~a, sampling=spacing) <= 4.0) & (ndi.distance_transform_edt(~b, sampling=spacing) <= 4.0))
        out["contact"] = profile(p, near)
    return out, (vein, merged)


class Scores:
    """Keeps the scores and the geometry of one prediction of nnU-Net."""

    def __init__(self):
        from nnunetv2.inference import predict_from_raw_data as module
        self.kept = []
        keep, predictor = self.kept, module.nnUNetPredictor
        logits_of, iterate = predictor.predict_logits_from_preprocessed_data, predictor.predict_from_data_iterator

        def logits(self_, data, *args, **kwargs):
            out = logits_of(self_, data, *args, **kwargs)
            keep.append({"logits": out, "plans": self_.plans_manager})
            return out

        def data_iterator(self_, iterator, *args, **kwargs):
            def spy():
                for item in iterator:
                    keep.append({"properties": item["data_properties"]})
                    yield item
            return iterate(self_, spy(), *args, **kwargs)

        predictor.predict_logits_from_preprocessed_data = logits
        predictor.predict_from_data_iterator = data_iterator

    def take(self):
        kept, properties = list(self.kept), [k for k in self.kept if "properties" in k]
        self.kept.clear()
        logits = [k for k in kept if "logits" in k]
        if len(logits) != 1 or len(properties) != 1:
            raise RuntimeError(f"one prediction was expected, {len(logits)} were made")
        return logits[0]["logits"], logits[0]["plans"], properties[0]["properties"]


def boxed_scores(logits, plans, properties, labels, box):
    """The scores in the voxel order of the label map (x, y, z), restricted to `box`, after nnU-Net's own way back."""
    bounds = properties["bbox_used_for_cropping"]
    shape = [int(stop) - int(start) for start, stop in bounds]
    if list(logits.shape[1:]) != shape:
        raise ValueError(f"the scores {tuple(logits.shape[1:])} were not predicted on the grid of the image {shape}")
    back = plans.transpose_backward
    order = [back[2], back[1], back[0]]                   # file order is (z, y, x); the label map is (x, y, z)
    view = logits.permute(0, *[k + 1 for k in order])
    start = [int(bounds[k][0]) for k in order]
    cut = tuple(slice(b.start - s, b.stop - s) for b, s in zip(box, start))
    if any(c.start < 0 or c.stop > n for c, n in zip(cut, view.shape[1:])):
        raise ValueError("the veins reach the part of the image that nnU-Net cropped away")
    p = softmax(view[(slice(None), *cut)].float().cpu().numpy())
    differs = int((p.argmax(axis=0) != labels[box]).sum())
    if differs > MISMATCH:
        raise ValueError(f"the scores do not give the label map of the package: {differs} voxels differ")
    return p, differs


def run_case(row, capture, scores, lut, archive=None):
    if archive is None:
        image = nib.load(row["ct_path"])
    else:
        image = GV.member(archive, next(n for n in archive.namelist() if n.endswith(f"{row['case']}/ct.nii.gz")))
    scores.kept.clear()
    _, inference = GV.predict_cardiac(image, capture)
    logits, plans, properties = scores.take()
    labels = lut[np.asanyarray(inference.dataobj).astype(np.uint8)]
    spacing = GV.grid_spacing(np.asarray(inference.affine, float))
    union = np.isin(labels, VEIN)
    if not union.any():
        return {"class26": "nonmeasurable"}, None
    box = EM2.bbox(union, spacing, MARGIN_MM)
    p, differs = boxed_scores(logits, plans, properties, labels, box)
    record, maps = measure(p, spacing)
    return {**record, "voxels_that_differ": differs}, None if maps is None else (*maps, box, inference.affine)


def store(tar, name, maps):
    """The added vein score (0 to 250) and the merged label in the box, for later use."""
    vein, merged, box, affine = maps
    stream = io.BytesIO()
    np.savez_compressed(stream, vein=np.round(vein * 250).astype(np.uint8), merged=np.packbits(merged), shape=merged.shape,
                        start=[s.start for s in box], affine=np.asarray(affine, float))
    info = tarfile.TarInfo(name)
    info.size = stream.tell()
    stream.seek(0)
    tar.addfile(info, stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--released-zip", default="")
    args = parser.parse_args(argv)
    from totalsegmentator import map_to_binary as maps
    if tuple(maps.class_map_5_parts["class_map_part_cardiac"][k] for k in range(1, len(NAMES))) != NAMES[1:]:
        raise ValueError("the classes of the submodel are not in the expected order")
    total = {name: int(k) for k, name in maps.class_map["total"].items()}
    lut = np.zeros(256, np.int16)
    for k, name in enumerate(NAMES[1:], 1):
        lut[total[name]] = k
    rows = json.load(open(args.manifest))[args.shard::args.shards]
    rows = rows[:args.limit] if args.limit else rows
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"scores_{args.shard:03d}of{args.shards:03d}"
    capture, scores, failed = GV.Capture(), Scores(), 0
    archive = zipfile.ZipFile(args.released_zip) if args.released_zip else None
    with open(out / f"{stem}.jsonl.partial", "w") as stream, tarfile.open(out / f"{stem}.tar.partial", "w") as tar:
        for k, row in enumerate(rows, 1):
            started = time.time()
            record = {"cohort": row.get("cohort", "released"), "case": row["case"]}
            try:
                values, kept = run_case(row, capture, scores, lut, archive)
                record.update(values, status="ok")
                if kept is not None:
                    store(tar, f"{record['cohort']}/{row['case']}.npz", kept)
            except Exception as error:   # kept by case and counted; never hidden
                capture.image = None
                failed += 1
                record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
            record["seconds"] = round(time.time() - started, 1)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["case"], record["status"], record["seconds"], record.get("class26"), record.get("merged_joined"),
                  record.get("bottleneck"), record.get("error", ""), flush=True)
    for suffix in ("jsonl", "tar"):
        os.replace(out / f"{stem}.{suffix}.partial", out / f"{stem}.{suffix}")
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
