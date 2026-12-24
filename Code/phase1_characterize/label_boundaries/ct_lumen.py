#!/usr/bin/env python3
"""The width of the vessel on the CT itself where the mask is narrowest.

    python ct_lumen.py --manifest all.json --grid-root ROOT --out OUT.jsonl [--workers W] [--shard I --shards N]
    python ct_lumen.py ... --bone-mm 1.5 --below-bone --full-disc                                    (check of the outline beside the spine)

The path is that of the diameter measurement on the native grid. On every plane across the path, two regions are measured
in the same way: the mask, and the lumen seen on the CT. The lumen is the bright region that holds the path point. It is
found without the vessel label:

threshold   halfway between the attenuation of the vessel (its eroded core) and that of muscle; the CT is smoothed by 1 mm
            A second reading uses a stricter threshold, three quarters of the way from muscle to vessel ("strict").
blocked     voxels that belong to any other labeled structure; the vessels of the other kind are first widened by 1 mm, so
            that a neighboring artery is not counted as vein. The disc spaces have no label and can be as bright as a vein:
            the vertebrae and the sacrum are closed by 8 mm to fill them. Other voxels without a label are allowed.
bone        a check, off unless it is asked for. The bright outer layer of a vertebra can lie outside its label and touch the vein.
            --bone-mm widens the vertebrae and the sacrum by this distance, but not into the vessel label. --below-bone ends the vessel
            halfway between its attenuation and that of the bright bone (the 95th percentile of the vertebrae and the sacrum), as the
            first threshold ends it halfway to muscle. It is not used where bone is no farther from the vessel than muscle is.
            --full-disc fills every space along the body axis between bone above and bone below that is at most 16 mm high, up to the front
            of the two vertebrae. The closing alone leaves a hollow of a few millimeters at the front of a high disc space.
leak        a region that reaches the edge of the plane has no outline: only the local width is kept

Four widths are kept: the diameter of a circle of the same area, that of the largest circle inside the region, and the local
width, the diameter of the largest circle inside the region that holds the path point. The first two need a closed outline,
which is missing at the confluence when the bright veins touch another bright structure without a label. The local width needs
none, because it does not depend on what the region touches farther away; it is missing only where there is no bright lumen.
It is the smaller side of a flattened vein. Where two vessels run side by side, however, their lumina merge on the CT, and the circle
can lie in the neighbor and hide a narrow vessel. The fourth width, front to back, is the length of the line through the path point
from the front of the region to its back. The neighbor lies to the side and does not change it, and the left iliac vein is compressed
between the artery in front and the spine behind, so this is the width that a compression reduces. An examination is measured only if
the vessel is at least 40 HU brighter than muscle. The aorta with the left common iliac artery is measured with the same code.
"""
from __future__ import annotations

import argparse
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


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AC, BT = _module("arterial_control"), _module("build_tables")
EM2 = AC.EM2
VESSELS = {"vein": EM2.VEINS, "artery": AC.VESSELS["left_artery"]}
WIDTHS = ("area", "inner", "local", "front")
CONTRAST_HU, SMOOTH_MM, WIDEN_MM, OPEN_MM, DISC_MM, STRICT = 40.0, 1.0, 1.0, 1.0, 8.0, 0.75
BRIGHT_BONE = 95                                            # percentile; used by the check of the outline beside the spine only
CLEAR_OF_THE_SPINE = {"bone_mm": 1.5, "below_bone": True, "full_disc": True}      # that check; without it, the widths are the published ones


def planes(line):
    """The points of a square plane across the line at each of its points: (points of the line, side, side, 3)."""
    tangent = np.gradient(ndi.gaussian_filter1d(line, 2.0, axis=0, mode="nearest"), axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    offsets = np.arange(-EM2.PLANE_HALF_MM, EM2.PLANE_HALF_MM + 1e-9, EM2.PLANE_STEP_MM)
    uu, vv = np.meshgrid(offsets, offsets, indexing="ij")
    for point, t in zip(line, tangent):
        ref = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 1.0, 0])
        e1 = np.cross(t, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        front = np.array([e1[1], e2[1]])                    # the front-to-back axis of the body, seen in the plane
        yield point + uu[..., None] * e1 + vv[..., None] * e2, front / max(np.linalg.norm(front), 1e-9)


def across(region, point, direction):
    """Length of the straight line through `point` inside `region` along `direction`, in mm; None if it leaves the plane."""
    length = -0.25
    for sign in (1, -1):
        k = 0
        while True:
            i, j = (int(round(point[a] + sign * k * 0.25 * direction[a] / EM2.PLANE_STEP_MM)) for a in (0, 1))
            if not (0 <= i < region.shape[0] and 0 <= j < region.shape[1]):
                return None
            if not region[i, j]:
                break
            k += 1
        length += k * 0.25
    return length


def widths(inside, front=(1.0, 0.0)):
    """Area-equivalent, inscribed, local and front-to-back width of the region at the center of a plane, in mm.

    None if there is no region; the first two are None if it reaches the edge of the plane, the last if its line does."""
    labels, n = ndi.label(inside)
    centre = inside.shape[0] // 2
    if not n:
        return None
    point = (centre, centre)
    if not labels[point]:                     # the same rule as for the mask: the nearest region within 3 mm
        distance, where = ndi.distance_transform_edt(~inside, sampling=EM2.PLANE_STEP_MM, return_indices=True)
        if distance[point] > 3.0:
            return None
        point = (where[0][point], where[1][point])
    region = labels == labels[point]
    depth = ndi.distance_transform_edt(np.pad(region, 1), sampling=EM2.PLANE_STEP_MM)[1:-1, 1:-1]   # a circle stays inside the plane
    y, x = np.ogrid[:region.shape[0], :region.shape[1]]
    holds = np.hypot(y - point[0], x - point[1]) * EM2.PLANE_STEP_MM <= depth
    local = 2 * float(depth[holds].max()) - EM2.PLANE_STEP_MM
    line = across(region, point, front)
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return None, None, local, line
    return 2 * float(np.sqrt(region.sum() * EM2.PLANE_STEP_MM ** 2 / np.pi)), 2 * float(depth.max()) - EM2.PLANE_STEP_MM, local, line


def disc(radius_mm):
    r = int(round(radius_mm / EM2.PLANE_STEP_MM))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def spine_codes(index):
    return [k for name, k in index.items() if name.startswith("vertebrae_") or name == "sacrum"]


def spine(volume, index, spacing):
    """The vertebrae and the sacrum with the disc spaces between them (closing by a ball of DISC_MM)."""
    bone = np.isin(volume, spine_codes(index))
    if not bone.any():
        return bone
    wide = ndi.distance_transform_edt(~bone, sampling=spacing) <= DISC_MM
    return bone | (ndi.distance_transform_edt(wide, sampling=spacing) > DISC_MM)


def between_bones(bone, spacing):
    """The bone, with every space along the body axis that has bone above and below and is at most 2 x DISC_MM high.

    The ball of `spine` spans the same height but leaves a hollow at the front of a high disc space. This fills the hollow."""
    k = np.arange(bone.shape[2])
    below = np.maximum.accumulate(np.where(bone, k, -10 ** 6), axis=2)
    above = np.minimum.accumulate(np.where(bone, k, 10 ** 6)[:, :, ::-1], axis=2)[:, :, ::-1]
    return bone | ((above - below - 1) * spacing[2] <= 2 * DISC_MM)


def excluded_spine(volume, index, spacing, bone_mm=0.0, full_disc=False):
    """The part of the body behind the vessel that never counts as lumen: the vertebrae, the sacrum and the disc spaces."""
    bone = spine(volume, index, spacing)
    if full_disc:
        bone |= between_bones(np.isin(volume, spine_codes(index)), spacing)
    return ndi.distance_transform_edt(~bone, sampling=spacing) <= bone_mm if bone_mm and bone.any() else bone


def limit_below(ct, bone, level, muscle):
    """The attenuation halfway between the vessel and the bright bone; infinite where bone is not clearly brighter than the vessel."""
    bright = float(np.percentile(ct[bone], BRIGHT_BONE)) if bone.any() else -np.inf
    return (level + bright) / 2 if bright - level > level - muscle else np.inf


def profile(line, mask, smooth, blocked, affine, thresholds, ceiling=np.inf):
    """The widths of the mask and of the lumen on the CT, at every point of the line; one reading per threshold."""
    out = {"mask": [], **{name: [] for name in thresholds}}
    for plane, front in planes(line):
        ijk = EM2.index_of(plane.reshape(-1, 3), affine).T
        shape = plane.shape[:2]
        value = ndi.map_coordinates(smooth, ijk, order=1, mode="constant", cval=-1000.0).reshape(shape)
        free = ndi.map_coordinates(blocked, ijk, order=1, mode="constant", cval=1.0).reshape(shape) < 0.5
        out["mask"].append(widths(ndi.map_coordinates(mask, ijk, order=1, mode="constant", cval=0.0).reshape(shape) >= 0.5, front))
        for name, threshold in thresholds.items():
            out[name].append(widths(ndi.binary_opening((value >= threshold) & (value <= ceiling) & free, disc(OPEN_MM)), front))
    return out


def vessel(volume, index, ct, affine, kind, muscle, geometry=False, bone_mm=0.0, below_bone=False, full_disc=False):
    """Path, attenuation and both profiles of one vessel on the native grid; with `geometry`, also the points of the path.

    `bone_mm`, `below_bone` and `full_disc` are the check of the outline beside bone; the published widths are measured without them."""
    spacing = EM2.GC.spacing_from_affine(affine)
    codes = [index[n] for n in VESSELS[kind]]
    if not (volume == codes[0]).any() or not (volume == codes[1]).any():
        return {"state": "empty label"}
    box = list(EM2.bbox(np.isin(volume, codes[1:]), spacing, 25.0))
    up = affine[2, 2] > 0
    extra = int(AC.ABOVE_MM / spacing[2])
    box[2] = slice(box[2].start, min(volume.shape[2], box[2].stop + extra)) if up else slice(max(0, box[2].start - extra), box[2].stop)
    lateral = EM2.bbox(np.isin(volume[:, :, box[2]], codes), spacing, EM2.PLANE_HALF_MM + 5)
    box = (lateral[0], lateral[1], box[2])
    vol, aff, data = volume[box], EM2.crop_affine(affine, box), ct[box]
    masks = tuple(vol == c for c in codes)
    if not masks[0].any() or not masks[1].any():
        return {"state": "empty label"}
    union = masks[0] | masks[1] | masks[2]
    core = [np.median(data[c]) if (c := EM2.core_of(m, spacing)).any() else np.nan for m in masks[:2]]
    out = {"trunk_hu": float(core[0]), "branch_hu": float(core[1]), "muscle_hu": muscle}
    level = float(np.nanmean(core)) if np.isfinite(core).any() else np.nan
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    _, path = EM2.centerline(union, a, b, vol, dict(zip(EM2.VEINS, codes)), aff, spacing)
    if path is None:
        return {**out, "state": "no path"}
    if not level - muscle >= CONTRAST_HU:
        return {**out, "state": "not bright enough"}
    renamed = dict(zip(EM2.VEINS, codes))
    kept = EM2.diameter_profile(path, union, vol, renamed, aff)
    other = [index[n] for n in VESSELS["artery" if kind == "vein" else "vein"]]
    blocked = (vol > 0) & ~np.isin(vol, codes)
    blocked |= ndi.distance_transform_edt(~np.isin(vol, other), sampling=spacing) <= WIDEN_MM
    blocked |= excluded_spine(vol, index, spacing, bone_mm, full_disc)
    blocked &= ~union
    smooth = ndi.gaussian_filter(data.astype(np.float32), [SMOOTH_MM / s for s in spacing])
    thresholds = {"ct": (level + muscle) / 2, "strict": muscle + STRICT * (level - muscle)}
    limit = limit_below(data, np.isin(vol, spine_codes(index)), level, muscle) if below_bone else np.inf
    both = profile(np.asarray(kept["xyz"], float), union.astype(np.float32), smooth, blocked.astype(np.float32), aff, thresholds, limit)
    if np.isfinite(limit):
        out["limit_hu"] = limit
    out.update(state="measured", threshold_hu=thresholds["ct"], strict_hu=thresholds["strict"], s_mm=kept["s_mm"], label=kept["label"], d_mm=kept["d_mm"])
    for source, values in both.items():
        for k, width in enumerate(WIDTHS):
            out[f"{source}_{width}_mm"] = [None if v is None or v[k] is None else round(v[k], 2) for v in values]
    if geometry:
        out["xyz"] = np.asarray(kept["xyz"], float).tolist()
    return out


def places(record, width):
    """Where a record is compared: the narrowest point of the mask near the junction, the points near the junction, and those farther along.

    None if the mask cannot be measured near the junction or farther along."""
    s, label = np.asarray(record["s_mm"], float), np.asarray(record["label"])
    mask = np.array([np.nan if v is None else v for v in record[f"mask_{width}_mm"]], float)
    left = label == 2
    if not left.any() or left.all() or not np.isfinite(mask).any():
        return None
    first, junction = s[np.flatnonzero(label != 1)[0]], s[np.flatnonzero(~left)[-1]]
    near = (s >= first - BT.NEAR_MM) & (s <= junction + BT.NEAR_MM) & np.isfinite(mask)
    beyond = left & (s - junction > BT.NEAR_MM) & (s - junction <= BT.REACH_MM)
    if not near.any() or np.isfinite(mask[beyond]).sum() < 10:
        return None
    return {"narrowest": int(np.flatnonzero(near)[np.argmin(mask[near])]), "near": near, "beyond": beyond, "first_mm": float(first), "junction_mm": float(junction)}


def compare(record, width="area", source="ct"):
    """At the narrowest point of the mask near the junction: the width of the mask and of the lumen, and both narrowings."""
    if record.get("state") != "measured":
        return {}
    where = places(record, width)
    if where is None:
        return {}
    s, k, near, beyond = np.asarray(record["s_mm"], float), where["narrowest"], where["near"], where["beyond"]
    mask, ct = (np.array([np.nan if v is None else v for v in record[f"{kind}_{width}_mm"]], float) for kind in ("mask", source))
    site = np.abs(s - s[k]) <= 1.0
    out = {"mask_mm": float(mask[k]), "mask_reference_mm": float(np.nanmedian(mask[beyond])), "ct_mm": np.nan, "ct_reference_mm": np.nan, "ct_minimum_mm": np.nan}
    if np.isfinite(ct[site]).any():
        out["ct_mm"] = float(np.nanmedian(ct[site]))
    if np.isfinite(ct[beyond]).sum() >= 10:
        out["ct_reference_mm"] = float(np.nanmedian(ct[beyond]))
    if np.isfinite(ct[near]).mean() >= 0.8:
        out["ct_minimum_mm"] = float(np.nanmin(ct[near]))
    out["mask_narrowing_pct"] = 100 * (1 - out["mask_mm"] / out["mask_reference_mm"])
    out["ct_narrowing_there_pct"] = 100 * (1 - out["ct_mm"] / out["ct_reference_mm"])
    out["ct_narrowing_pct"] = 100 * (1 - out["ct_minimum_mm"] / out["ct_reference_mm"])
    return out


def worker(task):
    row, root, settings = task
    started, record = time.time(), {k: row[k] for k in ("cohort", "case", "participant")}
    try:
        folder = pathlib.Path(root) / row["cohort"] / row["case"]
        index, image, ct = EM2.total_index(folder), nib.load(str(folder / "native_multilabel.nii.gz")), EM2.CT(row["ct_path"])
        volume = np.asanyarray(image.dataobj).astype(np.uint8)
        if volume.shape != ct.data.shape or not np.allclose(image.affine, ct.affine, atol=1e-3):
            raise ValueError("the CT and the native label map do not share a grid")
        muscle = np.isin(volume, [index["iliopsoas_left"], index["iliopsoas_right"]])
        level = float(np.median(ct.data[muscle])) if muscle.any() else np.nan
        for kind in VESSELS:
            record[kind] = vessel(volume, index, ct.data, np.asarray(image.affine, float), kind, level, **settings)
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--bone-mm", type=float, default=0.0)
    parser.add_argument("--below-bone", action="store_true")
    parser.add_argument("--full-disc", action="store_true")
    args = parser.parse_args(argv)
    rows, failed = json.load(open(args.manifest))[args.shard::args.shards][: args.limit or None], 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(worker, [(r, args.grid_root, {"bone_mm": args.bone_mm, "below_bone": args.below_bone, "full_disc": args.full_disc}) for r in rows]):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
