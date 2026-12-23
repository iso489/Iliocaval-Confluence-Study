#!/usr/bin/env python3
"""Per-examination measures of the junction between the inferior vena cava and the left iliac vein.

    python examination_measures.py --manifest cases.json --grid-root ROOT --out OUT.jsonl \
        [--shard I --shards N] [--workers K] [--cases a,b,c]

One JSON record per examination, one file per job. Both label grids come from the same repeated
TotalSegmentator 2.17.0 run (`native_multilabel.nii.gz` and `internal_multilabel.nii.gz`), so the
native grid and the 1.5-mm inference grid differ by the sampling step only. All distances are
physical (mm). `classify_topology`, `closest_pairs`, `segment_corridor` and `bottleneck_radius`
are the functions of measure_collapsed_gap.py and gap_content_analysis.py.

Attenuation is read from the original CT with trilinear interpolation. It describes what the CT
shows inside a mask or a gap; it does not identify a vessel.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib as _pl
import sys as _sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

for _p in sorted(_pl.Path(__file__).resolve().parents[2].iterdir()):
    if _p.is_dir() and _p.name[0] not in "._" and str(_p) not in _sys.path:
        _sys.path.append(str(_p))   # append, never shadow the standard library

import gap_content_analysis as GC
import measure_collapsed_gap as MCG
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

CUBE = np.ones((3, 3, 3), bool)
VEINS = ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right")
CLOSING_RADII_MM = (1.5, 3.0, 4.5, 6.0)
DILATION_RADII_MM = (1.5, 3.0)
CORE_MM = 2.5                 # eroded core: voxel centres at least this far from the label's outside
LOWER_SEGMENT_MM = 50.0       # part of the IVC or aorta above its caudal end used for attenuation
CONTROL_SHIFT_MM = 10.0       # displacement of the control corridors
IVC_START_MM = 40.0           # centerline start above the caudal end of the caval component
DISTAL_MARGIN_MM = 10.0       # centerline end above the caudal end of the left iliac component
PLANE_HALF_MM, PLANE_STEP_MM = 20.0, 0.5
PHASE_ORGANS = ("liver", "pancreas", "urinary_bladder", "gallbladder", "heart", "aorta",
                "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_vena_left",
                "iliac_vena_right", "iliac_artery_left", "iliac_artery_right", "pulmonary_vein",
                "brain", "colon", "small_bowel")
ATTENUATION_ORGANS = PHASE_ORGANS + ("iliopsoas_left", "iliopsoas_right", "spleen", "kidney_left",
                                     "kidney_right", "superior_vena_cava")
LEVELS = ("vertebrae_T12", "vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4", "vertebrae_L5",
          "vertebrae_S1", "sacrum", "hip_left", "hip_right", "femur_left", "femur_right", "urinary_bladder")
CUT_MM = (0.0, 1.5, 3.0, 6.0, 9.0)     # known-truth experiment: length removed from the left iliac tube
CUT_DECIMATION = (2, 3)                # keep every second or third 1.5-mm plane (3.0 and 4.5 mm)
CUT_CLOSING_MM = (1.5, 3.0, 4.5)
CUT_OFFSET_MM = 3.0                    # distance from the label change to the near edge of the cut
JUNCTIONS = {"ivc_rciv": ("inferior_vena_cava", "iliac_vena_right"),
             "aorta_iliac_artery_left": ("aorta", "iliac_artery_left"),
             "aorta_iliac_artery_right": ("aorta", "iliac_artery_right"),
             "svc_bcv_left": ("superior_vena_cava", "brachiocephalic_vein_left"),
             "svc_bcv_right": ("superior_vena_cava", "brachiocephalic_vein_right"),
             "aorta_brachiocephalic_trunk": ("aorta", "brachiocephalic_trunk"),
             "aorta_carotid_left": ("aorta", "common_carotid_artery_left"),
             "aorta_subclavian_left": ("aorta", "subclavian_artery_left")}


# --- geometry -------------------------------------------------------------------------------

def bbox(mask, spacing, margin_mm):
    axes = [np.flatnonzero(mask.any(axis=tuple(k for k in range(3) if k != axis))) for axis in range(3)]
    pad = np.ceil(margin_mm / np.asarray(spacing, float)).astype(int)
    return tuple(slice(max(int(a[0]) - p, 0), min(int(a[-1]) + p + 1, n))
                 for a, p, n in zip(axes, pad, mask.shape))


def crop_affine(affine, box):
    out = np.array(affine, float)
    out[:3, 3] = affine[:3, :3] @ np.array([s.start for s in box], float) + affine[:3, 3]
    return out


def world(index, affine):
    return np.atleast_2d(index) @ affine[:3, :3].T + affine[:3, 3]


def index_of(points, affine):
    return (np.atleast_2d(points) - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T


def box_distance(pa, pb, spacing):
    """Smallest closed-voxel distance between two voxel lists (same bound as closest_pairs)."""
    tree = cKDTree(pa * spacing)
    d, _ = tree.query(pb * spacing)
    keep = np.flatnonzero(d <= d.min() + np.linalg.norm(spacing) + 1e-9)
    best = np.inf
    for j, near in zip(keep, tree.query_ball_point(pb[keep] * spacing, d.min() + np.linalg.norm(spacing) + 1e-9)):
        gaps = np.maximum(np.abs(pa[near] - pb[j]) - 1, 0) * spacing
        best = min(best, float(np.sqrt((gaps ** 2).sum(axis=1)).min()))
    return best


def bridging_gap(union, a, b, spacing):
    """Smallest d that links A and B when venous pieces no more than d apart count as linked.

    The pieces are the 26-connected components of the union, so the value is 0 exactly when A and B
    are connected. It is the largest edge on the minimax path (minimum spanning tree).
    """
    labels, n = ndi.label(union, CUBE)
    start, stop = int(labels[tuple(np.argwhere(a)[0])]), int(labels[tuple(np.argwhere(b)[0])])
    if start == stop:
        return 0.0, n
    surface = GC._surface(union)
    points = {k: np.argwhere(surface & (labels == k)) for k in range(1, n + 1)}
    reached, best = {start}, {k: box_distance(points[start], points[k], spacing) for k in points if k != start}
    worst = 0.0
    while stop not in reached:
        k = min(best, key=lambda key: (best[key], key))
        worst = max(worst, best.pop(k))
        reached.add(k)
        if k == stop:
            break
        for other in best:
            if best[other] > worst:      # an edge at or below the running maximum cannot change it
                best[other] = min(best[other], box_distance(points[k], points[other], spacing))
    return worst, n


def linked(union, a, b):
    labels, _ = ndi.label(union, CUBE)
    return bool(MCG.share_component(labels, a, b))


def repair(union, a, b, volume, index, spacing, hu_of):
    """Closing and dilation with a ball in mm; what is joined and what is added."""
    pad = np.ceil((max(CLOSING_RADII_MM) + 2 * max(spacing)) / spacing).astype(int)
    widths = [(int(p), int(p)) for p in pad]
    u, pa, pb = (np.pad(m, widths) for m in (union, a, b))
    vol = np.pad(volume, widths)
    veins = [index[name] for name in VEINS]
    outside = ndi.distance_transform_edt(~u, sampling=spacing)
    out = {}
    for kind, radii in (("closing", CLOSING_RADII_MM), ("dilation", DILATION_RADII_MM)):
        for r in radii:
            grown = outside <= r + 1e-6
            if kind == "closing":
                grown = (ndi.distance_transform_edt(grown, sampling=spacing) > r + 1e-6) | u
            added = grown & ~u
            n = int(added.sum())
            labels = vol[added]
            record = {"linked": linked(grown, pa, pb), "added_voxels": n,
                      "added_fraction_of_union": n / int(u.sum()),
                      "added_other_label": float(((labels > 0) & ~np.isin(labels, veins)).mean()) if n else 0.0}
            if n and hu_of is not None:
                where = np.argwhere(added) - pad
                if len(where) > 4000:
                    where = where[np.linspace(0, len(where) - 1, 4000).astype(int)]
                hu = hu_of(where)
                hu = hu[np.isfinite(hu)]
                record["added_fat"] = float((hu < 0).mean()) if len(hu) else None
            out[f"{kind}_{r:g}"] = record
    return out


# --- attenuation ----------------------------------------------------------------------------

class CT:
    """The original CT with trilinear sampling at physical points."""

    def __init__(self, path):
        image = nib.load(str(path))
        self.affine = np.asarray(image.affine, float)
        self.data = np.asanyarray(image.dataobj, dtype=np.float32)
        if self.data.ndim != 3:
            raise ValueError("CT is not three-dimensional")

    def at(self, points):
        ijk = index_of(points, self.affine)
        value = ndi.map_coordinates(self.data, ijk.T, order=1, mode="constant", cval=np.nan)
        return value


def summary(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0}
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"n": len(values), "median": float(q[2]), "mean": float(values.mean()), "sd": float(values.std()),
            "p5": float(q[0]), "p25": float(q[1]), "p75": float(q[3]), "p95": float(q[4])}


def core_of(mask, spacing):
    box = bbox(mask, spacing, 2 * max(spacing))
    depth = ndi.distance_transform_edt(np.pad(mask[box], 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    core = np.zeros_like(mask)
    core[box] = depth >= CORE_MM - 1e-6
    return core


def attenuation(volume, index, ct, affine, spacing):
    """Median attenuation per organ, and the eroded core of the vessels at the confluence.

    `volume` shares the CT grid, so voxel values are read directly.
    """
    out = {"organs": {}, "core": {}}
    for name in ATTENUATION_ORGANS:
        mask = volume == index[name]
        n = int(mask.sum())
        out["organs"][name] = {"n": n, "median": float(np.median(ct.data[mask])) if n else None}
    z_axis = world(np.eye(3), affine)[:, 2] - affine[2, 3]
    for name in VEINS + ("aorta", "iliac_artery_left", "iliac_artery_right", "iliopsoas_left", "iliopsoas_right"):
        mask = volume == index[name]
        if not mask.any():
            out["core"][name] = {"n": 0}
            continue
        if name in ("inferior_vena_cava", "aorta"):
            main, _, _ = MCG.largest_component26(mask)
            z = np.argwhere(main) @ z_axis
            keep = np.zeros_like(mask)
            low = np.argwhere(main)[z <= z.min() + LOWER_SEGMENT_MM]
            keep[tuple(low.T)] = True
            mask = main & keep
        core = core_of(mask, spacing)
        record = summary(ct.data[core])
        record["whole_median"] = float(np.median(ct.data[mask]))
        out["core"][name] = record
    return out


# --- gap corridor on the CT -----------------------------------------------------------------

def corridor_attenuation(minimizers, a, b, volume, index, ct, affine, spacing):
    """Attenuation of the voxels between the two components, and of the same voxels moved 10 mm."""
    mask = GC.segment_corridor(minimizers[:200], a, b)
    where = np.argwhere(mask)
    if not len(where):
        return {"n": 0}
    veins = [index[name] for name in VEINS]
    labels = volume[mask]
    free = where[labels == 0]
    out = {"n": len(where), "unlabelled": len(free),
           "venous_piece": int(np.isin(labels, veins).sum()),
           "other_label": int(((labels > 0) & ~np.isin(labels, veins)).sum())}
    out["hu_all"] = [round(float(x), 1) for x in ct.at(world(where, affine))][:400]
    controls = []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        shift = np.zeros(3, int)
        shift[axis] = sign * int(round(CONTROL_SHIFT_MM / spacing[axis]))
        moved = where + shift
        ok = ((moved >= 0) & (moved < volume.shape)).all(axis=1)
        moved = moved[ok]
        moved = moved[volume[tuple(moved.T)] == 0]
        controls.append([round(float(x), 1) for x in ct.at(world(moved, affine))][:400] if len(moved) else [])
    out["hu_controls"] = controls
    return out


def contact_attenuation(a, b, ct, affine, spacing):
    """Positive control for the corridor: labelled voxels within 4 mm of where the two components meet."""
    near = np.argwhere((a | b) & (ndi.distance_transform_edt(~a, sampling=spacing) <= 4.0)
                       & (ndi.distance_transform_edt(~b, sampling=spacing) <= 4.0))
    if len(near) > 400:
        near = near[np.linspace(0, len(near) - 1, 400).astype(int)]
    return [round(float(x), 1) for x in ct.at(world(near, affine))]


def levels(volume, index, affine):
    """Extent of the vertebral, pelvic and bladder labels along the body axis (mm)."""
    out, z_step = {}, affine[2, 2]
    for name in LEVELS:
        planes = np.count_nonzero(volume == index[name], axis=(0, 1))
        if planes.any():
            z = np.arange(len(planes)) * z_step + affine[2, 3]
            used = z[planes > 0]
            out[name] = {"n": int(planes.sum()), "zmin": float(used.min()), "zmax": float(used.max()),
                         "z": float((z * planes).sum() / planes.sum())}
    return out


# --- centerline and diameter ----------------------------------------------------------------

def centerline(union, a, b, volume, index, affine, spacing):
    """Minimal path through the mask from the lower IVC to the distal left iliac vein.

    Cost 1/r^2 with r the inside distance keeps the path near the middle of the mask. The end points
    are the deepest voxels of the two dominant components at fixed distances above their caudal ends.
    """
    from skimage.graph import MCP_Geometric
    z_step = affine[2, :3]
    pa, pb = np.argwhere(a), np.argwhere(b)
    za, zb = pa @ z_step + affine[2, 3], pb @ z_step + affine[2, 3]
    depth = ndi.distance_transform_edt(np.pad(union, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]

    def deepest(points, z, target):
        near = np.flatnonzero(np.abs(z - target) <= np.abs(z - target).min() + 1e-6)
        return tuple(points[near[np.argmax(depth[tuple(points[near].T)])]])
    start = deepest(pa, za, min(za.min() + IVC_START_MM, za.max()))
    stop = deepest(pb, zb, min(zb.min() + DISTAL_MARGIN_MM, zb.max()))
    result = {"ivc_caudal_z": float(za.min()), "lciv_caudal_z": float(zb.min()), "lciv_cranial_z": float(zb.max()),
              "lciv_extent_mm": float(zb.max() - zb.min())}
    if not linked(union, a, b):
        return {**result, "path": False}, None
    cost = np.where(union, 1.0 / np.maximum(depth, 0.25) ** 2, -1.0)
    router = MCP_Geometric(cost, fully_connected=True, sampling=tuple(float(s) for s in spacing))
    router.find_costs([start], [stop])
    path = np.array(router.traceback(stop))
    names = {index[name]: short for name, short in zip(VEINS, ("ivc", "lciv", "rciv"))}
    steps = np.linalg.norm(np.diff(path, axis=0) * spacing, axis=1)
    inside = [names.get(int(v), "other") for v in volume[tuple(path.T)]]
    lengths = {name: 0.0 for name in ("ivc", "lciv", "rciv")}
    for k, step in enumerate(steps):
        for end in (k, k + 1):
            if inside[end] in lengths:
                lengths[inside[end]] += step / 2
    return {**result, "path": True, "length_mm": float(steps.sum()),
            "straight_mm": float(np.linalg.norm((np.array(start) - np.array(stop)) * spacing)),
            "mm_in_ivc": lengths["ivc"], "mm_in_lciv": lengths["lciv"], "mm_in_rciv": lengths["rciv"],
            "min_inside_radius_mm": float(depth[tuple(path.T)].min())}, path


def smooth_path(path, affine, sigma_mm=3.0, step_mm=1.0):
    points = world(path, affine)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
    points = points[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.arange(0, s[-1] + 1e-9, step_mm)
    line = np.stack([np.interp(grid, s, points[:, k]) for k in range(3)], axis=1)
    line = ndi.gaussian_filter1d(line, sigma_mm / step_mm, axis=0, mode="nearest")
    return line, grid


def sections(line, mask, affine):
    """Area of the mask on planes orthogonal to the line; the piece that contains the line point."""
    tangent = np.gradient(ndi.gaussian_filter1d(line, 2.0, axis=0, mode="nearest"), axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    offsets = np.arange(-PLANE_HALF_MM, PLANE_HALF_MM + 1e-9, PLANE_STEP_MM)
    uu, vv = np.meshgrid(offsets, offsets, indexing="ij")
    field = mask.astype(np.float32)
    centre = len(offsets) // 2
    area = np.zeros(len(line))
    for k, (point, t) in enumerate(zip(line, tangent)):
        ref = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 1.0, 0])
        e1 = np.cross(t, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        plane = point + uu[..., None] * e1 + vv[..., None] * e2
        ijk = index_of(plane.reshape(-1, 3), affine)
        inside = ndi.map_coordinates(field, ijk.T, order=1, mode="constant", cval=0.0).reshape(uu.shape) >= 0.5
        labels, n = ndi.label(inside)
        if not n:
            continue
        here = labels[centre, centre]
        if not here:   # smoothing can move the point just outside a narrow neck: nearest piece within 3 mm
            distance, where = ndi.distance_transform_edt(~inside, sampling=PLANE_STEP_MM, return_indices=True)
            if distance[centre, centre] > 3.0:
                continue
            here = labels[where[0][centre, centre], where[1][centre, centre]]
        area[k] = (labels == here).sum() * PLANE_STEP_MM ** 2
    return 2 * np.sqrt(area / np.pi), area


def diameter_profile(path, union, volume, index, affine):
    """Area-equivalent diameter every 1 mm, with the vein label nearest to each point."""
    line, s = smooth_path(path, affine)
    diameter, _ = sections(line, union, affine)
    ijk = np.clip(np.round(index_of(line, affine)).astype(int), 0, np.array(volume.shape) - 1)
    codes = {index[name]: k for k, name in enumerate(VEINS, 1)}
    raw = world(path, affine)
    _, nearest = cKDTree(raw).query(line)
    label = [codes.get(int(volume[tuple(path[k])]), 0) for k in nearest]
    del ijk
    return {"s_mm": [round(float(x), 2) for x in s], "d_mm": [round(float(x), 2) for x in diameter],
            "label": label, "z": [round(float(x), 2) for x in line[:, 2]],
            "xyz": [[round(float(v), 2) for v in p] for p in line]}


def known_truth(a, b, vol, index, affine, spacing, path):
    """Cut a known gap in a connected IVC-to-left-iliac tube, repair it, and measure it again.

    The uncut 1.5-mm mask is the truth. The right iliac label is left out so that the only route is the
    tube that was cut. `error_mm` is the diameter at the cut after the repair minus the true diameter
    there (median over the cut and 1.5 mm to each side); `missed` means that no centerline exists.
    """
    line, s = smooth_path(path, affine)
    raw = world(path, affine)
    _, nearest = cKDTree(raw).query(line)
    left = np.array([vol[tuple(path[k])] == index["iliac_vena_left"] for k in nearest])
    if not left.any() or left[0]:
        return {"eligible": False}
    s_change = float(s[np.flatnonzero(left)[0]])
    tube = a | b
    truth_d, _ = sections(line, tube, affine)
    where = np.argwhere(tube)
    distance, owner = cKDTree(line).query(world(where, affine))
    owner_s = s[owner]
    if s_change + CUT_OFFSET_MM + max(CUT_MM) + 10 > s[-1]:
        return {"eligible": False}
    records = []
    for cut in CUT_MM:
        start, stop = s_change + CUT_OFFSET_MM, s_change + CUT_OFFSET_MM + cut
        broken = tube.copy()
        broken[tuple(where[(owner_s >= start) & (owner_s < stop) & (distance <= 20.0)].T)] = False
        site = (s >= start - 1.5) & (s <= max(stop, start) + 1.5)
        true_mm = float(np.median(truth_d[site]))
        beyond = np.zeros_like(tube)          # the stump between the label change and the cut is not a target
        beyond[tuple(where[owner_s >= stop].T)] = True
        opened = not linked(broken, a & broken & ~beyond, b & broken & beyond) if cut else False
        jobs = [("none", 1, 0, broken, affine)]
        jobs += [(f"planes_{k * spacing[2]:g}mm", k, phase, None, None) for k in CUT_DECIMATION for phase in range(k)]
        jobs += [(f"closing_{r:g}mm", 1, 0, r, None) for r in CUT_CLOSING_MM]
        for name, k, phase, payload, _ in jobs:
            if name.startswith("planes"):
                mask = broken[:, :, phase::k]
                aff = affine.copy()
                aff[:3, 3] = affine[:3, :3] @ np.array([0, 0, phase]) + affine[:3, 3]
                aff[:3, 2] = affine[:3, 2] * k
            elif name.startswith("closing"):
                r, aff = payload, affine
                pad = int(np.ceil(r / spacing.min())) + 2
                big = np.pad(broken, pad)
                grown = ndi.distance_transform_edt(~big, sampling=spacing) <= r + 1e-6
                mask = ((ndi.distance_transform_edt(grown, sampling=spacing) > r + 1e-6) | big)[(slice(pad, -pad),) * 3]
            else:
                mask, aff = broken, affine
            step = np.linalg.norm(aff[:3, :3], axis=0)
            top = tuple(np.clip(np.round(index_of(line[0], aff)[0]).astype(int), 0, np.array(mask.shape) - 1))
            end = tuple(np.clip(np.round(index_of(line[-1], aff)[0]).astype(int), 0, np.array(mask.shape) - 1))
            record = {"cut_mm": cut, "opened": bool(opened), "repair": name, "phase": phase, "true_mm": true_mm}
            labels, _ = ndi.label(mask, CUBE)
            seeds = []
            for seed in (top, end):
                if not labels[seed]:
                    pts = np.argwhere(labels)
                    seed = tuple(pts[np.argmin((((pts - np.array(seed)) * step) ** 2).sum(axis=1))])
                seeds.append(seed)
            if labels[seeds[0]] != labels[seeds[1]]:
                records.append({**record, "missed": True})
                continue
            from skimage.graph import MCP_Geometric
            depth = ndi.distance_transform_edt(np.pad(mask, 1), sampling=step)[1:-1, 1:-1, 1:-1]
            cost = np.where(mask, 1.0 / np.maximum(depth, 0.25) ** 2, -1.0)
            router = MCP_Geometric(cost, fully_connected=True, sampling=tuple(float(x) for x in step))
            router.find_costs([seeds[0]], [seeds[1]])
            new_line, _ = smooth_path(np.array(router.traceback(seeds[1])), aff)
            diameter, _ = sections(new_line, mask, aff)
            gap_points = line[site]
            _, match = cKDTree(new_line).query(gap_points)
            at_site = diameter[np.unique(match)]
            records.append({**record, "missed": False, "error_mm": float(np.median(at_site)) - true_mm,
                            "minimum_mm": float(at_site.min()), "true_minimum_mm": float(truth_d[site].min())})
    return {"eligible": True, "records": records}


# --- one grid -------------------------------------------------------------------------------

def junctions(volume, index, spacing):
    out = {}
    for name, (first, second) in JUNCTIONS.items():
        a, b = volume == index[first], volume == index[second]
        na, nb = int(a.sum()), int(b.sum())
        record = {"n_first": na, "n_second": nb}
        if na and nb:
            box = bbox(a | b, spacing, 2 * max(spacing))
            a, b = a[box], b[box]
            head, _, _ = MCG.largest_component26(a)
            tail, _, _ = MCG.largest_component26(b)
            record["linked"] = linked(a | b, head, tail)
            pairs = GC.closest_pairs(head, tail, spacing)
            record["gap_mm"] = pairs["d_box"]
            z = np.argwhere(tail)[:, 2]
            record["second_slices"] = int(z.max() - z.min() + 1)
            record["first_touches_top"] = bool((volume[..., -1] == index[first]).any() or (volume[..., 0] == index[first]).any())
            record["second_touches_border"] = bool((volume[..., -1] == index[second]).any() or (volume[..., 0] == index[second]).any())
        out[name] = record
    return out


def measure_grid(volume, index, affine, ct, grid):
    spacing = GC.spacing_from_affine(affine)
    counts = {name: int((volume == index[name]).sum()) for name in VEINS}
    out = {"spacing": [float(x) for x in spacing], "shape": list(volume.shape), "voxels": counts,
           "junctions": junctions(volume, index, spacing)}
    if not counts["inferior_vena_cava"] or not counts["iliac_vena_left"]:
        return {**out, "class26": "nonmeasurable"}, None
    union_full = np.isin(volume, [index[name] for name in VEINS])
    box = bbox(union_full, spacing, 25.0)
    vol, aff = volume[box], crop_affine(affine, box)
    masks = tuple(vol == index[name] for name in VEINS)
    union = masks[0] | masks[1] | masks[2]
    topology = MCG.classify_topology(masks)
    a, b = GC.dominant_components(masks[0], masks[1])
    out.update({k: topology[k] for k in ("class26", "class6", "ivc_ncomp26", "lciv_ncomp26",
                                         "ivc_main_voxels", "lciv_main_voxels")})
    pairs = GC.closest_pairs(a, b, spacing)
    out["dominant_gap_mm"] = pairs["d_box"]
    out["dominant_orientation"] = GC.orientation_summary(pairs["axis_gap_voxels"])["orientation"]
    out["dominant_axis_gap_voxels"] = [int(x) for x in pairs["axis_gap_voxels"][0]]
    out["whole_gap_mm"] = GC.closest_pairs(masks[0], masks[1], spacing)["d_box"]
    out["bridging_gap_mm"], out["n_pieces"] = bridging_gap(union, a, b, spacing)
    ends = {}
    for name, mask in zip(("ivc", "lciv", "rciv"), masks):
        if mask.any():
            main, _, _ = MCG.largest_component26(mask)
            z = np.argwhere(main) @ aff[2, :3] + aff[2, 3]
            ends[name] = [float(z.min()), float(z.max())]
    out["label_z_range"] = ends
    out["join_z"] = float(world(pairs["representative"].mean(axis=0), aff)[0, 2])
    out["join_xyz"] = [float(v) for v in world(pairs["representative"].mean(axis=0), aff)[0]]
    hu_of = (lambda ijk: ct.at(world(ijk, aff)))
    out["repair"] = repair(union, a, b, vol, index, spacing, hu_of)
    if out["dominant_gap_mm"] > 0:
        out["corridor"] = corridor_attenuation(pairs["minimizers"], a, b, vol, index, ct, aff, spacing)
    if topology["class26"] == "direct":
        out["contact_hu"] = contact_attenuation(a, b, ct, aff, spacing)
    route, path = centerline(union, a, b, vol, index, aff, spacing)
    if path is not None:
        route["bottleneck_radius_mm"] = GC.bottleneck_radius(a, b, union, spacing)
        route["profile"] = diameter_profile(path, union, vol, index, aff)
    out["centerline"] = route
    if grid == "inference" and topology["class26"] == "direct" and path is not None:
        pair_route, pair_path = centerline(a | b, a, b, vol, index, aff, spacing)
        if pair_path is not None:
            out["known_truth"] = known_truth(a, b, vol, index, aff, spacing, pair_path)
    return out, (vol, aff, spacing, masks, a, b, path)


# --- driver ---------------------------------------------------------------------------------

def total_index(folder):
    sidecar = json.loads((_pl.Path(folder) / "internal_labels.json").read_text())
    return {name: int(i) for i, name in sidecar["total_class_map"].items()}


def recorded_run(folder):
    """The run's own record. SAROS/case_152 has an empty qc.json (see restore_qc_record.py); the last line of
    its attempts.jsonl holds the same record, with the hashes of the files beside it."""
    text = (_pl.Path(folder) / "qc.json").read_text()
    if not text.strip():
        text = (_pl.Path(folder) / "attempts.jsonl").read_text().strip().splitlines()[-1]
    record = json.loads(text)
    if record["status"] not in ("pass", "mismatch"):
        raise ValueError(f"the recorded run is not complete: {record['status']}")
    return record


def measure_case(row, root):
    folder = _pl.Path(root) / row["cohort"] / row["case"]
    qc = recorded_run(folder)
    index = total_index(folder)
    ct = CT(row["ct_path"])
    record = {key: row[key] for key in ("cohort", "case", "mask_case", "participant")}
    native = nib.load(str(folder / "native_multilabel.nii.gz"))
    inference = nib.load(str(folder / "internal_multilabel.nii.gz"))
    volumes = {"native": np.asanyarray(native.dataobj).astype(np.uint8),
               "inference": np.asanyarray(inference.dataobj).astype(np.uint8)}
    if volumes["native"].shape != ct.data.shape or not np.allclose(native.affine, ct.affine, atol=1e-3):
        raise ValueError("the CT and the native label map do not share a grid")
    spacing = GC.spacing_from_affine(native.affine)
    record["levels"] = levels(volumes["native"], index, np.asarray(native.affine, float))
    record["attenuation"] = attenuation(volumes["native"], index, ct, np.asarray(native.affine, float), spacing)
    for grid, image in (("native", native), ("inference", inference)):
        measured, _ = measure_grid(volumes[grid], index, np.asarray(image.affine, float), ct, grid)
        recorded = qc["native_topology" if grid == "native" else "internal_topology"]
        if measured["class26"] != "nonmeasurable" and measured["class26"] != recorded["class26"]:
            raise ValueError(f"{grid}: class {measured['class26']} differs from the recorded {recorded['class26']}")
        record[grid] = measured
    return record


def worker(task):
    row, root = task
    started = time.time()
    try:
        record = measure_case(row, root)
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record = {"cohort": row["cohort"], "case": row["case"], "status": "failed",
                  "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-1500:]}
    record["seconds"] = round(time.time() - started, 1)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--grid-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cases", default="")
    args = parser.parse_args(argv)
    rows = json.load(open(args.manifest))
    if args.cases:
        wanted = args.cases.split(",")
        rows = [r for r in rows if r["case"] in wanted]
    rows = rows[args.shard::args.shards]
    out = _pl.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with open(str(out) + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for k, record in enumerate(pool.map(worker, [(r, args.grid_root) for r in rows]), 1):
            failed += record["status"] != "ok"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["cohort"], record["case"], record["status"], record["seconds"],
                  record.get("error", ""), flush=True)
    os.replace(str(out) + ".partial", out)
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
