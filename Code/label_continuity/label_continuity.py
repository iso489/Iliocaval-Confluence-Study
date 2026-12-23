#!/usr/bin/env python3
"""Do labels that belong together meet? A check of segmentation masks that needs no reference standard.

    python label_continuity.py MASK [MASK ...] [--out report.csv] [--pairs pairs.json] [--labels labels.json] [--workers N]

MASK is a NIfTI label map with one number per structure, or a folder with one binary file per structure (NAME.nii.gz),
as in the TotalSegmentator dataset. Without further options the 21 pairs of TotalSegmentator labels that divide one
vessel, one tract, or one organ are checked.

For every pair the report gives
    status          joined, apart, or absent (one of the two labels has no voxel)
    direct          whether the two labels are joined without the labels listed under "through"
    gap_mm          the smallest distance that has to be spanned to join them; 0 when they are joined
    end_mm          the distance from the gap to the end of the scan; a gap near the end may be the end of the scan
    narrowing_pct   for vessels, the reduction of the smallest diameter at the junction from the diameter farther along
    change_mm       for vessels, the distance from the narrowest point to the nearest change of label
    flag            "review" when the labels are apart, or when a narrowing above 50% lies within 3 mm of a change of label

A flag asks for a look at the image. It does not tell an artifact from a true stenosis, and a mask without a flag is not
shown to be correct. Use the grid on which the network predicts: a coarser grid can join labels that the network left apart.

Requires numpy, scipy, nibabel, and, for the diameter, scikit-image.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

CUBE = np.ones((3, 3, 3), bool)          # voxels that share a face, an edge, or a corner are neighbors
START_MM, STOP_MM = 40.0, 10.0           # ends of the path: above the lower end of the trunk, above the lower end of the branch
NEAR_MM, FAR_MM = 20.0, 60.0             # the junction, and the part of the branch that gives the diameter farther along
PLANE_MM, STEP_MM = 20.0, 0.5            # half width and step of the planes across the path
LIMIT_PCT, CHANGE_MM = 50.0, 3.0         # the rule of the flag
FIELDS = ("mask", "first", "second", "status", "direct", "gap_mm", "end_mm", "smallest_mm", "farther_mm", "narrowing_pct", "change_mm", "flag", "note")

# Numbers of the structures in the "total" task of TotalSegmentator, version 2
LABELS = {"stomach": 6, "esophagus": 15, "small_bowel": 18, "duodenum": 19, "colon": 20, "heart": 51, "aorta": 52, "pulmonary_vein": 53,
          "brachiocephalic_trunk": 54, "subclavian_artery_right": 55, "subclavian_artery_left": 56, "common_carotid_artery_right": 57,
          "common_carotid_artery_left": 58, "brachiocephalic_vein_left": 59, "brachiocephalic_vein_right": 60, "atrial_appendage_left": 61,
          "superior_vena_cava": 62, "inferior_vena_cava": 63, "iliac_artery_left": 65, "iliac_artery_right": 66, "iliac_vena_left": 67,
          "iliac_vena_right": 68, "spinal_cord": 79, "brain": 90}


def _pair(first, second, through=(), diameter=False):
    return {"first": first, "second": second, "through": list(through), "diameter": diameter}


# The first label is the trunk. "diameter" needs a trunk that lies above its branch, as at the iliac junctions.
PAIRS = [_pair("inferior_vena_cava", "iliac_vena_left", ["iliac_vena_right"], True), _pair("inferior_vena_cava", "iliac_vena_right", ["iliac_vena_left"], True),
         _pair("aorta", "iliac_artery_left", ["iliac_artery_right"], True), _pair("aorta", "iliac_artery_right", ["iliac_artery_left"], True),
         *[_pair(*p) for p in (("superior_vena_cava", "brachiocephalic_vein_left"), ("superior_vena_cava", "brachiocephalic_vein_right"),
                               ("aorta", "brachiocephalic_trunk"), ("aorta", "common_carotid_artery_left"), ("aorta", "subclavian_artery_left"),
                               ("brachiocephalic_trunk", "common_carotid_artery_right"), ("brachiocephalic_trunk", "subclavian_artery_right"),
                               ("heart", "aorta"), ("heart", "superior_vena_cava"), ("heart", "inferior_vena_cava"), ("heart", "pulmonary_vein"),
                               ("heart", "atrial_appendage_left"), ("esophagus", "stomach"), ("stomach", "duodenum"), ("duodenum", "small_bowel"),
                               ("small_bowel", "colon"), ("brain", "spinal_cord"))]]


# --- connection and gap ------------------------------------------------------------------------------------------

def largest(mask):
    """The largest piece of a label."""
    labels, n = ndi.label(mask, CUBE)
    if not n:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def surface(mask):
    return mask & ~ndi.binary_erosion(mask, ndi.generate_binary_structure(3, 1), border_value=0)


def distance(pa, pb, spacing):
    """Smallest distance between the surfaces of two groups of voxels, and the closest pair."""
    tree, reach = cKDTree(pa * spacing), float(np.linalg.norm(spacing)) + 1e-9
    d, _ = tree.query(pb * spacing)
    keep = np.flatnonzero(d <= d.min() + reach)
    best = (math.inf, None, None)
    for j, near in zip(keep, tree.query_ball_point(pb[keep] * spacing, d.min() + reach)):
        gaps = np.sqrt(((np.maximum(np.abs(pa[near] - pb[j]) - 1, 0) * spacing) ** 2).sum(axis=1))
        k = int(gaps.argmin())
        if gaps[k] < best[0]:
            best = (float(gaps[k]), pa[near[k]], pb[j])
    return best


def joined(union, a, b):
    labels, _ = ndi.label(union, CUBE)
    return bool(np.intersect1d(np.unique(labels[a]), np.unique(labels[b])).size)


def gap(union, a, b, spacing):
    """The smallest distance that has to be spanned to join a and b when other pieces of the labels serve as stepping stones."""
    labels, n = ndi.label(union, CUBE)
    start, stop = int(labels[tuple(np.argwhere(a)[0])]), int(labels[tuple(np.argwhere(b)[0])])
    if start == stop:
        return 0.0
    edge = surface(union)
    points = {k: np.argwhere(edge & (labels == k)) for k in range(1, n + 1)}
    best = {k: distance(points[start], points[k], spacing)[0] for k in points if k != start}
    worst = 0.0
    while True:
        k = min(best, key=lambda key: (best[key], key))
        worst = max(worst, best.pop(k))
        if k == stop:
            return worst
        for other in best:
            if best[other] > worst:
                best[other] = min(best[other], distance(points[k], points[other], spacing)[0])


# --- diameter ----------------------------------------------------------------------------------------------------

def world(index, affine):
    return np.atleast_2d(index) @ affine[:3, :3].T + affine[:3, 3]


def route(union, a, b, affine, spacing):
    """A path near the middle of the mask from the trunk to the lower part of the branch."""
    from skimage.graph import MCP_Geometric
    depth = ndi.distance_transform_edt(np.pad(union, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    ends = []
    for mask, above in ((a, START_MM), (b, STOP_MM)):
        points = np.argwhere(mask)
        z = points @ affine[2, :3] + affine[2, 3]
        off = np.abs(z - min(z.min() + above, z.max()))
        near = np.flatnonzero(off <= off.min() + 1e-6)
        ends.append(tuple(points[near[np.argmax(depth[tuple(points[near].T)])]]))
    cost = np.where(union, 1.0 / np.maximum(depth, 0.25) ** 2, -1.0)
    search = MCP_Geometric(cost, fully_connected=True, sampling=tuple(float(s) for s in spacing))
    search.find_costs([ends[0]], [ends[1]])
    return np.array(search.traceback(ends[1]))


def smooth(path, affine):
    """The path in mm, smoothed over 3 mm, with one point every millimeter."""
    points = world(path, affine)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.arange(0, s[-1] + 1e-9, 1.0)
    line = np.stack([np.interp(grid, s, points[:, k]) for k in range(3)], axis=1)
    return ndi.gaussian_filter1d(line, 3.0, axis=0, mode="nearest"), grid


def diameters(line, mask, affine):
    """At each point the diameter of a circle with the area of the mask on the plane across the path."""
    tangent = np.gradient(ndi.gaussian_filter1d(line, 2.0, axis=0, mode="nearest"), axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    offsets = np.arange(-PLANE_MM, PLANE_MM + 1e-9, STEP_MM)
    uu, vv = np.meshgrid(offsets, offsets, indexing="ij")
    field, inverse, centre = mask.astype(np.float32), np.linalg.inv(affine[:3, :3]).T, len(offsets) // 2
    area = np.zeros(len(line))
    for k, (point, t) in enumerate(zip(line, tangent)):
        e1 = np.cross(t, [1.0, 0, 0] if abs(t[0]) < 0.8 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        plane = point + uu[..., None] * e1 + vv[..., None] * np.cross(t, e1)
        index = (plane.reshape(-1, 3) - affine[:3, 3]) @ inverse
        inside = ndi.map_coordinates(field, index.T, order=1, mode="constant", cval=0.0).reshape(uu.shape) >= 0.5
        labels, n = ndi.label(inside)
        if not n:
            continue
        here = labels[centre, centre]
        if not here:                     # smoothing can move the point just outside a narrow neck
            off, where = ndi.distance_transform_edt(~inside, sampling=STEP_MM, return_indices=True)
            if off[centre, centre] > 3.0:
                continue
            here = labels[where[0][centre, centre], where[1][centre, centre]]
        area[k] = (labels == here).sum() * STEP_MM ** 2
    return 2 * np.sqrt(area / np.pi)


def narrowing(union, a, b, first, second, affine, spacing):
    """The smallest diameter at the junction against the diameter 20 to 60 mm farther along the branch."""
    path = route(union, a, b, affine, spacing)
    line, s = smooth(path, affine)
    d = np.round(diameters(line, union, affine), 2)          # as in the article: equal diameters are ties, and the first one counts
    _, nearest = cKDTree(world(path, affine)).query(line)
    where = tuple(path[nearest].T)
    in_first, in_second = first[where], second[where]
    label = np.where(in_first, 1, np.where(in_second, 2, 3))
    if not in_second.any() or in_second.all():
        return {"note": "the path does not cross the junction"}
    changes = s[np.flatnonzero(np.diff(label) != 0)] + 0.5
    begin, end = s[np.flatnonzero(~in_first)[0]], s[np.flatnonzero(~in_second)[-1]]
    near = (s >= begin - NEAR_MM) & (s <= end + NEAR_MM)
    far = in_second & (s - end > NEAR_MM) & (s - end <= FAR_MM)
    if far.sum() < 10:
        return {"note": "less than 10 mm of the branch beyond the junction", "smallest_mm": float(d[near].min())}
    farther = float(np.median(d[far]))
    whole = np.flatnonzero(s <= end + FAR_MM)
    lowest = whole[np.argmin(d[whole])]
    return {"smallest_mm": float(d[near].min()), "farther_mm": farther, "narrowing_pct": 100 * (1 - float(d[near].min()) / farther),
            "change_mm": float(np.abs(changes - s[lowest]).min())}


# --- one mask ----------------------------------------------------------------------------------------------------

def spacing_of(affine):
    axes = np.asarray(affine, float)[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    if (spacing <= 0).any() or not np.allclose((axes / spacing).T @ (axes / spacing), np.eye(3), atol=1e-5):
        raise ValueError("the axes of the mask are not orthogonal, so distances cannot be measured")
    if int(np.abs(axes[2]).argmax()) != 2:
        raise ValueError("the third axis of the mask does not run along the body; reorient the file first")
    return spacing


def check(first, second, through, affine, diameter=False):
    """One pair of labels, given as boolean arrays on one grid; `through` is a third mask or None."""
    if not first.any() or not second.any():
        return {"status": "absent", "note": "no voxel of " + " and ".join(n for n, m in (("the first label", first), ("the second label", second)) if not m.any())}
    affine, spacing, length = np.asarray(affine, float), spacing_of(affine), first.shape[2]
    union = first | second if through is None else first | second | through
    margin = np.ceil(25.0 / spacing).astype(int)
    axes = [np.flatnonzero(union.any(axis=tuple(k for k in range(3) if k != axis))) for axis in range(3)]
    box = tuple(slice(max(int(i[0]) - m, 0), int(i[-1]) + m + 1) for i, m in zip(axes, margin))
    union, first, second = union[box], first[box], second[box]
    moved = affine.copy()
    moved[:3, 3] = world([b.start for b in box], affine)[0]
    a, b = largest(first), largest(second)
    out = {"status": "joined" if joined(union, a, b) else "apart", "direct": joined(first | second, a, b), "gap_mm": gap(union, a, b, spacing)}
    if out["status"] == "apart":
        _, p, q = distance(np.argwhere(surface(a)), np.argwhere(surface(b)), spacing)
        low, high = sorted((int(p[2]) + box[2].start, int(q[2]) + box[2].start))
        out["end_mm"] = float(min(low, length - 1 - high) * spacing[2])
    elif diameter:
        out.update(narrowing(union, a, b, first, second, moved, spacing))
    narrow = "narrowing_pct" in out and out["narrowing_pct"] > LIMIT_PCT and out["change_mm"] <= CHANGE_MM
    out["flag"] = "review" if out["status"] == "apart" or narrow else ""
    return out


class Mask:
    """A label map, or a folder with one binary file per structure."""

    def __init__(self, path, labels):
        self.path, self.labels = pathlib.Path(path), labels
        self.volume = None
        if not self.path.is_dir():
            image = nib.load(str(self.path))
            self.volume, self.affine = np.asanyarray(image.dataobj), np.asarray(image.affine, float)
            if self.volume.ndim != 3:
                raise ValueError("the mask is not three-dimensional")

    def __getitem__(self, name):
        if self.volume is not None:
            if name not in self.labels:
                raise KeyError(f"no number is given for the label {name}")
            return self.volume == self.labels[name]
        path = self.path / f"{name}.nii.gz"
        if not path.exists():
            raise KeyError(f"no file {path.name} in {self.path}")
        image = nib.load(str(path))
        self.affine = np.asarray(image.affine, float)
        return np.asanyarray(image.dataobj) > 0


def read(task):
    """All pairs of one mask. A mask that cannot be read gives one row with the reason; it is never left out."""
    path, pairs, labels = task
    try:
        mask, rows = Mask(path, labels), []
        for p in pairs:
            first, second = mask[p["first"]], mask[p["second"]]
            through = np.any([mask[name] for name in p["through"]], axis=0) if p.get("through") else None
            rows.append({"mask": str(path), "first": p["first"], "second": p["second"], **check(first, second, through, mask.affine, p.get("diameter", False))})
        return rows
    except Exception as error:
        return [{"mask": str(path), "status": "failed", "note": f"{type(error).__name__}: {error}"}]


def wilson(k, n, z=1.959963984540054):
    p, s = k / n, z * z / n
    half = z * math.sqrt(p * (1 - p) / n + s / (4 * n))
    return 100 * max(0.0, (p + s / 2 - half) / (1 + s)), 100 * min(1.0, (p + s / 2 + half) / (1 + s))


def summary(rows, pairs):
    """How often each pair is apart or flagged over all masks."""
    lines = [f"{'pair':58s} {'masks':>6s} {'apart':>6s} {'% (95% CI)':>22s} {'near scan end':>14s} {'review':>7s}"]
    for p in pairs:
        r = [x for x in rows if x.get("first") == p["first"] and x.get("second") == p["second"] and x["status"] in ("joined", "apart")]
        if not r:
            continue
        apart = [x for x in r if x["status"] == "apart"]
        low, high = wilson(len(apart), len(r))
        share = f"{100 * len(apart) / len(r):.1f} ({low:.1f}, {high:.1f})"
        lines.append(f"{p['first'] + ' - ' + p['second']:58s} {len(r):6d} {len(apart):6d} {share:>22s} {sum(x['end_mm'] <= 10 for x in apart):14d} {sum(x['flag'] == 'review' for x in r):7d}")
    return "\n".join(lines)


def text(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("masks", nargs="+", help="label maps (.nii, .nii.gz) or folders with one file per structure")
    parser.add_argument("--out", help="write the report to this CSV file (default: standard output)")
    parser.add_argument("--labels", help='JSON file with the number of each structure, {"name": number}; needed for other models than TotalSegmentator, version 2')
    parser.add_argument("--pairs", help='JSON file with a list of {"first": name, "second": name, "through": [names], "diameter": true or false}')
    parser.add_argument("--workers", type=int, default=1, help="masks read at the same time")
    args = parser.parse_args(argv)
    labels = json.loads(pathlib.Path(args.labels).read_text()) if args.labels else LABELS
    pairs = json.loads(pathlib.Path(args.pairs).read_text()) if args.pairs else PAIRS
    tasks = [(path, pairs, labels) for path in args.masks]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [row for part in pool.map(read, tasks) for row in part]
    else:
        rows = [row for task in tasks for row in read(task)]
    stream = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(stream, FIELDS)
    writer.writeheader()
    writer.writerows({key: text(row.get(key)) for key in FIELDS} for row in rows)
    if args.out:
        stream.close()
    failed = [row for row in rows if row["status"] == "failed"]
    print(summary(rows, pairs), file=sys.stderr)
    for row in failed:
        print(f"failed: {row['mask']}: {row['note']}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
