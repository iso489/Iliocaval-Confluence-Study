"""Pictures of single examinations for the figures: label surfaces voxel by voxel, CT sections, straightened CT.

World coordinates are those of the NIfTI files (x to the right of the patient, y to the front, z to the head). Every
picture is seen from the front or, in axial sections, from below: the right side of the patient is on the left.
"""
from __future__ import annotations

import json
import pathlib

import ct_lumen as CL
import mechanism_analyses as MA
import nibabel as nib
import numpy as np
from matplotlib.colors import to_rgb
from scipy import ndimage as ndi

EM2 = CL.EM2
MANIFEST = []                            # what was drawn, one entry per picture (written by make_figures.py)
NAMES = {"ivc": "inferior_vena_cava", "left": "iliac_vena_left", "right": "iliac_vena_right", "aorta": "aorta", "left_artery": "iliac_artery_left", "right_artery": "iliac_artery_right"}


class Case:
    """The CT of one examination and any number of label maps, as {name: boolean array, affine}."""

    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        self.ct = next((EM2.CT(self.folder / n) for n in ("ct.nii.gz", "CT.nii.gz") if (self.folder / n).exists()), None)

    def labels(self, grid):
        """`native`, `inference` (cohorts), `annotation` or a label map at the given path (released CTs), `masks` (one file for each vein)."""
        if grid == "masks":
            images = {k: nib.load(str(self.folder / f"{NAMES[k]}.nii.gz")) for k in ("ivc", "right", "left")}
            return {k: np.asanyarray(i.dataobj) > 0 for k, i in images.items()}, images["ivc"].affine
        if grid == "annotation":
            images = {k: nib.load(str(self.folder / "segmentations" / f"{n}.nii.gz")) for k, n in NAMES.items()}
            return {k: np.asanyarray(i.dataobj) > 0 for k, i in images.items()}, images["ivc"].affine
        file, index = (self.folder / {"native": "native_multilabel.nii.gz", "inference": "internal_multilabel.nii.gz"}[grid], EM2.total_index(self.folder)) if grid in ("native", "inference") else (grid, VESSEL_NETWORK)
        image = nib.load(str(file))
        volume = np.asanyarray(image.dataobj).astype(np.uint8)
        masks = {k: volume == index[n] for k, n in NAMES.items()}
        if not masks["ivc"].any():
            raise ValueError(f"{self.folder.name}, {grid}: no vena cava")
        return masks, image.affine


# the numbers of the labels in the output of the network for the vessels, which made the predictions of the released CTs
VESSEL_NETWORK = {"aorta": 2, "inferior_vena_cava": 13, "iliac_artery_left": 15, "iliac_artery_right": 16, "iliac_vena_left": 17, "iliac_vena_right": 18}


def note(panel, case, kind, **what):
    """Keep how a picture was made: the examination, the grid, the place in mm, the view, and the settings."""
    plain = lambda v: [round(float(x), 3) for x in np.ravel(v)] if isinstance(v, (np.ndarray, list, tuple)) and not any(isinstance(x, str) for x in v) else v  # noqa: E731
    MANIFEST.append({"panel": panel, "case": case.folder.name if isinstance(case, Case) else str(case), "folder": str(case.folder) if isinstance(case, Case) else None, "kind": kind, **{k: plain(v) for k, v in what.items()}})


def caudal_end(mask, affine):
    """Center of the lowest slice of the largest piece of a label, in world coordinates."""
    pieces, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n > 1:
        mask = pieces == 1 + int(np.argmax(np.bincount(pieces.ravel())[1:]))
    points = EM2.world(np.argwhere(mask), affine)
    low = points[:, 2].min()
    return points[points[:, 2] < low + 0.51 * abs(affine[2, 2])].mean(0)


def quads(mask, affine):
    """The faces of the voxels at the border of a mask: corners (n, 4, 3) in world coordinates, outward normals (n, 3)."""
    padded = np.pad(mask, 1)
    corners, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            face = np.argwhere(padded & ~np.roll(padded, -sign, axis)) - 1
            if not len(face):
                continue
            u, v = [a for a in range(3) if a != axis]
            square = np.zeros((4, 3))
            square[:, axis] = sign / 2
            square[[0, 1, 2, 3], u] = (-0.5, 0.5, 0.5, -0.5)
            square[[0, 1, 2, 3], v] = (-0.5, -0.5, 0.5, 0.5)
            corners.append(EM2.world((face[:, None] + square[None]).reshape(-1, 3), affine).reshape(-1, 4, 3))
            normal = np.zeros(3)
            normal[axis] = sign
            normal = affine[:3, :3] @ normal
            normals.append(np.tile(normal / np.linalg.norm(normal), (len(face), 1)))
    return np.concatenate(corners), np.concatenate(normals)


def voxels(masks, affine, center, width, height, pixels=1400, turn=0.0, tilt=0.0, depth=200.0, line=2.0, clear=False):
    """The label surfaces voxel by voxel, seen from the front in parallel projection on white. masks: [(mask, color)].

    `turn` moves the viewer to the patient's right, `tilt` upwards, both in degrees. Faces turned away are darker.
    With `clear`, the ground is transparent and a fourth channel is returned."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    a, b = np.radians(turn), np.radians(tilt)
    view = np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])        # from the junction to the viewer
    plot = pv.Plotter(off_screen=True, window_size=(pixels, int(round(pixels * height / width))), lighting="none")
    plot.set_background("white")
    reach = np.array([width, depth, height]) * 0.75
    for mask, color in masks:
        index = EM2.index_of(np.array([center - reach, center + reach]), affine)
        low, high = np.floor(index.min(0)).astype(int).clip(0), np.ceil(index.max(0)).astype(int) + 1
        box = tuple(slice(p, q) for p, q in zip(low, high))
        part = mask[box]
        if not part.any():
            continue
        corners, normals = quads(part, EM2.crop_affine(affine, box))
        mesh = pv.PolyData(corners.reshape(-1, 3), np.hstack([np.full((len(corners), 1), 4), np.arange(4 * len(corners)).reshape(-1, 4)]).ravel())
        shade = 0.30 + 0.70 * np.clip(normals @ view, 0, 1)
        mesh.cell_data["rgb"] = (255 * np.clip(shade[:, None] * np.array(to_rgb(color)), 0, 1)).astype(np.uint8)
        plot.add_mesh(mesh, scalars="rgb", rgb=True, lighting=False)
        edges = mesh.clean(tolerance=1e-6).extract_feature_edges(feature_angle=30, boundary_edges=False, non_manifold_edges=True, manifold_edges=False)
        if edges.n_points:
            edges.points = np.asarray(edges.points) + 0.12 * view                      # in front of the faces that they border
            plot.add_mesh(edges, color="#10161B", line_width=line, lighting=False)
    plot.camera.parallel_projection = True
    plot.camera.focal_point = tuple(center)
    plot.camera.position = tuple(np.asarray(center) + 600 * view)
    plot.camera.up = (0, 0, 1)
    plot.camera.parallel_scale = height / 2
    plot.camera.clipping_range = (1, 1500)
    plot.enable_anti_aliasing("ssaa")
    image = plot.screenshot(return_img=True, transparent_background=clear)
    plot.close()
    return image if clear else image[:, :, :3]


def surface(mask, affine, sigma):
    """A smooth surface around a mask, for orientation only. No measurement is made on it."""
    import pyvista as pv
    field = ndi.gaussian_filter(np.pad(mask, 3).astype(np.float32), sigma)
    grid = pv.ImageData(dimensions=field.shape)
    grid["v"] = field.ravel(order="F")
    mesh = grid.contour([0.5], scalars="v")
    mesh.points = EM2.world(np.asarray(mesh.points) - 3, affine)
    return mesh.compute_normals(auto_orient_normals=True)


def anatomy(case, grid, center, width, height, colors, bone="#E4E0D8", pixels=1500):
    """The great vessels in front of the bones, seen from the front in parallel projection, with smooth surfaces.

    colors: [{label: color}, ...]; the labels of one group are drawn as one surface, colored by the nearest label.
    The bones are the largest piece of the CT above 190 HU, apart from the vessels."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    masks, affine = case.labels(grid)
    reach = np.array([width, 230.0, height]) * 0.6
    index = EM2.index_of(np.array([center - reach, center + reach]), affine)
    box = tuple(slice(max(int(np.floor(a)), 0), int(np.ceil(b)) + 1) for a, b in zip(index.min(0), index.max(0)))
    masks, affine = {k: v[box] for k, v in masks.items()}, EM2.crop_affine(affine, box)
    hard = ndi.binary_opening(ndi.gaussian_filter(np.asarray(case.ct.data[box], np.float32), 0.7) > 190)
    hard &= ~ndi.binary_dilation(np.logical_or.reduce(list(masks.values())), iterations=2)
    pieces, _ = ndi.label(hard)
    hard = pieces == 1 + int(np.argmax(np.bincount(pieces.ravel())[1:]))
    plot = pv.Plotter(off_screen=True, window_size=(pixels, int(round(pixels * height / width))))
    plot.set_background("white")
    plot.add_mesh(surface(hard, affine, 0.9), color=bone, smooth_shading=True, ambient=0.42, diffuse=0.58, specular=0.0)
    for group in colors:
        mesh = surface(np.logical_or.reduce([masks[n] for n in group]), affine, 0.8)
        nearest = np.stack([ndi.distance_transform_edt(~masks[n], sampling=EM2.GC.spacing_from_affine(affine)) for n in group]).argmin(0)
        at = np.round(EM2.index_of(np.asarray(mesh.points), affine)).astype(int).clip(0, np.array(nearest.shape) - 1)
        mesh["rgb"] = (255 * np.array([to_rgb(c) for c in group.values()])[nearest[tuple(at.T)]]).astype(np.uint8)
        plot.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True, ambient=0.38, diffuse=0.68, specular=0.10, specular_power=12)
    plot.camera.parallel_projection = True
    plot.camera.focal_point = tuple(center)
    plot.camera.position = tuple(np.asarray(center) + [0, 600, 0])
    plot.camera.up = (0, 0, 1)
    plot.camera.parallel_scale = height / 2
    plot.camera.clipping_range = (1, 1500)
    plot.enable_anti_aliasing("ssaa")
    image = plot.screenshot(return_img=True)
    plot.close()
    return image[:, :, :3]


def crossing(front, back, affine):
    """Where one vessel lies in front of another: the middle of the area in which both are met from front to back, in world coordinates."""
    both = front.any(1) & back.any(1)
    if not both.any():
        raise ValueError("the vessels do not cross")
    points = []
    for i, k in np.argwhere(both):
        a, b = (EM2.world(np.array([[i, j, k] for j in np.flatnonzero(m[i, :, k])]), affine) for m in (front, back))
        if a[:, 1].min() < b[:, 1].max() - 1.0:
            raise ValueError("the first vessel is not in front of the second")
        points.append((a[0, 0], (a[:, 1].min() + b[:, 1].max()) / 2, a[0, 2]))
    return np.mean(points, axis=0)


def veins_part(hu, right, left, other, affine, below, low, high=230.0):
    """How far below a level two veins that share one lumen on the CT become separate, in mm: the middle between the last slice in which one
    region holds both labels and the first in which each has its own. The lumen is what lies between the two thresholds, without the arteries."""
    lumen = ndi.gaussian_filter(np.asarray(hu, np.float32), (0.8, 0.8, 0))
    lumen = (lumen > low) & (lumen < high) & ~other
    levels = affine[2, 2] * np.arange(hu.shape[2]) + affine[2, 3]
    last = None
    for k in np.argsort(-levels):
        if levels[k] >= below or not (right[:, :, k].any() and left[:, :, k].any()):
            continue
        regions, n = ndi.label(ndi.binary_opening(lumen[:, :, k]))
        a, b = (int(np.bincount(regions[m[:, :, k]], minlength=n + 1)[1:].argmax()) + 1 if (regions[m[:, :, k]] > 0).any() else 0 for m in (right, left))
        if not (a and b):
            raise ValueError("a vein has no lumen on the CT at this level")
        if a != b:
            if last is None:
                raise ValueError("the veins share no lumen below this level")
            return float(below - (last + levels[k]) / 2)
        last = levels[k]
    raise ValueError("the veins do not become separate")


def joined(masks, affine, trunk="ivc", branch="left", through=("right",)):
    """Whether a path of neighboring voxels (faces, edges, corners) leads from one label to the other, computed from the label map itself."""
    union = np.logical_or.reduce([masks[k] for k in (trunk, branch, *through)])
    box = EM2.bbox(union, EM2.GC.spacing_from_affine(affine), 5.0)
    a, b = (EM2.MCG.largest_component26(masks[k][box])[0] for k in (trunk, branch))
    return bool(EM2.linked(union[box], a, b))


def expect(panel, found, shown):
    """A picture must show the state that its text and the tables give."""
    if bool(found) != bool(shown):
        raise ValueError(f"{panel}: the picture and its text disagree")


def around_the_end(masks, affine, reach=115.0):
    """The masks cut to the body within `reach` mm above and below the lower end of the vena cava: (masks, affine)."""
    planes = np.flatnonzero(np.bincount(np.nonzero(masks["ivc"])[2], minlength=masks["ivc"].shape[2]))
    low = planes.min() if affine[2, 2] > 0 else planes.max()
    span = int(np.ceil(reach / abs(affine[2, 2])))
    box = (slice(None), slice(None), slice(max(low - span, 0), low + span + 1))
    masks = {k: v[box] for k, v in masks.items()}
    any_ = np.logical_or.reduce(list(masks.values()))
    sides = [np.flatnonzero(any_.any(tuple(a for a in range(3) if a != axis))) for axis in (0, 1)]
    inner = tuple(slice(max(s.min() - 3, 0), s.max() + 4) for s in sides) + (slice(None),)
    return {k: v[inner] for k, v in masks.items()}, EM2.crop_affine(affine, (*inner[:2], box[2]))


def contact(masks, affine, one="ivc", others=("left", "right")):
    """The middle of the voxels of one label that touch the others by a face, an edge or a corner, in world coordinates; None if there are none."""
    masks, affine = around_the_end(masks, affine)
    touching = np.argwhere(masks[one] & ndi.binary_dilation(np.logical_or.reduce([masks[k] for k in others]), np.ones((3, 3, 3), bool)))
    return EM2.world(touching, affine).mean(0) if len(touching) else None


def gap_line(masks, affine, beyond=12.0, step=0.25):
    """The straight line between the nearest voxels of the vena cava and of the left iliac vein (the largest piece of each), drawn on by `beyond` mm at both ends.

    Returns the points, the distance along the line from the middle of the gap (vena cava first), and which points lie in no label of a vein."""
    spacing = EM2.GC.spacing_from_affine(affine)
    around = EM2.bbox(masks["ivc"] | masks["left"], spacing, 5.0)
    a, b = EM2.GC.dominant_components(masks["ivc"][around], masks["left"][around])
    start, stop = EM2.world(EM2.GC.closest_pairs(a, b, spacing)["representative"], EM2.crop_affine(affine, around))
    length = np.linalg.norm(stop - start)
    s = np.arange(-length / 2 - beyond, length / 2 + beyond + step / 2, step)
    points = (start + stop) / 2 + s[:, None] * (stop - start) / length
    return points, s, ~cut(masks["ivc"] | masks["left"] | masks["right"], affine, points[None])[0]


def along(case, points, radius=1.5):
    """Attenuation along a line: the mean over nine parallel lines within `radius` mm of it."""
    forward = points[-1] - points[0]
    one = np.cross(forward, [0.0, 0.0, 1.0] if abs(forward[2]) < 0.9 * np.linalg.norm(forward) else [1.0, 0.0, 0.0])
    one = one / np.linalg.norm(one)
    two = np.cross(forward, one) / np.linalg.norm(forward)
    lines = [points] + [points + radius * (np.cos(q) * one + np.sin(q) * two) for q in np.arange(8) * np.pi / 4]
    return np.mean([case.ct.at(p) for p in lines], axis=0)


def gray(hu, level=60.0, window=400.0):
    return np.clip(255 * (hu - (level - window / 2)) / window, 0, 255).astype(np.uint8)


def section(case, center, right, up, width, height, step=0.35, thick=0.0):
    """A plane of the CT through `center`: (points, HU). `right` and `up` are unit vectors of the picture. `thick`: mean over so many mm."""
    u, v = (np.arange(-x / 2 + step / 2, x / 2, step) for x in (width, height))
    points = np.asarray(center) + u[None, :, None] * np.asarray(right) + v[::-1][:, None, None] * np.asarray(up)
    across = np.cross(right, up)
    layers = np.arange(-thick / 2, thick / 2 + 1e-9, 1.0) if thick else [0.0]
    hu = np.nanmean([case.ct.at((points + t * across).reshape(-1, 3)).reshape(points.shape[:2]) for t in layers], axis=0)
    return points, np.nan_to_num(hu, nan=-1000.0)


def cut(mask, affine, points):
    """The voxels of a mask that the points of a section lie in."""
    index = np.round(EM2.index_of(points.reshape(-1, 3), affine)).astype(int)
    inside = ((index >= 0) & (index < mask.shape)).all(1)
    out = np.zeros(len(index), bool)
    out[inside] = mask[tuple(index[inside].T)]
    return out.reshape(points.shape[:2])


def outline(ax, region, color, lw=1.0, **k):
    """The border of a region of a picture, along the pixels (`ax` shows the picture with one unit per pixel)."""
    r = np.pad(region, 1)
    for axis in (0, 1):
        where = np.argwhere(r != np.roll(r, -1, axis))
        a = where - 0.5
        if axis == 0:
            segments = np.stack([np.c_[a[:, 1] - 1, a[:, 0]], np.c_[a[:, 1], a[:, 0]]], 1)
        else:
            segments = np.stack([np.c_[a[:, 1], a[:, 0] - 1], np.c_[a[:, 1], a[:, 0]]], 1)
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segments, colors=color, linewidths=lw, capstyle="projecting", **k))


CLEAR_OF_THE_SPINE = CL.CLEAR_OF_THE_SPINE


def straight(case, kind, before=30.0, after=60.0, half=15.0, step=0.25, sections=False, outline=None):
    """The CT along one vessel with its path made straight: the front of the body is up, the trunk is on the left.

    With `sections`, the planes across the path 20 mm above the end of the label of the trunk, at the narrowest point of
    the mask near the junction, and at the first place beyond it that has the distal width, are returned as well. Of the
    region above the threshold, they hold the piece that is measured ("strict") and the part of it that is drawn ("shown",
    see within_reach). `outline` are settings of ct_lumen.vessel.
    Returns the picture (HU), its scale, the edges of the mask and of the lumen on the CT along the front-to-back line
    through the path, and the record of ct_lumen.py. Position 0 is the end of the label of the trunk."""
    image = nib.load(str(case.folder / "native_multilabel.nii.gz"))
    index, volume, affine = EM2.total_index(case.folder), np.asanyarray(image.dataobj).astype(np.uint8), np.asarray(image.affine, float)
    if volume.shape != case.ct.data.shape or not np.allclose(affine, case.ct.affine, atol=1e-3):
        raise ValueError("the CT and the native label map do not share a grid")
    muscle = float(np.median(case.ct.data[np.isin(volume, [index["iliopsoas_left"], index["iliopsoas_right"]])]))
    outline = outline or {}
    record = CL.vessel(volume, index, case.ct.data, affine, kind, muscle, geometry=True, **outline)
    if record["state"] != "measured":
        raise ValueError(f"{case.folder.name}, {kind}: {record['state']}")
    s, line, label = np.asarray(record["s_mm"]), np.asarray(record["xyz"]), np.asarray(record["label"])
    zero = MA.end_of_trunk(s, label)
    at = np.arange(-before, after + 1e-9, step)
    dense = np.stack([np.interp(at + zero, s, line[:, k], left=np.nan, right=np.nan) for k in range(3)], 1)
    fronts = np.stack([(p[-1, 0] - p[0, 0]) * f[0] + (p[0, -1] - p[0, 0]) * f[1] for p, f in CL.planes(line)])      # the front-to-back line in space
    fronts /= np.linalg.norm(fronts, axis=1, keepdims=True)
    front = np.stack([np.interp(at + zero, s, fronts[:, k]) for k in range(3)], 1)
    front *= np.sign(front[:, 1:2])                                                                              # towards the front
    t = np.arange(half, -half - 1e-9, -step)
    hu = case.ct.at((dense[None] + t[:, None, None] * front[None]).reshape(-1, 3)).reshape(len(t), len(at))
    ys = {"mask": [], "strict": []}
    codes = [index[n] for n in CL.VESSELS[kind]]
    union = np.isin(volume, codes)
    other = [index[n] for n in CL.VESSELS["artery" if kind == "vein" else "vein"]]
    spacing = EM2.GC.spacing_from_affine(affine)
    box = EM2.bbox(cylinder(line, volume.shape, affine), spacing, 30.0)
    vol, aff, u = volume[box], EM2.crop_affine(affine, box), union[box]
    blocked = (vol > 0) & ~u
    blocked |= ndi.distance_transform_edt(~np.isin(vol, other), sampling=spacing) <= CL.WIDEN_MM
    blocked |= CL.excluded_spine(vol, index, spacing, outline.get("bone_mm", 0.0), outline.get("full_disc", False))
    blocked &= ~u
    smooth = ndi.gaussian_filter(case.ct.data[box].astype(np.float32), [CL.SMOOTH_MM / v for v in spacing])
    u, blocked = u.astype(np.float32), blocked.astype(np.float32)
    wanted, planes_kept = (three_places(record, s - zero) if sections else {}), {}
    for k, (plane, f) in enumerate(CL.planes(line)):
        ijk, shape = EM2.index_of(plane.reshape(-1, 3), aff).T, plane.shape[:2]
        read = lambda field, fill: ndi.map_coordinates(field, ijk, order=1, mode="constant", cval=fill).reshape(shape)  # noqa: E731, B023
        up = f * np.sign(((plane[-1, 0] - plane[0, 0]) * f[0] + (plane[0, -1] - plane[0, 0]) * f[1])[1])
        value = read(smooth, -1000.0)
        lumen = ndi.binary_opening((value >= record["strict_hu"]) & (value <= record.get("limit_hu", np.inf)) & (read(blocked, 1.0) < 0.5), CL.disc(CL.OPEN_MM))
        for name, region in (("mask", read(u, 0.0) >= 0.5), ("strict", lumen)):
            ys[name].append(edges(region, up))
        if k in wanted.values():
            each = [read((vol == c).astype(np.float32), 0.0) for c in codes]
            planes_kept[k] = {"plane": plane, "up": up, "mask": read(u, 0.0) >= 0.5, "labels": np.argmax(each, axis=0) + 1, "strict": piece(lumen), "above_threshold": lumen}
            planes_kept[k]["shown"] = within_reach(planes_kept[k]["strict"])
            if edges(planes_kept[k]["shown"], up) != edges(planes_kept[k]["strict"], up):
                raise ValueError("the drawn section does not have the measured width")
    for name in ys:          # the edges must give the widths that the study used
        width = np.array([np.nan if e is None else e[0] - e[1] - 0.25 for e in ys[name]])
        known = np.array([np.nan if v is None else v for v in record[f"{name}_front_mm"]], float)
        if not np.allclose(width, known, atol=0.011, equal_nan=True):
            raise ValueError(f"{name}: the drawn edges do not give the recorded widths")
        ys[name] = np.array([(np.nan, np.nan) if e is None else e for e in ys[name]])
    return {"hu": hu, "at": at, "t": t, "s": s - zero, "label": label, **ys, "record": record, "places": wanted, "planes": planes_kept, "front": fronts, "ct": case.ct}


def three_places(record, s):
    """The points of the path at which the vessel is shown across: before the junction, at its narrowest, and farther along."""
    where = CL.places(record, "front")
    mask = np.array([np.nan if v is None else v for v in record["mask_front_mm"]], float)
    far = np.flatnonzero(where["beyond"] & np.isfinite(mask))
    distal = far[np.argmin(np.abs(mask[far] - np.median(mask[far])) + 1e-6 * np.arange(len(far)))]
    return {"above": int(np.argmin(np.abs(s + 20.0))), "narrowest": where["narrowest"], "distal": int(distal)}


def anchor(region):
    """The point of the region at the center of a plane, or the nearest one within 3 mm: the rule of ct_lumen.widths."""
    centre = region.shape[0] // 2
    if region[centre, centre]:
        return centre, centre
    distance, where = ndi.distance_transform_edt(~region, sampling=EM2.PLANE_STEP_MM, return_indices=True)
    return (int(where[0][centre, centre]), int(where[1][centre, centre])) if region.any() and distance[centre, centre] <= 3.0 else None


def piece(region):
    """The connected piece of the region that is measured: the one that holds the point of `anchor`."""
    point = anchor(region)
    pieces = ndi.label(region)[0]
    return pieces == pieces[point] if point is not None else np.zeros_like(region)


def within_reach(region, across=5.0):
    """The region without the parts that a disc of this diameter (mm) cannot reach from its middle, for the drawing of a section.

    Tissue beside a vessel can be as bright as the vessel and join it by a narrow bridge. Within half the diameter of what the
    disc reaches, the region stays as it was measured. So does a region that is too thin for the disc."""
    core = piece(ndi.binary_opening(region, CL.disc(across / 2)))
    return region & (ndi.distance_transform_edt(~core, sampling=EM2.PLANE_STEP_MM) <= across / 2) if core.any() else region


def upright(q, front, ct, half=15.0, step=0.2):
    """A plane across the path turned so that the front of the body is up and the patient's right is on the left.

    Returns the CT, the label numbers inside the mask, the lumen on the CT, and the place of the line of each width (mm)."""
    plane, n = q["plane"], q["plane"].shape[0]
    centre = plane[n // 2, n // 2]
    e1, e2 = plane[-1, n // 2] - plane[0, n // 2], plane[n // 2, -1] - plane[n // 2, 0]
    e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
    side = np.cross(front, np.cross(e1, e2))
    side *= -np.sign(side[0]) if abs(side[0]) > 1e-6 else 1
    axis = np.arange(-half + step / 2, half, step)
    points = centre + axis[None, :, None] * side + axis[::-1][:, None, None] * front
    index = tuple(np.round((points - centre) @ e / EM2.PLANE_STEP_MM + n // 2).astype(int) for e in (e1, e2))
    inside = np.logical_and.reduce([(i >= 0) & (i < n) for i in index])
    pick = lambda a: np.where(inside, a[tuple(i.clip(0, n - 1) for i in index)], 0)  # noqa: E731
    line = {}
    for name in ("mask", "strict"):
        p = anchor(q[name])
        line[name] = None if p is None else float(((p[0] - n // 2) * e1 + (p[1] - n // 2) * e2) @ side * EM2.PLANE_STEP_MM)
    return {"hu": ct.at(points.reshape(-1, 3)).reshape(points.shape[:2]), "labels": pick(np.where(q["mask"], q["labels"], 0)), "lumen": pick(q["shown"]).astype(bool), "line": line, "half": half, "step": step}


def cylinder(line, shape, affine):
    out = np.zeros(shape, bool)
    index = np.round(EM2.index_of(line, affine)).astype(int)
    out[tuple(np.clip(index, 0, np.array(shape) - 1).T)] = True
    return out


def edges(region, up):
    """Front and back edge of the region along the line through the center of a plane, in mm from it: the rule of ct_lumen.widths."""
    labels, n = ndi.label(region)
    centre = region.shape[0] // 2
    if not n:
        return None
    point = (centre, centre)
    if not labels[point]:
        distance, where = ndi.distance_transform_edt(~region, sampling=EM2.PLANE_STEP_MM, return_indices=True)
        if distance[point] > 3.0:
            return None
        point = (where[0][point], where[1][point])
    region = labels == labels[point]
    shift = ((point[0] - centre) * up[0] + (point[1] - centre) * up[1]) * EM2.PLANE_STEP_MM
    ends = []
    for sign in (1, -1):
        k = 0
        while True:
            i, j = (int(round(point[a] + sign * k * 0.25 * up[a] / EM2.PLANE_STEP_MM)) for a in (0, 1))
            if not (0 <= i < region.shape[0] and 0 <= j < region.shape[1]):
                return None
            if not region[i, j]:
                break
            k += 1
        ends.append(shift + sign * k * 0.25)
    return ends


def load_places(path):
    return {k: pathlib.Path(v) for k, v in json.loads(pathlib.Path(path).read_text()).items()}
