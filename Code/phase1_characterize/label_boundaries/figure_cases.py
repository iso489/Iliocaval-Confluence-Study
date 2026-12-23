"""Figures 1 and 3: the way from the CT to the diameter, and the CT where the labels stop."""
from __future__ import annotations

import pathlib

import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import figure_pictures as FP
from figure_new import DARK, HALO, half_up
from figure_style import AORTA, ARTERY, GREY, INK, IVC, LEFT, PALE, RIGHT, Page, arrow, box, compass, key, rows, strip

EM2 = FP.EM2
VEINS = (("ivc", IVC), ("right", RIGHT), ("left", LEFT))
R_, UP = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])            # the picture runs from the patient's right to the left, and up


def meeting_point(masks, affine):
    """The middle between the nearest voxels of the vena cava and of the left iliac vein (the largest piece of each)."""
    spacing = EM2.GC.spacing_from_affine(affine)
    around = EM2.bbox(masks["ivc"] | masks["left"], spacing, 5.0)
    a, b = EM2.GC.dominant_components(masks["ivc"][around], masks["left"][around])
    pairs = EM2.GC.closest_pairs(a, b, spacing)
    return EM2.world(pairs["representative"].mean(axis=0), EM2.crop_affine(affine, around))[0]


def curved_plane(masks, affine, center, width, height, step=0.35):
    """The points of a coronal section that is bent to follow the middle of the veins from front to back.

    The depth at each place is the mean depth of the voxels of the veins around it, near voxels first."""
    points = EM2.world(np.argwhere(masks["ivc"] | masks["left"] | masks["right"]), affine)
    margin = 30
    low = np.array([center[0] - width / 2 - margin, center[2] - height / 2 - margin])
    size = int(width + 2 * margin) + 1, int(height + 2 * margin) + 1
    index = np.round(points[:, [0, 2]] - low).astype(int)
    ok = (index >= 0).all(1) & (index < size).all(1)
    count, total = np.zeros(size), np.zeros(size)
    np.add.at(count, tuple(index[ok].T), 1.0)
    np.add.at(total, tuple(index[ok].T), points[ok, 1])
    weight, value = np.zeros(size), np.zeros(size)
    for sigma, share in ((3.0, 1.0), (8.0, 1e-3), (20.0, 1e-6)):
        weight += share * ndi.gaussian_filter(count, sigma)
        value += share * ndi.gaussian_filter(total, sigma)
    depth = ndi.gaussian_filter(value / np.maximum(weight, 1e-12), 2.0)
    u, v = np.arange(-width / 2 + step / 2, width / 2, step), np.arange(-height / 2 + step / 2, height / 2, step)[::-1]
    uu, vv = np.meshgrid(u, v)
    x, z = center[0] - uu, center[2] + vv
    return np.stack([x, ndi.map_coordinates(depth, [x - low[0], z - low[1]], order=1, mode="nearest"), z], -1)


def read_ct(case, points, thick=0.0, across=(0, 1.0, 0)):
    layers = np.arange(-thick / 2, thick / 2 + 1e-9, 1.0) if thick else [0.0]
    hu = np.nanmean([case.ct.at((points + t * np.asarray(across)).reshape(-1, 3)).reshape(points.shape[:2]) for t in layers], axis=0)
    return np.nan_to_num(hu, nan=-1000.0)


def show(p, hu, x, y, w, masks=(), fill=0.16, level=70.0, window=350.0):
    a = p.picture(FP.gray(hu, level, window), x, y, w)
    for region, color, style in masks:
        if fill and style == "-":
            layer = np.zeros((*region.shape, 4))
            layer[region] = (*FP.to_rgb(color), fill)
            a.imshow(layer, interpolation="nearest", aspect="auto", zorder=2)
        FP.outline(a, region, color, lw=1.1 if style == "-" else 0.9, linestyles=style if style == "-" else (0, (1.6, 1.2)), zorder=3)
    a.set_xlim(-0.5, hu.shape[1] - 0.5)
    a.set_ylim(hu.shape[0] - 0.5, -0.5)
    return a


def scale_bar(a, shape, step, mm=10, left=False):
    x1, y = shape[1] * (0.05 if left else 0.95) + (mm / step if left else 0), shape[0] * 0.95
    a.plot([x1 - mm / step, x1], [y, y], color="white", lw=2, solid_capstyle="butt", path_effects=DARK, zorder=6)


ROWS = (("3a", "Apart on both grids,\nbright vein in the gap"), ("3b", "Apart on both grids,\nvein not opacified"), ("3c", "Joined by\nthe export"), ("3d", "Separated by\nthe export (2 of 1,873)"), ("3e", "Joined by edges\nor corners only"))


LINES = []                                             # the curves of Fig. 3f, for the source data


def attenuation_line(p, case, masks, affine, record, x, y, w, h, title, first, bone=False):
    """The CT along the straight line between the two labels, with the gap shaded."""
    points, s, free = FP.gap_line(masks, affine)
    a = p.ax(x, y, w, h)
    gap = s[free & (np.abs(s) < 9.0)]
    a.axvspan(gap.min(), gap.max(), color=PALE, lw=0, zorder=0)
    hu = FP.along(case, points)
    LINES.append(pd.DataFrame({"example": title, "position_mm": s, "attenuation_hu": hu, "in_the_gap": free & (np.abs(s) < 9.0), "veins_hu": record.vein_core_hu, "muscle_hu": record.muscle_hu}))
    for value, text in ((record.vein_core_hu, "veins"), (record.muscle_hu, "muscle")):
        up = value > hu[s < -7].mean()          # on the side of the dashed line that the curve leaves free
        a.axhline(value, color=GREY, lw=0.8, ls=(0, (3, 1.5)), zorder=1)
        a.text(-12.6, value + (4 if up else -4), text, ha="left", va="bottom" if up else "top", fontsize=6, color=GREY)
    if hu.max() > 235 or hu.min() < 0:
        raise ValueError("the line leaves the axes")
    a.plot(s, hu, color=INK, lw=1.3, zorder=3)
    a.text(gap.mean(), 236, "gap", ha="center", va="top", fontsize=6.2)
    if bone:
        k = int(hu.argmax())
        a.text(s[k] + 1.6, hu[k] - 4, "vertebra", ha="left", va="center", fontsize=6.0, color=GREY)
    a.text(-12.6, 4, "vena cava", ha="left", va="bottom", fontsize=6, color=IVC)
    a.text(12.6, 4, "left vein", ha="right", va="bottom", fontsize=6, color=LEFT)
    a.set_xlim(-13, 13)
    a.set_ylim(0, 240)
    a.set_xticks([-10, 0, 10], ["\u221210", "0", "10"])
    a.set_yticks([0, 100, 200])
    a.set_xlabel("Position on the line (mm)", labelpad=2)
    if first:
        a.set_ylabel("Attenuation (HU)", labelpad=2)
    p.text(x + w / 2, y - 0.14, title, ha="center", fontsize=6.5)


def figure_3(data, cases, out, rows_=ROWS):
    size, near, step, x0, w, pitch = 76.0, 38.0, 0.35, 1.2, 1.14, 1.185
    p = Page(0.36 + len(rows_) * pitch + 0.24 + 1.62)
    for k, text in enumerate(("CT alone, coronal", "Inference labels", "Native labels", "Axial, where the\nlabels should meet", "Native labels,\nvoxel by voxel")):
        p.text(x0 + k * pitch + w / 2, 0.29, text, ha="center", va="bottom", weight="bold", linespacing=1.1, fontsize=6.5)
    kept = {}
    for r, (name, text) in enumerate(rows_):
        y = 0.33 + r * pitch
        case = FP.Case(cases[name])
        grids = {g: case.labels(g) for g in ("inference", "native")}
        center = meeting_point(*grids["inference"])
        record = data.m[data.m.case.eq(case.folder.name)].iloc[0]
        kept[name] = case, grids, record
        for g in grids:
            FP.expect(f"{name}, {g}", FP.joined(*grids[g]), not record[f"{g}_disc"])
        p.letter("abcde"[r], 0.05, y)
        p.text(0.17, y + 0.005, text, fontsize=6.5, linespacing=1.2)
        gap = [record[f"{g}_bridging_gap_mm"] for g in ("inference", "native")]
        note = "\n".join(f"{g.capitalize()}: {'gap ' + half_up(v) + ' mm' if v > 0 else 'joined'}" for g, v in zip(("inference", "native"), gap))
        p.text(0.17, y + 0.45, f"{note}\nSlices {record.native_interval_mm:g} mm\nVein {record.vein_core_hu:.0f} HU", fontsize=6.0, color=GREY, linespacing=1.3)
        points = curved_plane(*grids["inference"], center, size, size, step)
        joint = None
        if name in ("3c", "3d", "3e"):          # through the place where the labels touch, on the grid on which they are joined
            where = ("left", ("ivc", "right")) if record.native_disc else ("ivc", ("left", "right"))          # the left label is the one that comes apart
            joint = FP.contact(*grids["inference" if record.native_disc else "native"], *where)
            if (FP.contact(*grids["native"], *where) is None) != bool(record.native_disc):
                raise ValueError("the picture does not show the change")
            q = np.linalg.norm(points[:, :, [0, 2]] - joint[[0, 2]], axis=2)
            points = points + np.array([0, joint[1] - points[np.unravel_index(q.argmin(), q.shape)][1], 0])
        FP.note(name, case, "coronal section that follows the veins, and an axial section", grid="inference and native", center=center, width_mm=size, window_hu=(70, 350), mean_over_mm=2, through=center if joint is None else joint)
        hu = read_ct(case, points, 2.0)
        a = show(p, hu, x0, y, w)
        c = hu.shape[1] / 2, hu.shape[0] / 2
        a.annotate("", (c[0] + 7, c[1] - 7), (c[0] + 36, c[1] - 36), arrowprops=dict(arrowstyle="-|>", color="white", lw=1, mutation_scale=7, shrinkA=0, shrinkB=0, path_effects=DARK), zorder=6)
        if r == 0:
            scale_bar(a, hu.shape, step)
        for k, grid in enumerate(("inference", "native")):
            masks, affine = grids[grid]
            show(p, hu, x0 + (k + 1) * pitch, y, w, [(FP.cut(masks[n], affine, points), color, "-") for n, color in VEINS])
        # the axial section
        small = 60.0
        u = np.arange(-small / 2 + step / 2, small / 2, step)
        uu, vv = np.meshgrid(u, -u)
        axial = np.stack([center[0] - uu, center[1] + vv, np.full(uu.shape, center[2])], -1)
        hu = read_ct(case, axial)
        a = show(p, hu, x0 + 3 * pitch, y, w, [(FP.cut(grids["native"][0][n], grids["native"][1], axial), color, "-") for n, color in VEINS])
        artery = FP.cut(grids["native"][0]["right_artery"] | grids["native"][0]["aorta"] | grids["native"][0]["left_artery"], grids["native"][1], axial)
        if artery.any():
            pieces, n = ndi.label(artery)
            for q in range(1, n + 1):
                if (pieces == q).sum() * step ** 2 > 25:
                    cy, cx = ndi.center_of_mass(pieces == q)
                    a.text(cx, cy, "A", ha="center", va="center", fontsize=6.5, weight="bold", color="white", path_effects=[pe.Stroke(linewidth=1.8, foreground="#10161B"), pe.Normal()], zorder=6)
        if r == 0:
            scale_bar(a, hu.shape, step)
        # the voxels of the native labels at the same place
        masks, affine = grids["native"]
        middle = center if joint is None else joint
        image = FP.voxels([(masks[n], color) for n, color in VEINS], affine, middle, near, near, turn=12.0, tilt=-8.0, pixels=900, line=1.4)
        a = p.picture(image, x0 + 4 * pitch, y, w, frame=True)
        FP.note(name, case, "faces of the voxels", grid="native", center=middle, width_mm=near, turn_deg=12, tilt_deg=-8)
        if r == 0:
            a.plot([0.95 * 900 - 10 * 900 / near, 0.95 * 900], [0.95 * 900] * 2, color=INK, lw=2, solid_capstyle="butt", path_effects=HALO, zorder=6)
    bottom = 0.33 + len(rows_) * pitch
    key(p, [("Inferior vena cava", "s", IVC, IVC), ("Right iliac vein", "s", RIGHT, RIGHT), ("Left iliac vein", "s", LEFT, LEFT)], x0 + 1.5, bottom + 0.06)
    # f, the CT on the line through the gaps of a and b
    y = bottom + 0.22
    p.letter("f", 0.05, y)
    for k, (name, title) in enumerate((("3a", "The gap in a"), ("3b", "The gap in b"))):
        case, grids, record = kept[name]
        attenuation_line(p, case, *grids["native"], record, 0.5 + k * 1.72, y + 0.2, 1.42, 1.02, title, k == 0, bone=name == "3b")
        FP.note("3f", case, "attenuation along the line between the nearest voxels of the two labels", grid="native", beyond_mm=12, mean_within_mm=1.5)
    # g, all gaps that could be judged
    p.letter("g", 3.95, y)
    d = data.panel("3g")
    a = p.ax(4.9, y + 0.2, 1.98, 1.02)
    names = ["In the gap", "10 mm beside it"]
    low, high = -100, 200
    for k, (name, color) in enumerate(zip(names, (LEFT, GREY))):
        strip(a, k, np.clip(d.loc[d.place.eq(name), "attenuation_pct"], low, high - 1e-6), color, low=low, high=high, step=20, height=0.8, top=40)
    for x, text in ((0, "muscle"), (100, "veins")):
        a.axvline(x, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
        a.text(x, -0.56, text, ha="center", va="bottom", fontsize=6.2)
    rows(a, [f"{n}\n({d.place.eq(n).sum():,})" for n in names], linespacing=1.1)
    a.spines["left"].set_visible(False)
    a.set_xlim(low, high)
    a.set_xticks([-100, 0, 100, 200], ["\u2264\u2212100", "0", "100", "\u2265200"])
    a.set_xlabel("Attenuation, % of the way from muscle to vein", labelpad=2)
    p.save(out, "Figure_3")
    pd.concat(LINES).to_csv(pathlib.Path(out) / "attenuation_line.csv", index=False, float_format="%.6g")


LABELED = [pe.Stroke(linewidth=2.0, foreground="#10161B"), pe.Normal()]
VESSELS_3D = [{"ivc": IVC, "right": RIGHT, "left": LEFT}, {"aorta": AORTA, "right_artery": ARTERY, "left_artery": ARTERY}]


def axial_view(p, case, masks, affine, center, x, y, w, size=64.0, step=0.25):
    """An axial section seen from below, with the edges of the labels."""
    u = np.arange(-size / 2 + step / 2, size / 2, step)
    uu, vv = np.meshgrid(u, -u)
    points = np.stack([center[0] - uu, center[1] + vv, np.full(uu.shape, center[2])], -1)
    a = p.picture(FP.gray(read_ct(case, points), 90, 350), x, y, w)
    for group in VESSELS_3D:
        for name, color in group.items():
            FP.outline(a, FP.cut(masks[name], affine, points), "#E0637A" if color == ARTERY else color, lw=1.2, zorder=3)
    scale_bar(a, uu.shape, step, left=True)
    a.set_xlim(-0.5, uu.shape[1] - 0.5)
    a.set_ylim(uu.shape[0] - 0.5, -0.5)
    return a, lambda place: ((center[0] - place[0] + size / 2) / step, (center[1] + size / 2 - place[1]) / step)


def figure_1(data, cases, out):
    p = Page(6.62)
    case = FP.Case(cases["1a"])
    grids = {g: case.labels(g) for g in ("inference", "native")}
    masks, affine = grids["native"]
    meet = meeting_point(*grids["inference"])
    gap = meeting_point(masks, affine)                                                    # panel a shows the native grid, so its levels are taken from it
    cross = FP.crossing(masks["right_artery"], masks["left"], affine)
    record = data.m[data.m.case.eq(case.folder.name)].iloc[0]
    FP.expect("1b, gap", FP.joined(*grids["inference"]), False)
    FP.expect("1b, narrow connection", FP.joined(*grids["native"]), True)
    FP.expect("1b, arteries", FP.joined(*grids["native"], "aorta", "left_artery", ("right_artery",)), True)
    # a, where the junction lies in the body
    p.letter("a", 0.05, 0.03)
    wide, tall, w = 128.0, 128.0, 2.3
    middle = np.array([meet[0] - 4.0, meet[1], meet[2] - 8.0])
    FP.note("1a", case, "smooth surfaces, for orientation", grid="native", center=middle, width_mm=wide, height_mm=tall, view="from the front, parallel", smoothing_voxels=0.8, bone_above_hu=190)
    a = p.picture(FP.anatomy(case, "native", middle, wide, tall, VESSELS_3D), 0.2, 0.2, w)
    scale = 1500 / wide
    spot = lambda q: ((middle[0] - q[0] + wide / 2) * scale, (middle[2] + tall / 2 - q[2]) * scale)  # noqa: E731
    p.text(0.2, 0.035, "The junction from the front, smoothed")
    box_ = dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85)
    native = nib.load(str(case.folder / "native_multilabel.nii.gz"))
    volume, codes = np.asanyarray(native.dataobj).astype(np.uint8), EM2.total_index(case.folder)
    muscle = float(np.median(case.ct.data[np.isin(volume, [codes["iliopsoas_left"], codes["iliopsoas_right"]])]))
    vein = float(np.median(case.ct.data[masks["left"]]))
    part = FP.veins_part(case.ct.data, masks["right"], masks["left"], masks["aorta"] | masks["right_artery"] | masks["left_artery"], affine, gap[2], (muscle + vein) / 2)
    FP.expect("1a, the veins part about 19 mm below the gap", 18 <= part < 20, True)           # the number of the legend
    FP.note("1a", case, "levels", gap_z=round(float(gap[2]), 2), artery_below_gap_mm=round(float(gap[2] - cross[2]), 1), veins_part_below_gap_mm=round(part, 1), lumen_above_hu=(muscle + vein) / 2)
    for z, text, x, ends in ((gap[2], "Gap between\nthe vein labels", 235, (425, 1010)), (cross[2], "Right artery\ncrosses left vein", 1272, (560, 1100)), (gap[2] - part, "Veins part\non the CT", 235, (380, 1010))):
        level = spot((0, 0, z))[1]
        a.plot(ends, [level, level], color="white", lw=1.9, zorder=6, solid_capstyle="butt")
        a.plot(ends, [level, level], color=INK, lw=0.9, ls=(0, (3, 1.6)), zorder=7)
        a.text(x, level, text, ha="center", va="center", fontsize=6.5, linespacing=1.1, bbox=box_, zorder=8)
    bar = 20 * scale
    a.plot([1450 - bar, 1450], [1450, 1450], color=INK, lw=2, solid_capstyle="butt")
    compass(p, -0.02, 1.95)
    end = EM2.world(np.argwhere(masks["ivc"]), affine)
    ivc_end = end[np.abs(end[:, 2] - gap[2]) < abs(affine[2, 2]) / 2 + 1e-6].mean(0)          # the middle of the label of the IVC in the section
    for k, (q, title) in enumerate(((gap, "Axial CT, gap between the vein labels"), (cross, f"Axial CT, artery crossing, {gap[2] - cross[2]:.0f} mm lower"))):
        x = 2.68 + k * 2.21
        p.text(x, 0.035, title, fontsize=6.5)
        FP.note("1a", case, "axial section", grid="native", center=(cross[0] + 4, q[1] - 4, q[2]), width_mm=64, window_hu=(90, 350))
        b, at = axial_view(p, case, masks, affine, (cross[0] + 4, q[1] - 4, q[2]), x, 0.2, 2.14)
        names = (("vein without\na label", (ivc_end[0] - 4, ivc_end[1] - 9), (0.74, 0.20)), ("IVC label", ivc_end[:2], (0.16, 0.86))) if k == 0 else (("artery", (cross[0] + 2, cross[1] + 7), (0.36, 0.84)), ("left iliac\nvein", (cross[0] - 6, cross[1] - 7), (0.74, 0.20)))
        for text, place, frame in names:
            b.annotate(text, at(place), frame, textcoords="axes fraction", xycoords="data", color="white", fontsize=6.5, ha="center", va="center", linespacing=1.05, path_effects=LABELED, zorder=7,
                       arrowprops=dict(arrowstyle="-", color="white", lw=0.8, shrinkA=1, shrinkB=0, path_effects=DARK))
    key(p, [("Inferior vena cava (IVC)", "s", IVC, IVC), ("Right iliac vein", "s", RIGHT, RIGHT), ("Left iliac vein", "s", LEFT, LEFT), ("Aorta", "s", AORTA, AORTA), ("Common iliac arteries", "s", ARTERY, ARTERY)], 0.2, 0.2 + w + 0.12)
    # b, the same examination from the CT to the diameter
    y = 2.82
    p.letter("b", 0.05, y)
    width, height, w = 78.0, 78.0, 1.12
    xs = [0.2 + k * 1.41 for k in range(5)]
    points, _ = FP.section(case, meet, R_, UP, width, height, step=0.25)
    index = EM2.index_of(points.reshape(-1, 3), case.ct.affine).T
    hu = ndi.map_coordinates(case.ct.data, index, order=0, mode="constant", cval=-1000).reshape(points.shape[:2])
    a = p.picture(FP.gray(hu, 70, 350), xs[0], y + 0.2, w)
    scale_bar(a, points.shape[:2], 0.25)
    FP.note("1b", case, "coronal section, nearest voxel", grid="CT", center=meet, width_mm=width, window_hu=(70, 350))
    for x, name, colors in ((xs[1], "inference", VEINS), (xs[2], "native", VEINS), (xs[3], "native", (("aorta", AORTA), ("right_artery", ARTERY), ("left_artery", ARTERY)))):
        m, aff = grids[name]
        center = meet if colors is VEINS else FP.caudal_end(m["aorta"], aff) + np.array([0, 0, -9.0])
        p.picture(FP.voxels([(m[n], c) for n, c in colors], aff, center, width, height, turn=12.0, tilt=-8.0, pixels=1000, line=1.5), x, y + 0.2, w)
        FP.note("1b", case, "faces of the voxels", grid=name, labels=[n for n, _ in colors], center=center, width_mm=width, turn_deg=12, tilt_deg=-8)
    a = p.ax(xs[4] + 0.27, y + 0.2, w - 0.2, w - 0.27)
    measured, _ = EM2.measure_grid(volume, codes, np.asarray(native.affine, float), case.ct, "native")
    profile = measured["centerline"]["profile"]
    s, d, label = (np.asarray(profile[k], float) for k in ("s_mm", "d_mm", "label"))
    zero = FP.MA.end_of_trunk(s, label)
    r = FP.CL.vessel(volume, codes, case.ct.data, np.asarray(native.affine, float), "artery", muscle)
    sa, la, da = np.asarray(r["s_mm"], float), np.asarray(r["label"]), np.array([np.nan if v is None else v for v in r["d_mm"]], float)
    a.plot(sa - FP.MA.end_of_trunk(sa, la), da, color=ARTERY, lw=1.0, ls=(0, (3, 1.2)), zorder=2)
    for code, color in ((1, IVC), (3, RIGHT), (2, LEFT)):
        v = np.where(label == code, d, np.nan)
        after = np.flatnonzero((label[:-1] == code) & (label[1:] != code)) + 1
        v[after] = d[after]
        a.plot(s - zero, v, color=color, lw=1.5, zorder=3)
    near = np.abs(s - zero) < 30
    k = np.flatnonzero(near)[np.argmin(np.abs(d[near] - record.native_minimum_d_mm))]
    a.plot([s[k] - zero], [d[k]], "o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=5)
    a.plot([12, 62], [record.native_reference_d_mm] * 2, color=INK, lw=0.7, ls=(0, (1.5, 1.5)), zorder=4)
    a.text(38, record.native_reference_d_mm + 1.6, "distal", ha="center", va="bottom", fontsize=6)
    a.text(s[k] - zero + 5, d[k] - 0.4, "smallest", va="center", fontsize=6)
    a.text(63, 13.2, "artery", ha="right", va="center", fontsize=6, color=ARTERY)
    a.set_xlim(-32, 65)
    a.set_ylim(0, 30)
    a.set_yticks([0, 10, 20, 30])
    a.set_xticks([0, 50])
    a.set_xlabel("Path (mm)", labelpad=1, fontsize=6.5)
    a.set_ylabel("Diameter (mm)", labelpad=1, fontsize=6.5)
    share = 100 * (1 - record.native_minimum_d_mm / record.native_reference_d_mm)
    titles = ("CT", "Labels as predicted", "Labels on the CT grid", "Arteries, CT grid", "Diameter")
    under = (("Input", f"voxels {abs(case.ct.affine[0, 0]):.2f} × {abs(case.ct.affine[0, 0]):.2f} × {record.native_interval_mm:g} mm"), ("Gap", f"{half_up(record.inference_bridging_gap_mm)} mm wide, inference grid"),
             ("Narrow connection", "native grid, what users receive"), ("Full width", "same examination"), ("Apparent stenosis", f"narrowing {share:.0f}%"))
    for x, title, (bold, text) in zip(xs, titles, under):
        p.text(x + w / 2, y + 0.035, title, ha="center")
        p.text(x + w / 2, y + 0.2 + w + 0.04, bold, ha="center", fontsize=6.5, weight="bold")
        p.text(x + w / 2, y + 0.2 + w + 0.16, text, ha="center", fontsize=6.0, color=GREY)
    lines = p.blank(0, y, 7.08, 1.4)
    for x in xs[:2]:
        arrow(lines, (x + w + 0.05, 0.2 + w / 2), (x + 1.41 - 0.05, 0.2 + w / 2))
    # c, the cohorts
    y = 4.62
    p.letter("c", 0.05, y)
    a = p.blank(0.22, y, 4.4, 2.1)
    bw, tops = 1.12, (0.0, 1.62, 3.24)
    flow = (("AMOS", 500, 493, "Excluded, 7"), ("SAROS", 900, 392, "Excluded, 508"), ("autoPET", 1014, 1014, None))
    for x, (name, n, kept, excluded) in zip(tops, flow):
        box(a, x, 0.02, bw, 0.22, f"{name}, {n:,} CTs")
        arrow(a, (x + bw / 2, 0.24), (x + bw / 2, 0.62))
        if excluded:
            arrow(a, (x + bw / 2, 0.43), (x + bw / 2 + 0.14, 0.43))
            box(a, x + bw / 2 + 0.14, 0.34, 0.76, 0.18, excluded, grey=True, size=6)
        box(a, x, 0.62, bw, 0.22, f"Processed, {kept:,}")
        a.plot([x + bw / 2] * 2, [0.84, 0.93], color=INK, lw=0.6)
    a.plot([tops[0] + bw / 2, tops[2] + bw / 2], [0.93, 0.93], color=INK, lw=0.6)
    mid = tops[1] + bw / 2
    arrow(a, (mid, 0.93), (mid, 1.04))
    box(a, mid - 0.85, 1.04, 1.7, 0.22, f"{len(data.all):,} examinations on both grids")
    arrow(a, (mid, 1.26), (mid, 1.48))
    arrow(a, (mid + 0.85, 1.15), (mid + 1.0, 1.15))
    box(a, mid + 1.0, 1.05, 1.18, 0.2, f"Left iliac label absent, {len(data.all) - len(data.m)}", grey=True, size=6)
    box(a, mid - 0.85, 1.48, 1.7, 0.22, f"{len(data.m):,} with both labels", bold=True)
    m = data.m
    parts = (f"Adequately opacified, {(m.vein_core_hu >= 100).sum():,}", f"Slices of 1.5 mm or less, {(m.native_interval_mm <= 1.501).sum():,}", "Repeated scans, 195")
    a.text(mid, 1.79, "Subsets: " + ".  ".join(parts), ha="center", va="top", fontsize=6.2, color=GREY)
    # d, the released annotations
    p.letter("d", 4.85, y)
    a = p.blank(5.0, y, 2.08, 2.1)
    box(a, 0.2, 0.02, 1.68, 0.22, "TotalSegmentator data, 1,228 CTs")
    arrow(a, (1.04, 0.24), (1.04, 0.62))
    arrow(a, (1.04, 0.43), (1.14, 0.43))
    box(a, 1.14, 0.34, 0.9, 0.18, "Vein absent, 628", grey=True, size=6)
    box(a, 0.2, 0.62, 1.68, 0.22, "Both veins annotated, 600")
    a.plot([1.04] * 2, [0.84, 0.93], color=INK, lw=0.6)
    a.plot([0.46, 1.6], [0.93, 0.93], color=INK, lw=0.6)
    for x, text in ((0.0, "Prediction\ncompared, 591"), (1.14, "All iliac junctions\njoined, 229")):
        arrow(a, (x + 0.46, 0.93), (x + 0.46, 1.04))
        box(a, x, 1.04, 0.92, 0.32, text)
    arrow(a, (1.6, 1.36), (1.6, 1.48))
    box(a, 0.66, 1.48, 1.4, 0.44, "Training experiment\n179 for training, 50 held out,\n300 CTs of the cohorts", size=6)
    p.save(out, "Figure_1")
