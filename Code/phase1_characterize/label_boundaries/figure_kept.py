"""Figures 2 and 7: three-dimensional renderings, read from image files, with the charts beside them."""
from __future__ import annotations

import pathlib

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

import figure_data as FD
import figure_pictures as FP
from figure_cases import meeting_point
from figure_style import ARTERY, CLASS, GREY, INK, IVC, LEFT, LINE, PALE, RIGHT, UNREACHED, Page, compass, interval, key, rows, strip

# the parts of the image files that are shown (image, left, top, right, bottom)
CROPS = {"direct": (2, 80, 177, 1880, 2424), "mediated": (2, 2059, 177, 3859, 2424), "apart": (2, 4106, 177, 5905, 2424), "path": (3, 1790, 282, 3812, 2062),
         "corner_1": (3, 470, 2745, 2540, 4800), "corner_2": (3, 3488, 2745, 5558, 4800),
         **{f"offset_{k}": (4, x, 60, x + 1024, 1394) for k, x in enumerate((560, 1702, 2773, 3845, 4916))},
         "inference": (5, 594, 0, 1735, 1388), "native": (5, 1840, 0, 2967, 1388), "pair": (5, 3560, 94, 5955, 1290)}


def crops(folder):
    images, out = {}, {}
    for name, (k, *box) in CROPS.items():
        if k not in images:
            images[k] = Image.open(pathlib.Path(folder) / f"image{k}.png").convert("RGB")
        out[name] = np.asarray(images[k].crop(box))
    return out


TOUCH = "#B0124F"
CONTACT_COLOR = ("#305468", "#7FA0AE", "#C4622D", "#D7DEE2")


def cube(a, at, s, x, y, color):
    """One voxel in oblique projection: its front, its top and its right side. `at`: column, row and depth."""
    flat = lambda p: (x + s * (p[0] + 0.42 * p[2]), y - s * (p[1] + 0.34 * p[2]))  # noqa: E731
    c, r, d = at
    for face, shade in ((((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), 0.45), (((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)), 0.25), (((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)), 0.65)):
        points = [flat((c + p, r + q, d + z)) for p, q, z in face]
        a.add_patch(Polygon(points, fc="white", ec="none", zorder=3 - d))
        a.add_patch(Polygon(points, fc=(*to_rgb(color), shade), ec=color, lw=0.6, zorder=3 - d, joinstyle="round"))
    return flat


def neighbors(p, x, y):
    """The three ways in which two voxels are counted as joined."""
    a = p.blank(x, y, 2.5, 0.98)
    s = 0.24
    for k, (name, first, shared) in enumerate((("face", (0, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))), ("edge", (0, 1, 0), ((1, 1, 0), (1, 1, 1))), ("corner", (0, 1, 1), ((1, 1, 1),)))):
        x0 = 0.12 + 0.82 * k
        for at, color in sorted(((first, IVC), ((1, 0, 0), RIGHT)), key=lambda q: -q[0][2]):
            flat = cube(a, at, s, x0, 0.72, color)
        points = np.array([flat(q) for q in shared])
        if len(points) == 4:
            a.add_patch(Polygon(points, fc=TOUCH, ec=TOUCH, lw=0.8, alpha=0.8, zorder=6))
        elif len(points) == 2:
            a.plot(*points.T, color=TOUCH, lw=2.0, zorder=6, solid_capstyle="round")
        else:
            a.plot(*points.T, "o", color=TOUCH, ms=4, zorder=6)
        a.text(x0 + s, 0.86, name, ha="center", va="center", fontsize=6.5)


def figure_2(data, kept, cases, out):
    p = Page(8.12)
    w, wide, tall, near, high = 2.24, 176.0, 116.0, 54.0, 35.0
    colors = (("ivc", IVC), ("right", RIGHT), ("left", LEFT))
    for k, (name, text) in enumerate((("2a", "Direct"), ("2b", "Right-iliac-mediated"), ("2c", "Disconnected"))):
        x = 0.05 + k * 2.365
        p.letter("abc"[k], x, 0.03)
        p.text(x + 0.17, 0.035, text)
        case = FP.Case(cases[name])
        masks, affine = FP.around_the_end(*case.labels("masks"))
        joint = meeting_point(masks, affine)
        FP.expect(f"{name}, direct", FP.joined(masks, affine, through=()), name == "2a")
        FP.expect(f"{name}, any path", FP.joined(masks, affine), name != "2c")
        behind = np.array([joint[0] - 6.0, joint[1] - 26.0, joint[2] - 6.0])          # a coronal section behind the veins
        points, hu = FP.section(case, behind, [-1, 0, 0], [0, 0, 1], wide, tall, step=0.4)
        a = p.picture(FP.gray(hu, 60, 400), x, 0.2, w)
        rows_, columns = hu.shape
        over = FP.voxels([(masks[n], c) for n, c in colors], affine, np.array([behind[0], joint[1], behind[2]]), wide, tall, pixels=1500, line=1.0, clear=True)
        a.imshow(over, extent=(-0.5, columns - 0.5, rows_ - 0.5, -0.5), aspect="auto", interpolation="antialiased", zorder=3)
        left, top = (behind[0] - joint[0] - near / 2 + wide / 2) / 0.4, (behind[2] - joint[2] - high / 2 + tall / 2) / 0.4
        a.add_patch(Rectangle((left, top), near / 0.4, high / 0.4, fc="none", ec="white", lw=1.0, zorder=5))
        a.plot([0.96 * columns - 20 / 0.4, 0.96 * columns], [0.95 * rows_] * 2, color="white", lw=2, solid_capstyle="butt", zorder=6)
        a.set_xlim(-0.5, columns - 0.5)
        a.set_ylim(rows_ - 0.5, -0.5)
        y = 0.2 + w * tall / wide + 0.05
        b = p.picture(FP.voxels([(masks[n], c) for n, c in colors], affine, joint, near, high, turn=12.0, tilt=-8.0, pixels=1500), x, y, w, frame=True)
        one = 1500 / near
        b.plot([1440 - 10 * one, 1440], [0.95 * 1500 * high / near] * 2, color=INK, lw=2, solid_capstyle="butt", path_effects=[pe.Stroke(linewidth=4, foreground="white"), pe.Normal()])
        for kind, where, width, turn in (("faces of the voxels before a coronal section", behind, wide, 0), ("faces of the voxels", joint, near, 12)):
            FP.note(name, case, kind, grid="native", center=where, width_mm=width, turn_deg=turn, tilt_deg=-8 if turn else 0, window_hu=(60, 400))
    y += w * high / near
    key(p, [("Inferior vena cava", "s", IVC, IVC), ("Right iliac vein", "s", RIGHT, RIGHT), ("Left iliac vein", "s", LEFT, LEFT)], 0.05, y + 0.11)
    # d, the path through voxels, its two corner contacts, and what counts as joined
    y += 0.32
    p.letter("d", 0.05, y)
    p.text(0.22, y + 0.005, "The connection in b, voxel by voxel")
    h = 1.6 * kept["path"].shape[0] / kept["path"].shape[1]
    p.picture(kept["path"], 0.1, y + 0.2, 1.6)
    s = 0.56
    for k, text in enumerate(("Vena cava,\nright vein", "Right vein,\nleft vein")):
        a = p.picture(kept[f"corner_{k + 1}"], 1.8, y + 0.2 + k * 0.82, s)
        a.plot([0.5], [0.5], "o", color=TOUCH, ms=4, transform=a.transAxes, zorder=6)          # the shared corner lies in the middle of the picture
        p.text(1.8 + s / 2, y + 0.21 + s + k * 0.82, text, ha="center", fontsize=6.0, linespacing=1.1)
    p.text(0.22, y + 0.37 + h, "Two voxels are joined when they share any of these", fontsize=6.5)
    neighbors(p, 0.05, y + 0.44 + h)
    # e, the classes in each cohort on both grids
    p.letter("e", 2.72, y)
    d = data.panel("2e").set_index(["Cohort", "Grid"])
    key(p, [(n, "s", c, c) for n, c in CLASS.items()], 3.86, y + 0.06)
    a = p.ax(3.86, y + 0.2, 3.14, 2.1)
    ticks, names = [], []
    for v, cohort in zip((0, 1, 2, 3.25), ("AMOS", "SAROS", "autoPET", "All")):
        for dy, grid in ((-0.2, "inference"), (0.2, "native")):
            left = 0
            for name, color in CLASS.items():
                pct = d.loc[(cohort, grid), f"{name}, %"]
                a.barh(v + dy, pct, 0.36, left, color=color, ec="white", lw=0.8)
                a.text(left + pct / 2, v + dy, f"{pct:.1f}", ha="center", va="center_baseline", fontsize=6.0, color="white" if name == "Direct" else INK)
                left += pct
            ticks.append(v + dy)
            names.append(grid.capitalize())
        a.text(-0.335, v, f"{cohort}\n({int(d.loc[(cohort, 'native'), 'Examinations']):,})", transform=a.get_yaxis_transform(), va="center", fontsize=6.5, linespacing=1.15)
    a.axhline(2.62, color=LINE, lw=0.6)
    a.set_yticks(ticks, names, fontsize=6)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(3.68, -0.45)
    a.set_xlim(0, 100)
    a.set_xlabel("Examinations (%)", labelpad=2)
    # f, the size of the gap
    y += 2.92
    low, tall = y + 0.36, 1.02
    p.letter("f", 0.05, y)
    p.text(0.22, y + 0.005, "Gap between the trunks")
    a = p.ax(0.52, low, 1.6, tall)
    d = data.panel("2f")
    n = d.groupby("grid").gap_mm.agg(["size", "median"])
    for grid, color, face in (("inference", GREY, "white"), ("native", INK, INK)):
        v = np.sort(d.loc[d.grid.eq(grid), "gap_mm"].to_numpy())
        share = 100 * np.arange(1, len(v) + 1) / len(v)
        a.step(np.r_[0, v], np.r_[0, share], where="post", color=color, lw=1.2, ls="-" if grid == "native" else (0, (4, 1.5)))
        a.plot([np.median(v)], [50], marker="o", ms=4.5, mfc=face, mec=INK, mew=0.9, zorder=5)
    for yy, grid, face, ls, c in ((36, "inference", "white", (0, (4, 1.5)), GREY), (14, "native", INK, "-", INK)):
        a.plot([9, 13], [yy, yy], color=c, lw=1.2, ls=ls)
        a.plot([11], [yy], marker="o", ms=4.5, mfc=face, mec=INK, mew=0.9)
        a.text(14, yy, f"{grid.capitalize()}, {n.loc[grid, 'median']:.1f} mm", fontsize=6.0, va="center")
    a.set_xlim(0, 30)
    a.set_ylim(0, 100)
    a.set_xticks([0, 10, 20, 30])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Bridging gap (mm)", labelpad=2)
    a.set_ylabel("Disconnected (%)", labelpad=1)
    # g, by which contact the labels are joined
    p.letter("g", 2.36, y)
    p.text(2.53, y + 0.005, "Joined by")
    d = data.panel("2g")
    colors_ = dict(zip(FD.CONTACTS, CONTACT_COLOR))
    key(p, [(text, "s", c, c) for text, c in zip(("faces", "edges", "corners", "not joined"), CONTACT_COLOR)], 2.53, y + 0.21, gap=0.07, size=6.0)
    a = p.ax(3.12, low, 1.5, tall)
    names = []
    for k, (vessel, grid) in enumerate((v, g) for v in (FD.VESSELS[0], FD.VESSELS[3]) for g in ("inference", "native")):
        q, left, at = d[d.vessel.eq(vessel) & d.grid.eq(grid)].set_index("joined_by").pct, 0.0, k + (0.35 if k > 1 else 0)
        for text, c in colors_.items():
            a.barh(at, q[text], 0.74, left, color=c, ec="white", lw=0.5)
            if q[text] > 9:
                a.text(left + q[text] / 2, at, f"{q[text]:.0f}", ha="center", va="center_baseline", fontsize=6.0, color="white" if text == FD.CONTACTS[0] else INK)
            left += q[text]
        names.append((at, grid.capitalize()))
    a.set_yticks(*zip(*names), fontsize=6.0)
    a.tick_params(axis="y", length=0)
    for at, text in ((0.5, "Vein"), (2.85, "Artery")):
        a.text(-0.37, at, text, transform=a.get_yaxis_transform(), rotation=90, ha="center", va="center", fontsize=6.5)
    a.set_ylim(3.85, -0.5)
    a.set_xlim(0, 100)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("Examinations (%)", labelpad=2)
    # h, the largest ball that passes where they are joined
    p.letter("h", 4.82, y)
    p.text(4.99, y + 0.005, "Largest ball that passes, joined labels")
    a = p.ax(5.3, low, 1.7, tall)
    d = data.panel("2h")
    for vessel, color in ((FD.VESSELS[0], LEFT), (FD.VESSELS[3], ARTERY)):
        for grid, ls in (("inference", (0, (3, 1.3))), ("native", "-")):
            v = np.sort(d.loc[d.vessel.eq(vessel) & d.grid.eq(grid), "ball_mm"].to_numpy())
            a.step(np.r_[0, v], np.r_[0, 100 * np.arange(1, len(v) + 1) / len(v)], where="post", color=color, lw=1.2, ls=ls)
    a.axvline(5, color=INK, lw=0.6, ls=(0, (1.5, 1.5)), zorder=0)
    a.text(1.0, 104, "vein", ha="left", va="bottom", fontsize=6.2, color=LEFT)
    a.text(12.5, 78, "artery", ha="left", va="center", fontsize=6.2, color=ARTERY)
    for yy, text, ls in ((36, "inference", (0, (3, 1.3))), (20, "native", "-")):
        a.plot([10.6, 12.6], [yy, yy], color=INK, lw=1.2, ls=ls)
        a.text(13.0, yy, text, va="center", fontsize=6.0)
    a.set_xlim(0, 18)
    a.set_ylim(0, 102)
    a.set_xticks([0, 5, 10, 15])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Diameter of the ball (mm)", labelpad=2)
    a.set_ylabel("Examinations (%)", labelpad=1)
    p.save(out, "Figure_2")


INTERVALS = (("1.5 mm or less", "≤1.5 mm"), ("more than 1.5 to 3 mm", ">1.5 to 3 mm"), ("more than 3 mm", ">3 mm"))


def matrix(p, data, x, y):
    t = data.panel("7c").set_index("Class").to_numpy()
    names, c = list(CLASS), (0.64, 0.42)
    a = p.blank(x, y, 3.45, 2.3)
    left, top = 1.02, 0.62
    a.text(left + 1.5 * c[0], 0.06, "Native grid", ha="center", va="center", weight="bold")
    a.text(0.05, top + 1.5 * c[1], "1.5-mm inference grid", rotation=90, ha="center", va="center", weight="bold")
    for k, name in enumerate(names):
        short = name.replace("iliac-mediated", "iliac-\nmediated")
        a.text(left + (k + 0.5) * c[0], top - 0.2, short, ha="center", va="bottom", fontsize=6.5, linespacing=1.05)
        a.add_patch(Rectangle((left + (k + 0.5) * c[0] - 0.045, top - 0.14), 0.09, 0.09, fc=CLASS[name], ec=GREY, lw=0.4))
        a.text(left - 0.17, top + (k + 0.5) * c[1], short, ha="right", va="center", fontsize=6.5, linespacing=1.05)
        a.add_patch(Rectangle((left - 0.13, top + (k + 0.5) * c[1] - 0.045), 0.09, 0.09, fc=CLASS[name], ec=GREY, lw=0.4))
        a.text(left + 3 * c[0] + 0.05, top + (k + 0.5) * c[1], f"{t[k].sum():,}", va="center", fontsize=6.5, color=GREY)
        a.text(left + (k + 0.5) * c[0], top + 3 * c[1] + 0.09, f"{t[:, k].sum():,}", ha="center", va="center", fontsize=6.5, color=GREY)
        for j in range(3):
            changed = (k == 2) != (j == 2)
            a.add_patch(Rectangle((left + j * c[0], top + k * c[1]), *c, fc=PALE if j == k else "white", ec=LINE, lw=0.6, zorder=1))
            a.text(left + (j + 0.5) * c[0], top + (k + 0.40) * c[1], f"{t[k, j]:,}", ha="center", va="center", weight="bold" if changed and t[k, j] else "normal", zorder=3)
            a.text(left + (j + 0.5) * c[0], top + (k + 0.75) * c[1], f"{100 * t[k, j] / t[k].sum():.{0 if t[k, j] in (0, t[k].sum()) else 1}f}%", ha="center", va="center", fontsize=5.8, color=GREY, zorder=3)
    for xy, w, h in (((left, top + 2 * c[1]), 2 * c[0], c[1]), ((left + 2 * c[0], top), c[0], 2 * c[1])):
        a.add_patch(Rectangle(xy, w, h, fc="none", ec=INK, lw=1.1, zorder=4))
    joined, separated = t[2, :2].sum(), t[:2, 2].sum()
    yy, xx = top + 3 * c[1] + 0.2, left + 3 * c[0] + 0.36
    a.plot([left, left, left + 2 * c[0], left + 2 * c[0]], [yy, yy + 0.06, yy + 0.06, yy], color=INK, lw=0.8)
    a.text(left + c[0], yy + 0.14, f"{joined} joined by the export", ha="center", va="center", weight="bold")
    a.plot([xx, xx + 0.05, xx + 0.05, xx], [top, top, top + 2 * c[1], top + 2 * c[1]], color=INK, lw=0.8)
    a.text(xx + 0.13, top + c[1], f"{separated} separated", rotation=90, ha="center", va="center", weight="bold")


def figure_7(data, kept, cases, out):
    p = Page(8.25)
    # a and b, one examination before and after the export
    p.letter("a", 0.05, 0.03)
    h = 1.28 * kept["inference"].shape[0] / kept["inference"].shape[1]
    for x, name, text in ((0.55, "inference", "1.5-mm inference grid"), (1.95, "native", "Native grid")):
        p.text(x + 0.64, 0.035, text, ha="center")
        p.picture(kept[name], x, 0.18, 1.28, h)
    compass(p, 0.05, 1.05)
    p.letter("b", 3.62, 0.03)
    w = 2.95
    p.text(3.95 + w * 0.19, 0.035, "1.5-mm inference grid", ha="center")
    p.text(3.95 + w * 0.81, 0.035, "Native grid", ha="center")
    h = w * kept["pair"].shape[0] / kept["pair"].shape[1]
    a = p.picture(kept["pair"], 3.95, 0.18, w, h)
    a.add_patch(Rectangle((6, 569), 1175, 44, fc=(*to_rgb(TOUCH), 0.12), ec=TOUCH, lw=1.0, zorder=4))          # the plane of the tip of the vena cava
    p.text(3.95, 0.2 + h, "// inference plane that is not copied. The boxed plane holds the tip of the vena cava", fontsize=6.0)
    compass(p, 3.44, 1.05, side="A")
    key(p, [("Inferior vena cava", "s", IVC, IVC), ("Right iliac vein", "s", RIGHT, RIGHT), ("Left iliac vein", "s", LEFT, LEFT), ("Iliac veins, not joined to the vena cava", "s", UNREACHED, UNREACHED)], 0.05, 1.92)
    # c, the counts, and d, the change by slice interval
    y = 2.12
    p.letter("c", 0.05, y)
    matrix(p, data, 0.05, y)
    p.letter("d", 3.62, y)
    d = data.panel("7d")
    a = p.ax(4.72, y + 0.24, 1.85, 1.72)
    key(p, [("Inference grid", "o", INK, "white"), ("Native grid", "o", INK, INK)], 4.72, y + 0.08)
    v, ticks, names = 0, [], []
    for cohort in ("AMOS", "SAROS", "autoPET"):
        a.text(-0.57, v, cohort, transform=a.get_yaxis_transform(), weight="bold", va="center")
        v += 1
        for label, short in INTERVALS:
            r = d[d.Cohort.eq(cohort) & d["Native slice interval"].eq(label)]
            if not len(r):
                continue
            r = r.iloc[0]
            ends = [r[f"Disconnected on the {g} grid, %"] for g in ("inference", "native")]
            a.plot(ends, [v - 0.18, v + 0.18], color=LINE, lw=1.3, zorder=1, solid_capstyle="round")
            for g, dy, filled in (("inference", -0.18, False), ("native", 0.18, True)):
                interval(a, v + dy, r[f"Disconnected on the {g} grid, %"], r[f"95% CI on the {g} grid, lower"], r[f"95% CI on the {g} grid, upper"], INK, "o", filled)
            a.text(1.14, v, f"{int(r.Examinations):,}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=GREY)
            ticks.append(v)
            names.append(short)
            v += 1
        v += 0.25
    a.text(1.14, -0.1, "n", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=GREY)
    a.set_ylim(v - 0.5, -0.6)
    a.set_yticks(ticks, names)
    a.tick_params(axis="y", length=0, pad=2)
    for t in a.get_yticklabels():
        t.set_ha("left")
        t.set_x(-0.5)
    a.spines["left"].set_visible(False)
    a.set_xlim(28, 100)
    a.set_xlabel("Disconnected (%)", labelpad=2)
    # e, one mask at coarser planes
    y = 4.55
    p.letter("e", 0.05, y)
    w = 1.19
    h = w * kept["offset_0"].shape[0] / kept["offset_0"].shape[1]
    for k, text in enumerate(("Native planes, 0.7 mm", "Every 5 mm, from 0 mm", "From 1.25 mm", "From 2.5 mm", "From 3.75 mm")):
        p.text(0.62 + k * 1.3 + w / 2, y + 0.005, text, ha="center", fontsize=6.5)
        state = ("Not joined", "Joined")[k in (1, 3, 4)]
        p.text(0.62 + k * 1.3 + w / 2, y + 0.155 + h, state, ha="center", fontsize=6.5, weight="bold")
        p.picture(kept[f"offset_{k}"], 0.62 + k * 1.3, y + 0.14, w, h)
    compass(p, 0.08, y + 1.05)
    # f, the rate at coarser planes, g, what decides whether a start joins a gap, and h, the narrowing by kind of connection
    y = 6.44
    p.letter("f", 0.05, y)
    a = p.ax(0.5, y + 0.34, 1.75, 1.0)
    d = data.panel("7f")
    p.text(0.22, y + 0.005, "Planes further apart")
    key(p, [("Any contact", "o", INK, INK), ("Faces only", "s", GREY, "white")], 0.5, y + 0.23)
    for rule, color, marker, face, dx in (("(26-", INK, "o", INK, 0), ("(6-", GREY, "s", "white", 0.05)):
        r = d[d.Neighbors.str.contains(rule, regex=False)]
        x = np.array([1.5 if "native" in str(v) else float(v) for v in r["Slice interval, mm"]]) + dx
        pct, native = r["Disconnected, %"].to_numpy(), r["Disconnected, %"].iloc[0]
        a.plot(x, pct, color=color, lw=1, ls="-" if marker == "o" else (0, (4, 1.5)), zorder=2)
        for xx, v, lo, hi in zip(x[1:], pct[1:], r["95% CI of the change, lower"][1:], r["95% CI of the change, upper"][1:]):
            a.plot([xx, xx], [native + lo, native + hi], color=color, lw=0.9, zorder=2)
        a.plot(x, pct, marker, ms=4.2, mfc=face, mec=color, mew=0.9, ls="none", zorder=3)
    r = d[d.Neighbors.str.contains("(26-", regex=False)].iloc[[0, -1]]
    a.text(1.62, r["Disconnected, %"].iloc[0] + 4.5, f"{r['Disconnected, %'].iloc[0]:.1f}", fontsize=6.2)
    a.text(4.93, r["Disconnected, %"].iloc[1] - 3.2, f"{r['Disconnected, %'].iloc[1]:.1f}", fontsize=6.2, ha="right", va="top")
    a.set_xticks([1.5, 2.5, 3, 5], ["native,\n≤1.5", "2.5", "3", "5"])
    a.set_xlim(1.2, 5.3)
    a.set_ylim(20, 80)
    a.set_yticks([20, 40, 60, 80])
    a.set_xlabel("Distance between the planes (mm)", labelpad=1)
    a.set_ylabel("Disconnected (%)", labelpad=2)
    p.letter("g", 2.5, y)
    p.text(2.67, y + 0.005, "Gaps closed at 5 mm, 16 starts")
    d = data.panel("7g")
    a = p.ax(2.98, y + 0.34, 1.5, 1.0)
    a.plot([0, 5, 9], [100, 0, 0], color=GREY, lw=1.0, ls=(0, (3, 1.5)), zorder=2)
    a.scatter(d.gap_length_mm, d.joined_pct, s=7, color=INK, alpha=0.18, lw=0, zorder=1, clip_on=True)
    edges = np.array([-0.01, 0.01, 1, 2, 3, 4, 5, 7, 9])
    for low, high in zip(edges[:-1], edges[1:]):
        q = d[(d.gap_length_mm > low) & (d.gap_length_mm <= high)]
        if len(q) >= 5:
            a.plot([q.gap_length_mm.mean()], [q.joined_pct.mean()], "o", ms=4.4, mfc="white", mec=INK, mew=1.0, zorder=4, clip_on=False)
    a.text(3.3, 80, "expected", fontsize=6.2, color=GREY, ha="left", va="center")
    a.set_xlim(-0.3, 9)
    a.set_ylim(-3, 103)
    a.set_xticks([0, 5])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Empty planes between the labels (mm)", labelpad=2)
    a.set_ylabel("Starts that join (%)", labelpad=1)
    p.letter("h", 4.7, y)
    a = p.ax(5.62, y + 0.26, 1.33, 1.08)
    d = data.panel("7h")
    names = ["Joined by the export", "Edges or corners only", "Through faces"]
    for k, name in enumerate(names):
        v = d.loc[d.connection.eq(name), "narrowing_pct"]
        strip(a, k, v, GREY, low=-20, height=0.72, top=20)
    a.axvline(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    rows(a, [f"{short}\n({(d.connection == n).sum()})" for n, short in zip(names, ("Joined by\nthe export", "Edges or\ncorners only", "Through\nfaces"))], linespacing=1.05)
    a.spines["left"].set_visible(False)
    a.set_xlim(-20, 100)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("Apparent narrowing (%)", labelpad=2)
    p.save(out, "Figure_7")
