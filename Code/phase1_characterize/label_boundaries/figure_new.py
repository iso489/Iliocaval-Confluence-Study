"""Figures 4, 5 and 6: the measurement, the annotations and the training experiment."""
from __future__ import annotations

import glob
import io
import json
import pathlib
import tarfile

import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.ndimage import map_coordinates
import numpy as np

import figure_data as FD
import figure_pictures as FP
import label_experiment as LE
import structure_junctions as SJ
from figure_data import NETWORKS, VESSELS
from figure_style import AORTA, ARTERY, GREY, INK, IVC, LEFT, LINE, PALE, RIGHT, VESSEL, Page, compass, interval, key, rows, strip

LABELS = (("ivc", IVC), ("right", RIGHT), ("left", LEFT))
ARTERIES = (("aorta", AORTA), ("right_artery", ARTERY), ("left_artery", ARTERY))
LUMEN = "#FFE14D"
DARK = [pe.Stroke(linewidth=2.3, foreground="#10161B", alpha=0.8), pe.Normal()]
ON_CT = dict(boxstyle="square,pad=0.25", fc="#10161B", ec="none", alpha=0.75)
HALO = [pe.Stroke(linewidth=2.6, foreground="white", alpha=0.75), pe.Normal()]

EM2 = FP.EM2


def half_up(x, digits=1):
    return f"{np.floor(x * 10 ** digits + 0.5) / 10 ** digits:.{digits}f}"


def straight_panel(p, r, x, y, w, colors, half=15):
    """One vessel made straight, with the edges of the mask and of the lumen on the CT, and the places of the sections across it."""
    h = w * 2 * half / 90
    a = p.ax(x, y, w, h)
    a.imshow(FP.gray(np.nan_to_num(r["hu"], nan=-1000)), cmap="gray", vmin=0, vmax=255, extent=(r["at"][0], r["at"][-1], -half, half), aspect="auto", interpolation="bilinear")
    show = (r["s"] >= -30) & (r["s"] <= 60)
    for side in (0, 1):
        a.plot(r["s"][show], r["strict"][show, side], color=LUMEN, lw=1.2, ls=(0, (2.2, 1.4)), zorder=5, path_effects=DARK)
        for code, color in colors.items():
            y_ = np.where(r["label"] == code, r["mask"][:, side], np.nan)
            nxt = np.flatnonzero((r["label"][:-1] == code) & (r["label"][1:] != code)) + 1          # no break between two labels
            y_[nxt] = r["mask"][nxt, side]
            a.plot(r["s"][show], y_[show], color=color, lw=1.4, path_effects=HALO, zorder=4)
    for number, k in enumerate(r["places"].values(), 1):
        a.plot([r["s"][k]] * 2, [-half, half], color="white", lw=0.7, ls=(0, (1.2, 1.4)), zorder=3, path_effects=[pe.Stroke(linewidth=1.5, foreground="#10161B", alpha=0.6), pe.Normal()])
        a.text(r["s"][k] + 0.8, -half + 0.9, str(number), color="white", fontsize=6.5, weight="bold", va="bottom", zorder=6, path_effects=DARK)
    a.plot([48, 58], [half - 2.0] * 2, color="white", lw=2, solid_capstyle="butt", path_effects=DARK, zorder=6)
    a.set_xlim(-30, 60)
    a.set_ylim(-half, half)
    a.axis("off")
    return h


def across_panel(p, r, name, number, x, y, w, colors):
    """The vessel across its path at one place: the mask by label, the lumen on the CT, and the line on which both are measured."""
    k = r["places"][name]
    v = FP.upright(r["planes"][k], r["front"][k], r["ct"])
    a = p.picture(FP.gray(np.nan_to_num(v["hu"], nan=-1000)), x, y, w)
    for code, color in colors.items():
        region = v["labels"] == code
        if region.any():
            layer = np.zeros((*region.shape, 4))
            layer[region] = (*FP.to_rgb(color), 0.22)
            a.imshow(layer, interpolation="nearest", aspect="auto", zorder=2)
            FP.outline(a, region, color, lw=1.2, zorder=4)
    FP.outline(a, v["lumen"], "#10161B", lw=1.9, alpha=0.6, zorder=2.5)
    FP.outline(a, v["lumen"], LUMEN, lw=1.0, linestyles=(0, (2.2, 1.4)), zorder=5)
    n, step, half = v["hu"].shape[0], v["step"], v["half"]
    at = lambda mm: (half - mm) / step - 0.5          # noqa: E731  (up is the front)
    for which, color, reach in (("strict", LUMEN, 1.7), ("mask", "white", 1.1)):
        front, back = r[which][k]
        c = (v["line"][which] + half) / step - 0.5
        a.plot([c, c], [at(front), at(back)], color=color, lw=1.0, zorder=7, path_effects=DARK, solid_capstyle="butt")
        for end in (front, back):
            a.plot([c - reach / step, c + reach / step], [at(end)] * 2, color=color, lw=1.2, zorder=7, path_effects=DARK, solid_capstyle="butt")
    a.text(0.04, 0.96, str(number), transform=a.transAxes, color="white", fontsize=6.5, weight="bold", va="top", path_effects=DARK, zorder=8)
    a.set_xlim(-0.5, n - 0.5)
    a.set_ylim(n - 0.5, -0.5)
    width = {q: r[q][k][0] - r[q][k][1] - 0.25 for q in ("mask", "strict")}          # as ct_lumen.widths counts it
    p.text(x + w / 2, y + w + 0.025, f"mask {half_up(width['mask'])} mm, CT {half_up(width['strict'])} mm", ha="center", fontsize=6.0)


STATE = {"Label absent": ("#8E9AA2", "Label absent"), "No path": ("#305468", "No path"), "No distal diameter": ("#D7DEE2", "No distal diameter"), "Narrowing above 50%": ("#C4622D", "Narrowing above 50%"),
         "Narrowing of 50% or less": ("#F2D6B8", "50% or less")}


def stacked(ax, y, v, height, numbers=9.0, size=6.2):
    """One bar for one group: the share of its examinations with each outcome, in percent."""
    if not v.isin(STATE).all():
        raise ValueError("an outcome without a color")
    left = 0.0
    for state, (color, _) in STATE.items():
        share = 100 * v.eq(state).mean()
        if share:
            ax.barh(y, share, height, left, color=color, ec=GREY if color == "white" else "white", lw=0.5)
            if share >= numbers:
                ax.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center_baseline", fontsize=size, color="white" if state in ("No path", "Narrowing above 50%") else INK)
        left += share


def outcomes(ax, d, names, numbers=9.0, height=0.62):
    """What was returned for all examinations of each row, in percent. `d`: columns row and outcome."""
    for k, name in enumerate(names):
        stacked(ax, k, d[d.row.eq(name)].outcome, height, numbers)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])


def state_key(p, x, y, absent=True, **k):
    key(p, [(text, "s", GREY if color == "white" else color, color) for state, (color, text) in STATE.items() if absent or state != "Label absent"], x, y, **k)


def figure_4(data, cases, out):
    p = Page(8.3)
    p.letter("a", 0.05, 0.03)
    case, w = FP.Case(cases["4a"]), 3.22
    for x, kind, title, colors in ((0.42, "vein", "Left iliac vein", {1: IVC, 2: LEFT, 3: RIGHT}), (3.82, "artery", "Left common iliac artery, same examination", {1: AORTA, 2: ARTERY, 3: ARTERY})):
        p.text(x, 0.035, title)
        r = FP.straight(case, kind, sections=True, outline=FP.CLEAR_OF_THE_SPINE)
        h = straight_panel(p, r, x, 0.2, w, colors)
        FP.note("4a", case, "straightened CT and sections across the path", grid="native", vessel=kind, before_mm=30, after_mm=60, half_width_mm=15, sections_mm=[r["s"][k] for k in r["places"].values()], window_hu=(60, 400), strict_threshold_hu=r["record"]["strict_hu"], outline=json.dumps(FP.CLEAR_OF_THE_SPINE))
        for number, name in enumerate(r["places"], 1):
            across_panel(p, r, name, number, x + (number - 1) * 1.095, 0.26 + h, 1.03, colors)
    for y0, y1 in ((0.2, 0.2 + h), (0.26 + h, 1.29 + h)):
        p.text(0.36, y0, "Front", rotation=90, ha="right", fontsize=6.5)
        p.text(0.36, y1, "Back", rotation=90, ha="right", va="bottom", fontsize=6.5)
    y = 1.29 + h + 0.2
    a = p.blank(0.42, y, 6.6, 0.12)
    x = 0
    for text, color, ls in (("Mask: vena cava", IVC, "-"), ("left iliac vein", LEFT, "-"), ("right iliac vein", RIGHT, "-"), ("aorta", AORTA, "-"), ("common iliac arteries", ARTERY, "-"), ("Lumen on the CT (strict threshold)", LUMEN, (0, (2.2, 1.4)))):
        a.plot([x, x + 0.2], [0.06, 0.06], color=color, lw=1.4, ls=ls, path_effects=DARK if color == LUMEN else None)
        t = a.text(x + 0.25, 0.06, text, va="center", fontsize=6.5)
        x += 0.25 + t.get_window_extent(p.f.canvas.get_renderer()).width / p.f.dpi + 0.17
    # b, all profiles, and c, the difference in the same examination
    y += 0.27
    p.letter("b", 0.05, y)
    d = data.panel("4b")
    for x, vessel, title, color in ((0.42, "vein", "Left iliac vein", LEFT), (2.72, "artery", "Left common iliac artery", ARTERY)):
        a = p.ax(x, y + 0.34, 1.83, 1.05)
        n = 0
        for width, c, ls, face in (("CT, front to back", GREY, (0, (3, 1.5)), 0.22), ("mask, front to back", color, "-", 0.25)):
            q = d[d.vessel.eq(vessel) & d.width.eq(width)].sort_values("position_mm")
            a.fill_between(q.position_mm, q.q1, q.q3, color=c, alpha=face, lw=0)
            a.plot(q.position_mm, q["median"], color=c, lw=1.5, ls=ls)
            n = max(n, int(q.n.max()))
        k = p.blank(x, y + 0.16, 1.7, 0.14)
        for at, name, c, ls in ((0, "Mask", color, "-"), (0.6, "CT (midpoint)", GREY, (0, (3, 1.5)))):
            k.plot([at, at + 0.22], [0.07, 0.07], color=c, lw=1.5, ls=ls)
            k.text(at + 0.26, 0.07, name, va="center", fontsize=6.5)
        p.text(x - (0.2 if vessel == "vein" else 0), y + 0.005, f"{title} (n = {n})")
        a.set_ylim(0, 22)
        a.set_yticks([0, 5, 10, 15, 20])
        a.set_ylabel("Front-to-back width (mm)" if vessel == "vein" else "", labelpad=2)
        a.axvline(0, color=INK, lw=0.6, ls=(0, (3, 2)))
        if vessel == "vein":
            zero = q[q.position_mm.eq(0)]["median"].iloc[0]
            ct = d[d.vessel.eq("vein") & d.width.eq("CT, front to back") & d.position_mm.eq(0)]["median"].iloc[0]
            a.annotate(f"{half_up(ct)}", (0, ct), (7, ct + 5.4), fontsize=6.2, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6, shrinkB=1))
            a.annotate(f"{half_up(zero)}", (0, zero), (7, zero - 2.6), fontsize=6.2, color=LEFT, arrowprops=dict(arrowstyle="-", color=LEFT, lw=0.6, shrinkB=1))
        a.set_xlim(-30, 40.5)
        a.set_xticks(range(-20, 41, 20))
        a.set_xlabel("Position (mm)", labelpad=2)
    p.letter("c", 4.78, y)
    p.text(4.95, y + 0.005, "Mask minus CT (midpoint)")
    d = data.panel("4c")
    a = p.ax(5.2, y + 0.34, 1.8, 1.05)
    a.axhline(0, color=LINE, lw=0.8, zorder=0)
    a.axvline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    for vessel, color, marker in (("vein", LEFT, "o"), ("artery", ARTERY, "s")):
        q = d[d.vessel.eq(vessel)].sort_values("position_mm")
        a.fill_between(q.position_mm, q.band_lo, q.band_hi, color=color, alpha=0.22, lw=0)
        a.plot(q.position_mm, q.median_difference_mm, color=color, lw=0.9, marker=marker, ms=2.6)
    key(p, [("Vein", "o", LEFT, LEFT), ("Artery", "s", ARTERY, ARTERY)], 5.2, y + 0.23)
    a.set_xlim(-31, 41)
    a.set_ylim(-11, 4)
    a.set_yticks([-10, -5, 0])
    a.set_yticklabels(["−10", "−5", "0"])
    a.set_xticks(range(-20, 41, 20))
    a.set_xlabel("Position (mm)", labelpad=2)
    a.set_ylabel("Difference (mm)", labelpad=1)
    # d, four vessels
    y += 1.77
    p.letter("d", 0.05, y)
    d = data.panel("4d")
    left, right = p.ax(1.35, y + 0.22, 2.45, 1.06), p.ax(4.1, y + 0.22, 2.9, 1.06)
    outcomes(left, d.rename(columns={"vessel": "row"}), VESSELS)
    names = []
    for k, vessel in enumerate(VESSELS):
        v = d[d.vessel.eq(vessel)]
        strip(right, k, v.narrowing_pct.dropna(), VESSEL[vessel], height=0.78, top=26)
        names.append(f"{vessel.replace('brachiocephalic', 'brachiocephalic' + chr(10)).replace('common iliac', 'common iliac' + chr(10)).replace(chr(10) + ' ', chr(10))} ({len(v):,})")
    rows(left, names, linespacing=1.1)
    state_key(p, 1.35, y + 0.09, absent=False, gap=0.12)
    left.set_xlabel("All examinations (%)", labelpad=2)
    rows(right, [""] * 4)
    right.spines["left"].set_visible(False)
    right.axvline(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    right.set_xlim(-50, 100)
    right.set_xticks([-50, 0, 50, 100], ["≤−50", "0", "50", "100"])
    right.set_xlabel("Narrowing, where measured (%)", labelpad=2)
    # e, the mask against the CT
    y += 1.7
    tall = 1.36
    p.letter("e", 0.05, y)
    d = data.panel("4e")
    a = p.ax(0.5, y + 0.24, 1.72, tall)
    low = -40
    if min(d.mask_narrowing_pct.min(), d.ct_narrowing_pct.min()) < low:
        raise ValueError("a vein lies outside the axes")
    a.plot([low, 100], [low, 100], color=GREY, lw=0.7, zorder=1)
    a.text(-6, -1, "equal", rotation=42, rotation_mode="anchor", ha="center", va="bottom", fontsize=6, color=GREY)
    a.scatter(d.mask_narrowing_pct, d.ct_narrowing_pct, s=6, color=LEFT, alpha=0.5, lw=0, zorder=2)
    for f in (a.axvline, a.axhline):
        f(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    severe = d.mask_narrowing_pct > 50, d.ct_narrowing_pct > 50
    for (m, c), xy, ha, text in (((True, True), (100, 118), "right", "{} on both"), ((False, True), (low + 3, 118), "left", "{} on the CT only"), ((True, False), (100, low - 14), "right", "{} on the mask only"), ((False, False), (low + 3, low - 14), "left", "{} on neither")):
        a.text(*xy, text.format(int(((severe[0] == m) & (severe[1] == c)).sum())), ha=ha, va="top" if c else "bottom", fontsize=6.2, weight="bold", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    p.text(0.22, y + 0.035, f"{len(d)} left iliac veins (strict threshold)")
    a.set_xlim(low, 100)
    a.set_ylim(low - 16, 119)
    a.set_xticks([0, 50, 100])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Narrowing on the mask (%)", labelpad=2)
    a.set_ylabel("Narrowing on the CT (%)", labelpad=1)
    # f, the agreement of the two widths at two places of the same vein
    p.letter("f", 2.42, y)
    d = data.panel("4f")
    p.text(2.59, y + 0.035, "Agreement of the widths (midpoint)")
    a = p.ax(2.86, y + 0.24, 1.72, tall)
    if d.mean_mm.max() > 24 or d.difference_mm.min() < -27 or d.difference_mm.max() > 11:
        raise ValueError("a vein lies outside the axes")
    a.axhline(0, color=INK, lw=0.6, zorder=1)
    for place, color, text, where in ((FD.PLACES[1], GREY, "Beyond the\njunction", (0.6, 10.4, "left", "top")), (FD.PLACES[0], LEFT, "Narrowest\npoint", (23.4, -26, "right", "bottom"))):
        q, lim = d[d.place.eq(place)], data.limits_4f(place)
        a.scatter(q.mean_mm, q.difference_mm, s=5, color=color, alpha=0.38, lw=0, zorder=2)
        ends = (0, 18) if color == LEFT else (8, 24)
        for name, ls in (("bias", "-"), ("lower limit", (0, (3, 1.5))), ("upper limit", (0, (3, 1.5)))):
            a.plot(ends, [lim[name][0]] * 2, color=color if color == GREY else "#00674B", lw=1.1, ls=ls, zorder=3)
        if color == LEFT:
            for name in ("bias", "lower limit", "upper limit"):
                a.text(0.3, lim[name][0] - 0.8, half_up(lim[name][0]).replace("-", "−"), va="top", fontsize=6.0, color="#00674B")
        a.text(*where[:2], text, ha=where[2], va=where[3], fontsize=6.2, color=color if color == GREY else "#00674B", linespacing=1.1)
    a.set_xlim(0, 24)
    a.set_ylim(-27, 11)
    a.set_xticks([0, 10, 20])
    a.set_yticks([-20, -10, 0, 10], ["−20", "−10", "0", "10"])
    a.set_xlabel("Mean of mask and CT (mm)", labelpad=2)
    a.set_ylabel("Mask minus CT (mm)", labelpad=0)
    # g, the share that every criterion would call narrowed
    p.letter("g", 4.78, y)
    d = data.panel("4g")
    p.text(4.95, y + 0.035, "Every criterion for a stenosis (midpoint)")
    a = p.ax(5.22, y + 0.24, 1.78, tall)
    for vessel, color in ((VESSELS[0], LEFT), (VESSELS[3], ARTERY)):
        for source, ls in (("mask", "-"), ("CT, midpoint threshold", (0, (3, 1.5)))):
            q = d[d.vessel.eq(vessel) & d.source.eq(source)].sort_values("narrowing_pct")
            a.fill_between(q.narrowing_pct, q.band_lo, q.band_hi, color=color, alpha=0.18, lw=0)
            a.plot(q.narrowing_pct, q.share_pct, color=color, lw=1.2, ls=ls)
    a.axvline(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    a.axvline(61, color=GREY, lw=0.6, ls=(0, (1, 1.5)), zorder=0)          # the criterion of an expert consensus for the diameter
    for x, yy, text, color in ((65, 90, "vein,\nmask", LEFT), (28, 57, "vein, CT", LEFT), (19, 37, "artery", ARTERY)):
        a.text(x, yy, text, fontsize=6.2, color="#00674B" if color == LEFT else color, va="center", linespacing=1.05)
    for yy, text, ls in ((25, "mask", "-"), (12, "CT", (0, (3, 1.5)))):
        a.plot([62.8, 68.2], [yy, yy], color=INK, lw=1.2, ls=ls)
        a.text(69.2, yy, text, fontsize=6.0, va="center")
    a.set_xlim(0, 90)
    a.set_ylim(0, 100)
    a.set_xticks([0, 25, 50, 61, 75])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Narrowed by more than (%)", labelpad=2)
    a.set_ylabel("Vessels (%)", labelpad=1)
    p.save(out, "Figure_4")


def junction_picture(masks, affine, width=92.0, height=78.0, colors=LABELS, center=None, turn=12.0, tilt=-8.0, **k):
    """The junction of one label map: the center lies between the ends of the labels of the trunk and of the left branch."""
    if center is None:
        center = FP.caudal_end(masks[colors[0][0]], affine) + np.array([-0.08 * width, 0, -0.10 * height])
    return FP.voxels([(masks[n], c) for n, c in colors], affine, center, width, height, turn=turn, tilt=tilt, **k), center


WIDTH_COLOR = dict(zip(FD.WIDTHS, ("#305468", "#D9EEE6", "#8CCBB5", LEFT)))


def distance_to_iliac(masks, affine):
    """From the label of the vena cava to the nearest label of an iliac vein, in mm. Zero when they are joined."""
    spacing = EM2.GC.spacing_from_affine(affine)
    volume = np.zeros(masks["ivc"].shape, np.uint8)
    for code, name in enumerate(("ivc", "left", "right"), 1):
        volume[masks[name]] = code
    return min(SJ.junction(volume, 1, code, spacing).get("gap_mm", 0.0) for code in (2, 3))


SCORE = LinearSegmentedColormap.from_list("score", ["white", "#8FB3C4", "#305468", "#16303D"])


def changes(p, d, vessel, x, y, cell, first):
    """From the state in the annotation (rows) to the state in the prediction (columns) of the same CT. The shade is the share of the row."""
    q = d[d.vessel.eq(vessel)].pivot(index="annotation", columns="prediction", values="cts").reindex(index=FD.WIDTHS, columns=FD.WIDTHS).fillna(0).astype(int).to_numpy()
    a = p.blank(x, y, 4 * cell[0], 4 * cell[1])
    for k in range(4):
        for j in range(4):
            share = q[k, j] / q[k].sum()
            a.add_patch(Rectangle((j * cell[0], k * cell[1]), *cell, fc=SCORE(0.85 * share), ec=INK if k == j else "white", lw=0.8 if k == j else 0.6, zorder=3 if k == j else 2))
            a.text((j + 0.5) * cell[0], (k + 0.5) * cell[1], f"{q[k, j]}", ha="center", va="center_baseline", fontsize=6.2, color="white" if share > 0.5 else INK, zorder=4)
        if first:
            a.text(-0.05, (k + 0.5) * cell[1], SHORT[k], ha="right", va="center", fontsize=6.2)
        a.text((k + 0.5) * cell[0], -0.04, SHORT[k].replace(" ", "\n"), ha="center", va="bottom", fontsize=6.0, linespacing=1.0)
    a.set_clip_on(False)
    p.text(x + 2 * cell[0], y - 0.46, f"{'Vein' if vessel == VESSELS[0] else 'Artery'} ({q.sum()} CTs)", ha="center", fontsize=6.5, weight="bold")


SHORT = ("not joined", "<50%", "50-80%", "≥80%")


def figure_5(data, cases, out):
    p = Page(8.2)
    d = data.panel("5a")
    p.letter("a", 0.05, 0.03)
    key(p, [("Annotation", "s", GREY, "white"), ("Prediction", "o", INK, INK)], 1.95, 0.09)
    a = p.ax(1.95, 0.2, 1.2, 4.05)
    y, ticks, names = 0, [], []
    for group in d.group.drop_duplicates():
        a.text(-1.5, y, group.capitalize(), transform=a.get_yaxis_transform(), weight="bold", va="center")
        y += 1
        for name in d[d.group.eq(group)].junction.drop_duplicates():
            r = d[d.junction.eq(name)].set_index("labels")
            a.plot([r.loc[k, "pct"] for k in ("annotations", "predictions")], [y - 0.17, y + 0.17], color=LINE, lw=1.3, zorder=1, solid_capstyle="round")
            for labels, color, marker, filled, dy in (("annotations", GREY, "s", False, -0.17), ("predictions", INK, "o", True, 0.17)):
                q = r.loc[labels]
                interval(a, y + dy, q.pct, q.lo, q.hi, color, marker, filled, size=3.6)
            n = [f"{int(r.loc[k, 'n']):,}" for k in ("annotations", "predictions")]
            a.text(1.49, y, " / ".join(n), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6, color=GREY)
            ticks.append(y)
            names.append(name.replace("Inferior vena cava", "IVC").replace("inferior vena cava", "IVC").replace("Superior vena cava", "SVC").replace("superior vena cava", "SVC").replace("Brachiocephalic trunk", "Trunk"))
            y += 1
        y += 0.25
    a.text(1.49, -0.1, "n", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=GREY)
    a.set_ylim(y - 0.5, -0.6)
    a.set_yticks(ticks, names, fontsize=6.5)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 65)
    a.set_xticks([0, 20, 40, 60])
    a.grid(axis="x", color=PALE, lw=0.6)
    a.set_axisbelow(True)
    a.set_xlabel("Junctions not joined (%)", labelpad=2)
    rho, n = data.correlation()
    p.text(0.2, 4.4, f"Rank correlation\n{half_up(rho, 2)} ({n} junctions)", fontsize=6.5, linespacing=1.15)
    # b, two CTs: the CT with the annotation, the annotation and the prediction as voxels
    x0, w, step, wide, tall = 4.22, 0.93, 0.96, 54.0, 50.0
    p.letter("b", 4.0, 0.03)
    for k, text in enumerate(("CT, annotation", "Annotation", "Prediction")):
        p.text(x0 + k * step + w / 2, 0.035, text, ha="center")
    widths = data.panel("5d").set_index(["case", "labels"]).width_pct
    h = w * tall / wide
    for row, name in enumerate(("5b1", "5b2")):
        case, center = FP.Case(cases[name]), None
        y = 0.2 + row * (h + 0.21)
        for k, grid in enumerate(("annotation", f"{cases['predictions']}/{case.folder.name}.nii.gz")):
            masks, affine = case.labels(grid)
            if center is None:
                center = FP.caudal_end(masks["ivc"], affine) + np.array([-0.08 * wide, 0, -0.10 * tall])
                points, hu = FP.section(case, center, [-1, 0, 0], [0, 0, 1], wide, tall, step=0.25)
                a = p.picture(FP.gray(hu, 90, 350), x0, y, w)
                for part, color in LABELS:
                    FP.outline(a, FP.cut(masks[part], affine, points), color, lw=1.2, zorder=4)
                rows_, columns = hu.shape
                a.plot([0.95 * columns - 10 / 0.25, 0.95 * columns], [0.95 * rows_] * 2, color="white", lw=2, solid_capstyle="butt", path_effects=DARK, zorder=6)
                a.set_xlim(-0.5, columns - 0.5)
                a.set_ylim(rows_ - 0.5, -0.5)
            image, _ = junction_picture(masks, affine, wide, tall, center=center)
            p.picture(image, x0 + (k + 1) * step, y, w)
            share, gap = widths[case.folder.name, ("annotation", "prediction")[k]], distance_to_iliac(masks, affine)
            FP.expect(f"{name}, width", share > 0, FP.joined(masks, affine))
            FP.expect(f"{name}, gap", gap == 0, FP.joined(masks, affine))
            FP.note("5b", case, "faces of the voxels", grid=("annotation", "prediction")[k], center=center, width_mm=wide, turn_deg=12, tilt_deg=-8, width_pct=share, gap_mm=gap)
            p.text(x0 + (k + 1) * step + w / 2, y + h + 0.02, f"gap {half_up(gap)} mm" if gap else f"width {share:.0f}%", ha="center", fontsize=6.2)
        p.text(x0 + w / 2, y + h + 0.02, ("not joined", "joined")[row], ha="center", fontsize=6.2)
    # c, the prediction where the annotation is joined and where it is not
    y = 0.2 + 2 * (h + 0.21) + 0.1
    p.letter("c", 4.0, y)
    d = data.panel("5c")
    p.text(4.22, y + 0.005, "Annotation", fontsize=6.5)
    key(p, [("joined", "o", INK, "white"), ("not joined", "o", INK, INK)], 4.83, y + 0.06, gap=0.08)
    a = p.ax(5.0, y + 0.3, 1.02, 1.42)
    names = list(d.vessel.drop_duplicates())
    for k, name in enumerate(names):
        for state, filled, dy in (("joined", False, -0.17), ("not joined", True, 0.17)):
            q = d[d.vessel.eq(name) & d.annotation.eq(state)].iloc[0]
            interval(a, k + dy, q.pct, q.lo, q.hi, INK, "o", filled)
            a.text(1.36, k + dy * 1.1, f"{int(q.prediction_not_joined)}/{int(q.n)}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=5.8, color=GREY)
        a.text(1.72, k, f"{half_up(q.odds_ratio)}\n({half_up(q.or_lo)}-{half_up(q.or_hi)})", transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=6.0, linespacing=1.15)
    a.text(1.72, -0.62, "Odds ratio", transform=a.get_yaxis_transform(), ha="center", va="bottom", fontsize=6.2)
    rows(a, [n.replace("common iliac ", "common\niliac ").replace("vein, test split", "vein,\ntest split") for n in names], linespacing=1.05)
    a.set_xlim(0, 101)
    a.set_xticks([0, 50, 100])
    a.grid(axis="x", color=PALE, lw=0.6)
    a.set_axisbelow(True)
    a.set_xlabel("Prediction not joined (%)", labelpad=2)
    # d, the width where the labels meet, from the annotation to the prediction of the same CT
    y = 4.88
    p.letter("d", 0.05, y)
    d = data.panel("5d_changes")
    p.text(0.2, y + 0.005, "Width where the labels meet, same CT")
    cell = 0.33, 0.235
    for x, vessel in ((0.82, VESSELS[0]), (2.34, VESSELS[3])):
        changes(p, d, vessel, x, y + 0.63, cell, x < 1)
    p.text(0.14, y + 0.63 + 2 * cell[1], "Annotation", rotation=90, ha="center", va="center", fontsize=6.5)
    p.text(0.82 + (1.52 + 4 * cell[0]) / 2, y + 0.63 + 4 * cell[1] + 0.03, "Prediction", ha="center", fontsize=6.5)
    # e, the same CT in both
    p.letter("e", 4.0, y)
    d, top = data.panel("5e"), 160
    p.text(4.22, y + 0.005, f"Joined in both (n = {len(d)})")
    a = p.ax(4.6, y + 0.2, 1.3, 1.12)
    a.plot([0, top], [0, top], color=GREY, lw=0.7, zorder=1)
    high = d.annotation_width_pct > top
    if d.prediction_width_pct.max() > top:
        raise ValueError("a prediction lies outside the axes")
    a.scatter(d.annotation_width_pct[~high], d.prediction_width_pct[~high], s=6, color=LEFT, alpha=0.5, lw=0, zorder=2)
    a.scatter(np.full(int(high.sum()), top - 1.5), d.prediction_width_pct[high], s=8, marker=">", color=LEFT, alpha=0.6, lw=0, zorder=2)
    a.plot([d.annotation_width_pct.median()], [d.prediction_width_pct.median()], marker="D", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=4)
    a.set_xlim(0, top)
    a.set_ylim(0, top)
    a.set_xticks([0, 50, 100, 150])
    a.set_yticks([0, 50, 100, 150])
    a.set_xlabel("Width in the annotation (%)", labelpad=2)
    a.set_ylabel("Width in the prediction (%)", labelpad=2)
    under = int((d.prediction_width_pct < d.annotation_width_pct).sum())
    p.text(6.0, y + 0.25, f"Medians\nannotation {half_up(d.annotation_width_pct.median())}%\nprediction {half_up(d.prediction_width_pct.median())}%", fontsize=6.5, linespacing=1.3)
    p.text(6.0, y + 0.72, f"{under} of {len(d)}\nnarrower in the\nprediction", fontsize=6.5, linespacing=1.3)
    # f, the height of the gap in both
    y = 6.68
    p.letter("f", 0.05, y)
    d = data.panel("5f")
    p.text(0.2, y + 0.005, f"Height of the gap, not joined in both (n = {len(d)})")
    a = p.ax(0.55, y + 0.2, 1.1, 1.0)
    low, high = -45, 45
    x_, y_ = (np.clip(d[k], low + 1.5, high - 1.5) for k in ("annotation_height_mm", "prediction_height_mm"))
    out_ = (d.annotation_height_mm.abs() > high) | (d.prediction_height_mm.abs() > high)
    a.plot([low, high], [low, high], color=GREY, lw=0.7, zorder=1)
    a.scatter(x_[~out_], y_[~out_], s=6, color=LEFT, alpha=0.5, lw=0, zorder=2)
    a.scatter(x_[out_], y_[out_], s=8, marker="D", facecolor="white", edgecolor=LEFT, lw=0.7, zorder=5, clip_on=False)
    a.set_xlim(low, high)
    a.set_ylim(low, high)
    a.set_xticks([-40, 0, 40], ["−40", "0", "40"])
    a.set_yticks([-40, 0, 40], ["−40", "0", "40"])
    a.set_xlabel("Annotation (mm)", labelpad=2)
    a.set_ylabel("Prediction (mm)", labelpad=0)
    a = p.ax(2.2, y + 0.2, 1.45, 1.0)
    for v, color, ls, text, at in zip(data.distances_5f(), (LEFT, GREY), ("-", (0, (3, 1.5))), ("same CT", "another CT"), ((3.5, 78), (12.5, 47))):
        v = np.sort(v)
        a.step(np.r_[0, v], np.r_[0, 100 * np.arange(1, len(v) + 1) / len(v)], where="post", color=color, lw=1.3, ls=ls)
        a.text(*at, f"{text}\n{half_up(np.median(v))} mm", fontsize=6.2, color="#00674B" if color == LEFT else GREY, va="top", linespacing=1.1)
    a.set_xlim(0, 30)
    a.set_ylim(0, 100)
    a.set_xticks([0, 10, 20, 30])
    a.set_yticks([0, 50, 100])
    a.set_xlabel("Distance between the heights (mm)", labelpad=2)
    a.set_ylabel("Gaps (%)", labelpad=1)
    # g, the class scores in the gap
    from figure_cases import curved_plane, meeting_point
    p.letter("g", 4.0, y)
    p.text(4.22, y + 0.005, "Score for vein, CT of Fig. 3a")
    case, size, step = FP.Case(cases["3a"]), 50.0, 0.35
    masks, affine = case.labels("inference")
    points = curved_plane(masks, affine, meeting_point(masks, affine), size, size, step)
    with np.load(cases["scores_3a"]) as z:
        score, start, whole = z["vein"] / 250.0, z["start"], z["affine"]
    at = EM2.index_of(points.reshape(-1, 3), whole) - start
    image = map_coordinates(score, at.T, order=1, mode="constant", cval=0.0).reshape(points.shape[:2])
    a = p.ax(4.22, y + 0.2, 1.0, 1.0)
    a.imshow(image, cmap=SCORE, vmin=0, vmax=1, interpolation="bilinear", aspect="auto")
    for part, color in LABELS:
        FP.outline(a, FP.cut(masks[part], affine, points), color, lw=1.1, zorder=4)
    n = image.shape[0]
    a.plot([0.95 * n - 10 / step, 0.95 * n], [0.95 * n] * 2, color="white", lw=2, solid_capstyle="butt", path_effects=DARK, zorder=6)
    a.set_xlim(-0.5, n - 0.5)
    a.set_ylim(n - 0.5, -0.5)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    FP.note("5g", case, "sum of the scores of the three veins on the section of Fig. 3a", grid="inference", width_mm=size)
    bar = p.ax(4.22, y + 1.26, 1.0, 0.055)
    bar.imshow(np.linspace(0, 1, 256)[None], cmap=SCORE, aspect="auto", extent=(0, 1, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    d = data.panel("5g")
    p.text(6.35, y + 0.09, f"Mean score in the gap\n(n = {len(d):,})", ha="center", fontsize=6.5, linespacing=1.1)
    a = p.ax(5.88, y + 0.36, 1.1, 0.84)
    for k, (key_, color) in enumerate((("background_score", GREY), ("vein_score", LEFT))):
        strip(a, k, d[key_], color, low=0, high=1, step=0.05, height=0.8, top=90)
    rows(a, ["Back-\nground", "Vein"], linespacing=1.0)
    a.spines["left"].set_visible(False)
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    a.set_xlabel("Score", labelpad=2)
    p.save(out, "Figure_5")


def read_arrays(patterns, member):
    """The label map of one network for one examination, from the archives of label_experiment.py."""
    for file in sorted(glob.glob(str(patterns))):
        with tarfile.open(file) as tar:
            if member in tar.getnames():
                with np.load(io.BytesIO(tar.extractfile(member).read())) as f:
                    return f["volume"], f["affine"]
    raise FileNotFoundError(member)


def named(volume):
    return {k: volume == LE.INDEX[n] for k, n in FP.NAMES.items()}


def training_labels(folder):
    """The labels that each network learned from, for one CT, made as for the training."""
    case, volume = FP.Case(folder), None
    masks, affine = case.labels("annotation")
    volume = np.zeros(masks["ivc"].shape, np.uint8)
    for name, mask in masks.items():
        volume[mask] = LE.INDEX[FP.NAMES[name]]
    vein, artery = (LE.cut(volume, *LE.CUTS[k][0]) for k in ("vein", "others"))
    return {"intact": named(volume), "vein": named(vein), "others": named(artery), "half": {**named(volume), "ivc": named(vein)["ivc"], "aorta": named(artery)["aorta"]}}, affine


ON_THE_CT = (("CT", (("CT, strict threshold", 0), ("CT, midpoint threshold", 0))), ("TotalSegmentator", (("TotalSegmentator", 0),)), ("Joined labels", (("Joined labels", 1), ("Joined labels", 2))), ("Mixed labels", (("Mixed labels", 1), ("Mixed labels", 2))))
KINDS_OF_JUNCTION = (("Iliac veins", "vein", LEFT, "o", -1.6), ("Iliac arteries", "artery", ARTERY, "s", 1.6), ("Esophagus", "stomach", GREY, "D", 0.0))


def shares(a, d):
    """Training labels with a gap against predictions with a gap: one mark for each junction, network and training."""
    a.plot([0, 100], [0, 100], color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for _, ending, color, marker, aside in KINDS_OF_JUNCTION:
        for r in d[d.junction.str.endswith(ending)].itertuples():
            x = r.training_labels_pct + (aside + (0.6 if "right" in r.junction else -0.6) if 0 < r.training_labels_pct < 100 else 0)          # kinds of vessel with the same share stand side by side
            if 0 < r.training_labels_pct < 100:
                a.plot([x, x], [r.lo, r.hi], color=color, lw=0.6, alpha=0.45, zorder=2)
            a.plot([x], [r.predictions_pct], marker=marker, ms=3.4, mfc=color if r.training == 1 else "white", mec=color, mew=0.8, ls="none", zorder=3 if r.training == 1 else 4, clip_on=False)
    for share, at, side in ((0, (4, -0.5), "left"), (100, (95, 101), "right")):          # where the marks cover each other
        a.text(*at, f"{d.training_labels_pct.eq(share).sum()} results", ha=side, va="center", fontsize=5.6, color=GREY)
    a.set_xlim(-3, 103)
    a.set_ylim(-3, 103)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_xlabel("Training labels with a gap (%)", labelpad=2)
    a.set_ylabel("Predictions with a gap (%)", labelpad=1)


def figure_6(data, cases, out):
    p = Page(8.3)
    cuts = data.panel("6a").set_index("network")[["veins_cut", "arteries_cut"]].T.to_dict("list")
    n = cuts["Vein cut"][0]
    cuts = {arm: cuts[label] for arm, label in NETWORKS[1:]}
    trained, affine = training_labels(cases["6a"])
    pairs = ("Left iliac vein", LEFT, "o", LABELS), ("Left common iliac artery", ARTERY, "s", ARTERIES)

    def pair(masks, aff, centers, x, y, w, width, height, gap):
        for j, (_, _, _, colors) in enumerate(pairs):
            if j not in centers:          # one view for all networks: from the labels that are joined
                centers[j] = FP.caudal_end(masks[colors[0][0]], aff) + np.array([-6.0, 0, -0.12 * height])
            image, _ = junction_picture(masks, aff, width, height, colors, centers[j], pixels=900, line=1.4)
            p.picture(image, x + j * (w + gap), y, w)
        return w * height / width

    # a, what was changed in the training labels
    p.letter("a", 0.05, 0.03)
    p.text(0.2, 0.035, "Training\nlabels\nof one CT", fontsize=6.5, linespacing=1.15)
    x0, step, w, centers = 0.8, 1.26, 0.58, {}
    columns = [("intact", 0, "Joined labels"), ("vein", 1, "Vein cut"), ("others", 2, "Artery cut"), ("vein", 3, None), ("others", 4, None)]
    for arm, k, name in columns:
        x = x0 + k * step
        h = pair(trained[arm], affine, centers, x, 0.2, w, 72.0, 80.0, 0.02)
        FP.expect(f"6a, {arm}, veins", FP.joined(trained[arm], affine), arm != "vein")
        FP.expect(f"6a, {arm}, arteries", FP.joined(trained[arm], affine, "aorta", "left_artery", ("right_artery",)), arm != "others")
        FP.note("6a", pathlib.Path(cases["6a"]).name, "faces of the voxels", labels=arm, center=centers[0], width_mm=72, turn_deg=12, tilt_deg=-8)
        if name:
            p.text(x + w, 0.035, name, ha="center", weight="bold")
        for j in (0, 1):
            share = cuts[arm][j] if k < 3 else (cuts["half"][k - 3] if (k - 3) == j else 0)
            p.text(x + w / 2 + j * (w + 0.02), 0.2 + h + 0.02, "cut" if share else "joined", ha="center", fontsize=6.2, weight="bold" if share else "normal")
        text = f"in all {n} CTs" if k < 3 else f"in {cuts['half'][k - 3]} CTs"
        p.text(x + w, 0.2 + h + 0.14, text, ha="center", fontsize=6.2, color=GREY)
    p.text(x0 + 3.5 * step + w, 0.035, "Mixed labels", ha="center", weight="bold")
    p.text(x0 + 3.5 * step + w - 0.02, 0.2 + h + 0.14, "and", ha="center", fontsize=6.2, color=GREY)
    a = p.blank(0, 0, 7.08, 0.2)
    a.plot([x0 + 3 * step + 0.1, x0 + 4 * step + 2 * w - 0.1], [0.185, 0.185], color=INK, lw=0.6)
    # b, what each network predicts in another CT
    y = 0.2 + h + 0.36
    p.letter("b", 0.05, y)
    p.text(0.2, y + 0.005, "Predictions\nin another\nCT", fontsize=6.5, linespacing=1.15)
    member, centers = "AMOS/amos_0244", {}
    state = data.panel("6d")
    state = state[state.case.eq("amos_0244") & state.training.eq(1)]
    x0, step, w = 0.8, 1.57, 0.74
    for k, (arm, name) in enumerate(NETWORKS[1:]):
        volume, aff = read_arrays(cases["experiment"], f"{member}/{arm}.npz")
        x = x0 + k * step
        p.text(x + w + 0.01, y + 0.005, name, ha="center", weight="bold")
        h = pair(named(volume), aff, centers, x, y + 0.16, w, 62.0, 64.0, 0.02)
        FP.note("6b", member, "faces of the voxels", network=name, training=1, center=centers[0], width_mm=62, turn_deg=12, tilt_deg=-8)
        for j, (vessel, *_) in enumerate(pairs):
            r = state[state.network.eq(name) & state.vessel.eq(vessel)].iloc[0]
            FP.expect(f"6b, {name}, {vessel}", FP.joined(named(volume), aff, *(("ivc", "left", ("right",)) if j == 0 else ("aorta", "left_artery", ("right_artery",)))), r.outcome != "No path")
            text = "no path" if r.outcome == "No path" else f"narrowing {r.narrowing_pct:.0f}%"
            p.text(x + w / 2 + j * (w + 0.02), y + 0.16 + h + 0.02, text, ha="center", fontsize=6.2)
    y += 0.16 + h + 0.26
    key(p, [("Inferior vena cava", "s", IVC, IVC), ("Right iliac vein", "s", RIGHT, RIGHT), ("Left iliac vein", "s", LEFT, LEFT), ("Aorta", "s", AORTA, AORTA), ("Common iliac arteries", "s", ARTERY, ARTERY)], x0, y)
    # c, the change from the joined labels in the same examinations
    y += 0.2
    tall, down = 1.3, 0.34
    names = [m for _, m in NETWORKS]
    p.letter("c", 0.05, y)
    d = data.panel("6c_changes")
    p.text(0.2, y + 0.005, "Change from joined labels, same examinations", fontsize=6.5)
    arms = names[2:]                      # the networks with a cut, in the order of the figure
    for x, outcome in zip((0.88, 1.92), d.outcome.drop_duplicates()):
        block = d[d.outcome.eq(outcome)]
        if set(block.network) != set(arms) or len(block) != 4 * len(arms):
            raise ValueError("6c: not every network is shown for every outcome")
        a = p.ax(x, y + down, 0.94, tall)
        a.text(-26, -1.04, outcome.replace("diameter, ", "diameter,\n"), fontsize=6.2, weight="bold", va="top", ha="left", linespacing=1.15, bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
        for k, name in enumerate(arms):
            for j, (vessel, color, marker, _) in enumerate(pairs):
                for r in block[block.network.eq(name) & block.vessel.eq(vessel)].itertuples():
                    interval(a, k + (j - 0.5) * 0.42 + (r.training - 1.5) * 0.19, r.change_points, r.lo, r.hi, color, marker, r.training == 1, size=3.2)
        a.axvline(0, color=INK, lw=0.6, zorder=1)
        a.set_ylim(2.48, -1.08)
        a.set_yticks(range(len(arms)), arms if x < 1 else [""] * len(arms))
        a.tick_params(axis="y", length=0)
        a.set_xlim(-30, 102)
        a.set_xticks([0, 50, 100])
        a.set_xticks([-25, 25, 75], minor=True)
        a.grid(axis="x", which="both", color=PALE, lw=0.6)
        a.set_axisbelow(True)
    p.text(1.87, y + down + tall + 0.2, "Percentage points", ha="center", fontsize=6.5)
    key(p, [("Vein", "o", LEFT, LEFT), ("Artery", "s", ARTERY, ARTERY), ("second training", "o", GREY, "white")], 0.88, y + 0.235, gap=0.1, size=6.2)
    # d, what the measurement returned for all 300 examinations
    p.letter("d", 3.0, y)
    d = data.panel("6d")
    for x, (vessel, *_) in zip((4.02, 5.58), pairs):
        a = p.ax(x, y + down, 1.38, tall)
        p.text(x, y + 0.165, "Vein" if vessel == VESSELS[0] else "Artery", fontsize=6.5, weight="bold")
        for k, name in enumerate(names):
            q = d[d.network.eq(name) & d.vessel.eq(vessel)]
            for training in sorted(q.training.unique()):
                at = k + (0 if training == 0 else (training - 1.5) * 0.42)
                bar = q[q.training.eq(training)]
                if len(bar) != 300:
                    raise ValueError("not all examinations are shown")
                stacked(a, at, bar.outcome, 0.38, 9.0, 5.8)
        rows(a, names if x < 5 else [""] * 5)
        a.axhline(0.5, color=LINE, lw=0.6)
        a.set_xlim(0, 100)
        a.set_xticks([0, 50, 100])
        a.set_xlabel("All 300 examinations (%)", labelpad=2)
    state_key(p, 3.2, y + 0.06, gap=0.07, size=6.2)
    # e, the narrowing where it could be measured
    y += down + tall + 0.4
    p.letter("e", 0.05, y)
    p.text(1.02, y + 0.005, "Apparent narrowing where measured: bars, first training. Line, second", fontsize=6.5)
    d = data.panel("6e")
    for x, (vessel, color, _, _) in zip((1.02, 2.98), pairs):
        a = p.ax(x, y + down, 1.4, tall)
        p.text(x, y + 0.165, "Vein" if vessel == VESSELS[0] else "Artery", fontsize=6.5, weight="bold")
        p.text(x + 1.72, y + 0.165, "median, %", fontsize=6.0, ha="right", color=GREY)
        for k, name in enumerate(names):
            q = d[d.network.eq(name) & d.vessel.eq(vessel)]
            medians = []
            for training in sorted(q.training.unique()):
                v = q[q.training.eq(training)].narrowing_pct
                if len(v) < 10:          # single results where a network leaves almost no path
                    a.plot(np.clip(v, -50, 100), np.full(len(v), k + (training - 1.5) * 0.3), "o", ms=2.8, mfc=color if training != 2 else "white", mec=color, mew=0.8, ls="none", clip_on=False, zorder=3)
                    medians.append(f"n = {len(v)}")
                    continue
                strip(a, k, v, color, height=0.78, top=38, outline=training == 2, median=False)
                medians.append(f"{half_up(v.median(), 0)}")
            a.text(1.225, k, "\n".join(medians), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.0, linespacing=1.15)
        a.axvline(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
        rows(a, names if x < 2 else [""] * 5)
        a.axhline(0.55, color=LINE, lw=0.6)
        a.spines["left"].set_visible(False)
        a.set_xlim(-50, 100)
        a.set_xticks([-50, 0, 50, 100], ["≤−50", "0", "50", "100"])
        a.set_xlabel("Narrowing (%)", labelpad=2)
    # f, the share of training labels with a gap against the share of predictions with one
    p.letter("f", 4.92, y)
    p.text(5.12, y + 0.005, "Five junctions, held-out CTs", fontsize=6.5)
    a = p.ax(5.4, y + down, 1.62, tall)
    shares(a, data.panel("6f"))
    a.text(72, 65, "in proportion", rotation=np.degrees(np.arctan(tall / 1.62)), rotation_mode="anchor", ha="center", va="top", fontsize=6.0, color=GREY)
    key(p, [(text, marker, color, color) for text, _, color, marker, _ in KINDS_OF_JUNCTION], 4.98, y + 0.22, gap=0.06, size=6.2)
    # g, the vessels that were also measured on the CT
    y += down + tall + 0.4
    p.letter("g", 0.05, y)
    p.text(1.02, y + 0.005, "Vessels also measured on the CT, narrowing from front to back (CT: bars, strict threshold. Line, midpoint threshold)", fontsize=6.5)
    d = data.panel("6g")
    for x, (vessel, color, _, _) in zip((1.02, 4.12), pairs):
        a, q = p.ax(x, y + down, 1.9, 0.96), d[d.vessel.eq(vessel)]
        p.text(x, y + 0.165, f"{'Vein' if vessel == VESSELS[0] else 'Artery'} (n = {len(q.drop_duplicates(FD.KEY))})", fontsize=6.5, weight="bold")
        for at, text in ((2.27, "median, %"), (2.72, "no path")):
            p.text(x + at, y + 0.165, text, fontsize=6.0, ha="right", color=GREY)
        for k, (_, parts) in enumerate(ON_THE_CT):
            each = [q[q.source.eq(source) & q.training.eq(training)] for source, training in parts]
            for j, v in enumerate(each):
                strip(a, k, v.narrowing_pct.dropna(), GREY if k == 0 else color, height=0.78, top=26 if vessel == VESSELS[0] else 46, outline=j == 1, median=False)
            for at, column in ((2.17, [half_up(v.narrowing_pct.median(), 0) for v in each]), (2.62, [f"{v.no_path.sum()}" for v in each] if k else ["-"])):
                a.text(at / 1.9, k, "\n".join(column).replace("-0", "0"), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.0, linespacing=1.15)
        a.axvline(50, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
        rows(a, [name for name, _ in ON_THE_CT] if x < 2 else [""] * len(ON_THE_CT))
        a.axhline(0.55, color=LINE, lw=0.6)
        a.spines["left"].set_visible(False)
        a.set_xlim(-50, 100)
        a.set_xticks([-50, 0, 50, 100], ["≤−50", "0", "50", "100"])
        a.set_xlabel("Narrowing (%)", labelpad=2)
    p.save(out, "Figure_6")
