"""The look of the figures: page, type, colors, and the marks that several panels share."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WIDTH = 180 / 25.4                      # two columns, in inches
DPI = 600
INK, GREY, LINE, PALE = "#21282D", "#66717A", "#C9D0D4", "#EEF1F3"
IVC, RIGHT, LEFT, AORTA, ARTERY, UNREACHED = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#8C2D3A", "#B5B2AC"
CLASS = {"Direct": "#305468", "Right-iliac-mediated": "#90A4AE", "Disconnected": "#D7DEE2"}
VESSEL = {"Left iliac vein": LEFT, "Right iliac vein": RIGHT, "Left brachiocephalic vein": GREY, "Left common iliac artery": ARTERY}
TEXT = 7
plt.rcParams.update({
    "font.family": "Arial", "font.size": TEXT, "axes.labelsize": TEXT, "axes.titlesize": TEXT, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "axes.unicode_minus": True, "mathtext.default": "regular"})


class Page:
    """A page measured in inches from its top left corner."""

    def __init__(self, height):
        self.h = height
        self.f = plt.figure(figsize=(WIDTH, height), facecolor="white")

    def ax(self, x, y, w, h, **k):
        return self.f.add_axes([x / WIDTH, (self.h - y - h) / self.h, w / WIDTH, h / self.h], **k)

    def blank(self, x, y, w, h):
        a = self.ax(x, y, w, h)
        a.set_xlim(0, w)
        a.set_ylim(h, 0)
        a.axis("off")
        return a

    def letter(self, text, x, y):
        self.f.text(x / WIDTH, (self.h - y) / self.h, text, fontsize=8, weight="bold", va="top")

    def text(self, x, y, text, **k):
        return self.f.text(x / WIDTH, (self.h - y) / self.h, text, **{"va": "top", "fontsize": TEXT, **k})

    def picture(self, image, x, y, w, h=None, frame=False, smooth=True):
        image = np.asarray(image)
        a = self.ax(x, y, w, h or w * image.shape[0] / image.shape[1])
        a.imshow(image, interpolation="antialiased" if smooth else "nearest", aspect="auto", cmap="gray", vmin=0, vmax=255)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(frame)
            s.set_linewidth(0.5)
        return a

    def save(self, folder, name):
        self.f.savefig(folder / f"{name}.png", dpi=DPI, facecolor="white")
        self.f.savefig(folder / f"{name}.pdf", facecolor="white", dpi=DPI)
        plt.close(self.f)


def key(page, items, x, y, gap=0.12, size=6.5):
    """A legend in one row: (text, marker, color, face)."""
    r = page.f.canvas.get_renderer()
    for text, marker, color, face in items:
        page.f.add_artist(plt.Line2D([(x + 0.04) / WIDTH], [(page.h - y) / page.h], marker=marker, color=color, mfc=face, mec=color, ms=4, mew=0.9, ls="none"))
        t = page.f.text((x + 0.11) / WIDTH, (page.h - y) / page.h, text, va="center", fontsize=size)
        x += 0.11 + t.get_window_extent(r).width / page.f.dpi + gap


def rows(ax, names, **k):
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)), names, **k)
    ax.tick_params(axis="y", length=0)


def interval(ax, y, pct, lo, hi, color, marker="o", filled=True, size=4.2):
    ax.plot([lo, hi], [y, y], color=color, lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot([pct], [y], marker=marker, ms=size, mfc=color if filled else "white", mec=color, mew=0.9, ls="none", zorder=3, clip_on=False)      # whole, also at the axis


def strip(ax, y, values, color, low=-50, high=100, step=5, height=0.42, top=30.0, outline=False, median=True, below=True):
    """Histogram of single examinations on a horizontal scale; `top` percent of them in one bin is the full height.

    Values under `low` are counted in the first bin."""
    v = np.clip(np.asarray(values, float), low, high)
    share, edges = np.histogram(v, bins=np.arange(low, high + step, step))
    share = 100 * share / len(v)
    if share.max() > top:
        raise ValueError(f"a bin holds {share.max():.1f} percent, more than the scale")
    base = y + (height / 2 if below else 0)
    tall = height * share / top
    if outline:
        ax.step(np.r_[edges[0], edges], base - np.r_[0, tall, 0], where="post", color=color, lw=0.8, zorder=3)
    else:
        for x, t in zip(edges[:-1], tall):
            if t > 0:
                ax.add_patch(Rectangle((x, base - t), step, t, fc=color, ec="white", lw=0.25, alpha=0.85, zorder=2))
    ax.plot([low, high], [base, base], color=LINE, lw=0.5, zorder=1)
    if median:
        m = float(np.median(np.asarray(values, float)))
        ax.plot([m, m], [base, base - height], color=INK, lw=1.0, zorder=4)
    return base


def box(ax, x, y, w, h, text, grey=False, size=6.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03", fc="#DDE2E7" if grey else "white", ec=INK, lw=0.6, zorder=3, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25, weight="bold" if bold else "normal", zorder=4)


def arrow(ax, *points):
    """A line through the points with a head at the last one."""
    for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=INK, lw=0.6, solid_capstyle="butt", zorder=2)
    ax.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)


def compass(page, x, y, up="S", side="R", size=0.2):
    """Orientation arrows: up and to the left of the picture."""
    a = page.blank(x, y, 0.5, 0.5)
    for tip in ((0.42, 0.42 - size), (0.42 - size, 0.42)):
        a.annotate("", tip, (0.42, 0.42), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
    a.text(0.42, 0.42 - size - 0.02, up, ha="center", va="bottom", fontsize=6.5)
    a.text(0.42 - size - 0.02, 0.42, side, ha="right", va="center", fontsize=6.5)
