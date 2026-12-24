#!/usr/bin/env python3
"""Which score minimizes the training loss where the labels disagree?

    python loss_optimum.py --cuts paired_cuts.csv --out loss_optimum.csv

nnU-Net minimizes the cross-entropy, averaged over the voxels of a batch, minus the soft Dice score, averaged over the classes
without the background and computed over the batch. Suppose that a share q of the labels assigns a few voxels to a vessel and the
others assign them to the background, that the image does not tell which, and that all other voxels are predicted correctly. The
expected loss is then lowest at the score p that solves

    (p - q) / (p (1 - p)) = N (2q - 1) / (2 C V)

with the N voxels of the batch, its C classes, and the V voxels of the vessel in it. The cross-entropy alone would give p = q.
`best_score` solves this equation. `lowest_loss` searches the minimum of the whole loss and does not assume that the voxels are few.

The settings are those of the plans files. The vessel is a vena cava of the median volume of the training labels, and each patch
holds all of it. Where a patch holds less of it, V is smaller and the best score lies farther from q. It is the optimum of the
loss, not what a trained network must reach.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit
from scipy.stats import binom

SMOOTH, VOXEL_MM3 = 1e-5, 1.5 ** 3
SETTINGS = {"TotalSegmentator": {"patch": (128, 128, 128), "batch": 2, "classes": 18}, "experiment": {"patch": (160, 112, 128), "batch": 2, "classes": 8}}
SHARES = (0.10, 0.22, 0.25, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.75, 0.90)


def best_score(share, voxels, classes, vessel):
    """The score p that solves the equation above. The left side rises with p from minus to plus infinity, so there is one solution."""
    pull = voxels * (2 * share - 1) / (2 * classes * vessel)
    return brentq(lambda p: p - share - pull * p * (1 - p), 0.0, 1.0)


def expected_loss(p, share, patch, batch, classes, vessel, unsure, pooled=True):
    """Expected loss of a batch in which every patch holds `vessel` voxels of the vessel, `unsure` of them labeled in a share of the cases.

    `pooled` is the setting batch_dice of nnU-Net: the Dice score of the whole batch, or the mean of the scores of its patches."""
    sure, patches = vessel - unsure, batch if pooled else 1
    entropy = -unsure / patch * (share * np.log(p) + (1 - share) * np.log1p(-p))
    labeled = np.arange(patches + 1)                       # in how many of the patches the label holds the voxels
    dice = (2 * (patches * sure + labeled * unsure * p) + SMOOTH) / (2 * patches * sure + labeled * unsure + patches * unsure * p + SMOOTH)
    return entropy - binom.pmf(labeled, patches, share) @ dice / classes


def lowest_loss(share, **setting):
    """The score at the minimum of the whole loss."""
    found = minimize_scalar(lambda z: expected_loss(expit(z), share, **setting), bounds=(-15, 15), method="bounded", options={"xatol": 1e-9})
    return float(expit(found.x))


def table(vessel_mm3, unsure_mm3):
    rows = []
    for name, s in SETTINGS.items():
        patch, vessel, unsure = int(np.prod(s["patch"])), vessel_mm3 / VOXEL_MM3, unsure_mm3 / VOXEL_MM3
        for share in SHARES:
            whole = [lowest_loss(share, patch=patch, batch=s["batch"], classes=s["classes"], vessel=vessel, unsure=unsure, pooled=k) for k in (True, False)]
            rows.append({"network": name, "share": share, "score": best_score(share, s["batch"] * patch, s["classes"], s["batch"] * vessel), "score_whole_loss": whole[0], "score_whole_loss_by_patch": whole[1],
                         "score_cross_entropy": share, "patch_voxels": patch, "batch": s["batch"], "classes": s["classes"], "vessel_voxels": vessel, "unsure_voxels": unsure})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cuts", required=True, help="the volumes of the labels and of the cuts (paired_analyses.py)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    d = pd.read_csv(args.cuts)
    d = d[d.label.eq("inferior_vena_cava")].set_index("quantity")["median"]
    out = table(d["label_mm3"], d["removed_mm3"])
    out.to_csv(args.out, index=False)
    print(out[["network", "share", "score", "score_whole_loss", "score_whole_loss_by_patch"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
