#!/usr/bin/env python3
"""The change of every main result between the inference grid and the native grid, and the narrowing in each subgroup.

    python outcomes.py --examinations ex.csv.gz --arterial DIR --right-vein DIR --out OUTDIR      writes outcomes.csv

Levels are those of controls.csv. Changes are inference grid minus native grid in the same examinations.
"""
from __future__ import annotations

import argparse
import pathlib

import analyse as AN
import pandas as pd
import boundary_statistics as RS
import supporting as SU

KEY = ["cohort", "case"]
VALUES = ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "narrowing_beyond_pct")


def changes(vessels):
    rows = []
    for name, v in vessels.items():
        a, b = (v[v.grid.eq(g)] for g in ("native", "inference"))
        d = a.merge(b, on=[*KEY, "participant"], suffixes=("_native", "_inference"))
        def add(quantity, value):
            rows.append({"vessel": name, "group": "All", "quantity": quantity, **value})  # noqa: B023
        none = [d[f"path_{g}"].ne(True) for g in ("native", "inference")]
        severe = [d[f"narrowing_pct_{g}"] > 50 for g in ("native", "inference")]
        add("no path", RS.change(d, none[0], none[1]))
        add("no path or narrowing above 50 percent", RS.change(d, none[0] | severe[0], none[1] | severe[1]))
        both = d[d.narrowing_pct_native.notna() & d.narrowing_pct_inference.notna()].reset_index(drop=True)
        add("narrowing above 50 percent", RS.change(both, both.narrowing_pct_native > 50, both.narrowing_pct_inference > 50))
        near = [pd.to_numeric(both[f"lowest_to_label_change_mm_{g}"], errors="coerce") for g in ("native", "inference")]
        known = near[0].notna() & near[1].notna()
        q = both[known].reset_index(drop=True)
        add("narrowest point within 3 mm of a label boundary", RS.change(q, (near[0][known] <= 3).reset_index(drop=True), (near[1][known] <= 3).reset_index(drop=True)))
        for column in VALUES:
            if f"{column}_native" not in d:
                continue
            both[f"change_{column}"] = both[f"{column}_inference"] - both[f"{column}_native"]
            pair = both[both[f"change_{column}"].notna()].reset_index(drop=True)
            add(column, RS.paired_median(pair, f"change_{column}"))
    return rows


def subgroups(m):
    rows = []
    for name, part in AN.subsets(m):
        part = part.reset_index(drop=True)
        for g in AN.GRIDS:
            narrowing = part[f"{g}_narrowing_pct"]
            k = part[narrowing.notna()].reset_index(drop=True)
            base = {"vessel": "left iliac vein", "group": name}
            rows.append({**base, "quantity": f"narrowing, {g} grid", **RS.median(k, f"{g}_narrowing_pct")})
            rows.append({**base, "quantity": f"no path or narrowing above 50 percent, {g} grid", **RS.rate(part, part[f"{g}_disc"] | (narrowing > 50))})
            gap = part[part[f"{g}_disc"]].reset_index(drop=True)
            rows.append({**base, "quantity": f"bridging gap above 30 mm, {g} grid", **RS.rate(gap, gap[f"{g}_bridging_gap_mm"] > 30)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("examinations", "arterial", "right-vein", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    _, m = AN.load(args.examinations)
    vessels = SU.vessel_frames(m, {"left iliac artery": args.arterial, "right iliac vein": args.right_vein})
    pd.DataFrame(changes(vessels) + subgroups(m)).to_csv(pathlib.Path(args.out) / "outcomes.csv", index=False)


if __name__ == "__main__":
    main()
