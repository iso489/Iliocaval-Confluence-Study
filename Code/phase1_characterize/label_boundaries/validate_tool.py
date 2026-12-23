#!/usr/bin/env python3
"""Compares the public program label_continuity.py with the results of the analysis on the same inference-grid masks.

    python validate_tool.py --tool tool.csv --examinations ex.csv.gz --structures DIR --arteries DIR --right-vein DIR --out tool_agreement.csv
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

KEY = ["cohort", "case"]


def records(folder):
    return [json.loads(line) for p in sorted(pathlib.Path(folder).glob("*.jsonl")) for line in open(p) if line.strip()]


def agreement(rows, pair, what, a, b, tolerance=None):
    """One row of the table: how many masks can be compared, and in how many the two results are the same."""
    keep = a.notna() & b.notna()
    same = (a[keep] == b[keep]) if tolerance is None else (a[keep] - b[keep]).abs() <= tolerance
    rows.append({"pair": pair, "quantity": what, "events": int(same.sum()), "n": int(keep.sum()), "pct": 100 * same.mean(),
                 "only_one": int((a.notna() != b.notna()).sum()), "largest_difference": np.nan if tolerance is None else float((a[keep] - b[keep]).abs().max())})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tool", "examinations", "structures", "arteries", "right-vein", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    tool = pd.read_csv(args.tool)
    tool[KEY] = tool["mask"].str.split("/", expand=True)
    tool["pair"] = tool["first"] + " to " + tool["second"]
    masks = tool.drop_duplicates(KEY)
    print(len(tool), "rows,", len(masks), "masks; status:", tool.status.value_counts().to_dict())
    ex, rows = pd.read_csv(args.examinations), []
    if set(map(tuple, masks[KEY].to_numpy())) != set(map(tuple, ex[KEY].to_numpy())):
        raise ValueError("the tool and the article cover different examinations")
    # the left iliac vein, all four results
    left = ex.merge(tool[tool.pair == "inferior_vena_cava to iliac_vena_left"], on=KEY, validate="one_to_one")
    left = left[left.status != "absent"]
    name = "inferior_vena_cava to iliac_vena_left"
    agreement(rows, name, "joined or apart", left.status.eq("apart"), left.inference_class26.eq("disconnected").where(left.inference_class26.notna()))
    agreement(rows, name, "joined without the third label", left.direct.eq("yes"), left.inference_class26.eq("direct").where(left.inference_class26.notna()))
    agreement(rows, name, "gap", left.gap_mm, left.inference_bridging_gap_mm.fillna(0).where(left.inference_class26.notna()), 0.006)
    agreement(rows, name, "narrowing", left.narrowing_pct, left.inference_narrowing_pct, 0.5)
    flagged = left.inference_class26.eq("disconnected") | (left.inference_narrowing_pct.gt(50) & left.inference_lowest_to_label_change_mm.le(3))
    known = left.inference_class26.eq("disconnected") | left.inference_narrowing_pct.notna()
    agreement(rows, name, "flag", left.flag.eq("review").where(known), flagged.where(known))
    # the two control vessels
    for folder, pair in ((args.arteries, "aorta to iliac_artery_left"), (args.right_vein, "inferior_vena_cava to iliac_vena_right")):
        art = pd.DataFrame([{**{k: r[k] for k in KEY}, "path": (r.get("inference") or {}).get("path"), "narrowing": (r.get("inference") or {}).get("narrowing_pct")} for r in records(folder)])
        d = art.merge(tool[(tool.pair == pair) & (tool.status != "absent")], on=KEY, validate="one_to_one")
        agreement(rows, pair, "path", d.status.eq("joined"), d.path)
        agreement(rows, pair, "narrowing", d.narrowing_pct, d.narrowing.astype(float), 0.5)
    # the other junctions
    # the survey counts direct contact only; the program also accepts a path through a third label, and names direct contact in its own column
    long = pd.DataFrame([{**{k: r[k] for k in KEY}, "pair": pair, "linked": v.get("linked")} for r in records(args.structures) if r.get("junctions") for pair, v in r["junctions"].items()])
    d = long.merge(tool[tool.status.isin(["joined", "apart"])], on=[*KEY, "pair"], validate="one_to_one")
    for pair, part in d.groupby("pair"):
        agreement(rows, pair, "direct contact, survey", part.direct.eq("yes"), part.linked)
    agreement(rows, "all 21 pairs", "direct contact, survey", d.direct.eq("yes"), d.linked)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
