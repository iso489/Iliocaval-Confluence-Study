#!/usr/bin/env python3
"""The diameter measurement at the junctions of the upper body, summarized.

    python confluence_tables.py --examinations examinations.csv.gz --cohorts DIR --released released.jsonl
                                [--labels v3.jsonl] --out DIR

Reads the records of other_confluences.py and writes other_confluences.csv: for every junction and every source of labels,
the examinations that have both labels, the share without a path, the distal diameter, the narrowing, the share above 50%,
and the share whose narrowest point lies within 3 mm of a change of label. The last rows compare the narrowing of the left
iliac vein with that of each junction in the examinations that have both.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import boundary_statistics as RS

KEY = ["cohort", "case"]
NEAR_MM = 3.0
COLUMNS = ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "narrowing_beyond_pct", "lowest_to_label_change_mm")


def records(path):
    files = sorted(pathlib.Path(path).glob("cohorts_*.jsonl")) if pathlib.Path(path).is_dir() else [pathlib.Path(path)]
    rows = [json.loads(line) for f in files for line in open(f)]
    bad = [(r["cohort"], r["case"]) for r in rows if r["status"] != "ok"]
    if bad or len({(r["cohort"], r["case"]) for r in rows}) != len(rows):
        raise ValueError(f"{path}: {len(bad)} failed or repeated examinations, first {bad[:3]}")
    return rows


def frame(rows, source):
    out = []
    for r in rows:
        for vessel, v in r[source].items():
            out.append({"cohort": r["cohort"], "case": r["case"], "participant": r.get("participant", f"{r['cohort']}:{r['case']}"), "vessel": vessel,
                        "both_labels": v["status"] == "measured", "path": v.get("path"), **{c: v.get(c) for c in COLUMNS}})
    d = pd.DataFrame(out)
    d[list(COLUMNS)] = d[list(COLUMNS)].astype(float)
    return d


def summarize(d, source):
    rows = []
    for vessel, v in d[d.both_labels].groupby("vessel", sort=False):
        v = v.reset_index(drop=True)
        known, base = v[v.narrowing_pct.notna()].reset_index(drop=True), {"vessel": vessel, "source": source}
        rows += [{**base, "quantity": "no path", **RS.rate(v, v.path.ne(True))},
                 {**base, "quantity": "no path or narrowing above 50 percent", **RS.rate(v, v.path.ne(True) | (v.narrowing_pct > 50))}]
        if len(known) < 10:
            continue
        rows += [{**base, "quantity": c, **RS.median(known, c)} for c in ("reference_d_mm", "minimum_d_mm", "narrowing_pct")]
        rows += [{**base, "quantity": "narrowing above 50 percent", **RS.rate(known, known.narrowing_pct > 50)},
                 {**base, "quantity": "narrowest point within 3 mm of a label boundary", **RS.rate(known, known.lowest_to_label_change_mm <= NEAR_MM)}]
    return rows


def against_the_left_iliac_vein(d, left, source):
    """Paired difference, left iliac vein minus the other junction, in the examinations with a narrowing at both."""
    rows = []
    for vessel, v in d.groupby("vessel", sort=False):
        both = v[KEY + ["participant", "narrowing_pct"]].merge(left, on=KEY, validate="one_to_one").dropna(subset=["narrowing_pct", "left"]).reset_index(drop=True)
        if len(both) >= 20:
            both["difference"] = both.left - both.narrowing_pct
            base = {"vessel": vessel, "source": source}
            rows += [{**base, "quantity": "left iliac vein minus this junction, same examinations", **RS.paired_median(both, "difference")},
                     {**base, "quantity": "narrowing_pct, left iliac vein, same examinations", **RS.median(both, "left")},
                     {**base, "quantity": "narrowing_pct, same examinations", **RS.median(both, "narrowing_pct")}]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "cohorts", "released", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--labels")
    args = parser.parse_args(argv)
    m = pd.read_csv(args.examinations, low_memory=False)
    cohorts, released = records(args.cohorts), records(args.released)
    absent = set(zip(m.cohort, m.case)) - {(r["cohort"], r["case"]) for r in cohorts}
    if absent:
        raise ValueError(f"{len(absent)} examinations have no record, first {sorted(absent)[:3]}")
    rows = []
    for grid in ("native", "inference"):
        d = frame(cohorts, grid)
        rows += summarize(d, grid) + against_the_left_iliac_vein(d, m[KEY + [f"{grid}_narrowing_pct"]].rename(columns={f"{grid}_narrowing_pct": "left"}), grid)
    for source in ("annotation", "prediction"):
        rows += summarize(frame(released, source), source)
    if args.labels:
        people = dict(zip(zip(m.cohort, m.case), m.participant))
        rows += summarize(frame([{**r, "participant": people[r["cohort"], r["case"]]} for r in records(args.labels)], "inference"), "version 3")
    table = pd.DataFrame(rows)
    table.to_csv(pathlib.Path(args.out) / "other_confluences.csv", index=False, float_format="%.10g")
    print(table[table.quantity.isin(["no path", "narrowing_pct", "narrowing above 50 percent"])][["vessel", "source", "quantity", "n", "pct", "median"]].to_string())


if __name__ == "__main__":
    main()
