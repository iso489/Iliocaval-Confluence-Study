#!/usr/bin/env python3
"""One row per examination from the per-examination records of examination_measures.py.

    python build_tables.py --measures DIR --out examinations.csv.gz

Every derived quantity is defined once, here. Missing values stay missing, with the reason in a column of its own.
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib

import numpy as np
import pandas as pd

GRIDS = ("native", "inference")
REACH_MM = 60.0           # the common iliac part of the left label, along the centerline
NEAR_MM = 20.0            # on each side of the junction
STEP_MM = 1.0             # step of the stored profiles


def median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else np.nan


def attenuation(record):
    a = record["attenuation"]
    core, organs = a["core"], a["organs"]
    out = {}
    for short, name in (("ivc", "inferior_vena_cava"), ("lciv", "iliac_vena_left"), ("rciv", "iliac_vena_right"), ("aorta", "aorta")):
        c = core.get(name) or {}
        out[f"{short}_core_hu"] = c.get("median") if c.get("n") else np.nan
        out[f"{short}_core_sd"] = c.get("sd") if c.get("n") else np.nan
        out[f"{short}_core_n"] = c.get("n", 0)
        out[f"{short}_whole_hu"] = (organs.get(name) or {}).get("median")
    for name in ("portal_vein_and_splenic_vein", "liver", "spleen"):
        out[f"{name}_hu"] = (organs.get(name) or {}).get("median")
    out["muscle_hu"] = median([(organs.get(f"iliopsoas_{s}") or {}).get("median") for s in ("left", "right")])
    out["vein_core_hu"] = np.nanmin([out["ivc_core_hu"], out["lciv_core_hu"]]) if np.isfinite(
        [out["ivc_core_hu"], out["lciv_core_hu"]]).all() else np.nan
    return out


def narrowing(center):
    """The diameter profile across the iliocaval junction, as a diameter reduction in percent.

    reference   the median diameter of the left iliac label 20 to 60 mm beyond the junction
    minimum     the smallest diameter from 20 mm above the end of the caval label to 20 mm below the
                start of the left iliac label (it covers the right iliac part of a mediated path)
    beyond      the same reduction within the reference part, away from every label boundary
    offset      distance of that minimum from the nearest change of label along the path
    The junction is the last point of the path outside the left iliac label.
    """
    profile = center.get("profile")
    if not center.get("path") or not profile:
        return {}
    s, d, label = (np.asarray(profile[k], float) for k in ("s_mm", "d_mm", "label"))
    left = label == 2
    if not left.any() or left.all():
        return {}
    changes = np.flatnonzero(np.diff(label) != 0)
    first = s[np.flatnonzero(label != 1)[0]]
    junction = s[np.flatnonzero(~left)[-1]]
    near = (s >= first - NEAR_MM) & (s <= junction + NEAR_MM)
    beyond = left & (s - junction > NEAR_MM) & (s - junction <= REACH_MM)
    reference = float(np.median(d[beyond])) if beyond.sum() >= 10 else np.nan
    k = np.flatnonzero(near)[np.argmin(d[near])]
    whole = np.flatnonzero(s <= junction + REACH_MM)
    lowest = whole[np.argmin(d[whole])]
    return {"junction_s_mm": float(junction), "reference_d_mm": reference, "minimum_d_mm": float(d[k]),
            "minimum_to_label_change_mm": float(np.abs(s[changes] + STEP_MM / 2 - s[k]).min()),
            "lowest_to_label_change_mm": float(np.abs(s[changes] + STEP_MM / 2 - s[lowest]).min()),
            "narrowing_pct": 100 * (1 - d[k] / reference),
            "narrowing_beyond_pct": 100 * (1 - d[beyond].min() / reference) if beyond.sum() >= 10 else np.nan}


def corridor(grid):
    """Median attenuation in the gap, beside it, and across a real contact, against vein, muscle and fat."""
    out = {}
    c = grid.get("corridor") or {}
    hu = [v for v in c.get("hu_all") or [] if v is not None]
    if hu:
        controls = [float(np.median(v)) for v in c.get("hu_controls") or [] if v]
        out.update(corridor_n=len(hu), corridor_hu=float(np.median(hu)), corridor_controls=json.dumps(controls))
    contact = [v for v in grid.get("contact_hu") or [] if v is not None]
    if contact:
        out["contact_hu"] = float(np.median(contact))
    return out


def one(record):
    base = {k: record[k] for k in ("cohort", "case", "participant", "mask_case")}
    base.update(attenuation(record))
    for name, lv in (record.get("levels") or {}).items():
        base[f"level_{name}_z"] = lv["z"]
    for grid in GRIDS:
        g = record[grid]
        p = f"{grid}_"
        base[p + "interval_mm"] = g["spacing"][2]
        for name, short in (("inferior_vena_cava", "ivc"), ("iliac_vena_left", "lciv"), ("iliac_vena_right", "rciv")):
            base[p + short + "_voxels"] = g["voxels"][name]
        for key in ("class26", "class6", "dominant_gap_mm", "whole_gap_mm", "bridging_gap_mm", "n_pieces", "dominant_orientation", "join_z"):
            base[p + key] = g.get(key)
        for name, z in (g.get("label_z_range") or {}).items():
            base[p + f"{name}_low_z"], base[p + f"{name}_high_z"] = z if z else (np.nan, np.nan)
        for name, r in (g.get("repair") or {}).items():
            for key in ("linked", "added_fraction_of_union", "added_other_label", "added_fat"):
                base[p + f"{name}_{key}"] = r.get(key)
        for name, j in (g.get("junctions") or {}).items():
            base[p + f"{name}_linked"] = j.get("linked")
            base[p + f"{name}_gap_mm"] = j.get("gap_mm")
            base[p + f"{name}_complete"] = bool(j.get("n_first") and j.get("n_second") and not j.get("second_touches_border"))
        center = g.get("centerline") or {}
        for key in ("path", "length_mm", "straight_mm", "mm_in_rciv", "min_inside_radius_mm", "bottleneck_radius_mm", "lciv_extent_mm"):
            base[p + "cl_" + key] = center.get(key)
        for key, value in narrowing(center).items():
            base[p + key] = value
        for key, value in corridor(g).items():
            base[p + key] = value
    return base


def known_truth_rows(record):
    truth = record["inference"].get("known_truth") or {"eligible": False}
    for row in truth["records"] if truth["eligible"] else []:
        yield {"cohort": record["cohort"], "case": record["case"], "participant": record["participant"], **row}


def read(folder):
    records = []
    for path in sorted(glob.glob(str(pathlib.Path(folder) / "*.jsonl*"))):
        for line in open(path):
            if line.strip():
                records.append(json.loads(line))
    latest = {}
    for r in records:                        # a repeated examination replaces its failed attempt, never a good one
        key = (r["cohort"], r["case"])
        if key not in latest or latest[key]["status"] != "ok":
            latest[key] = r
    return list(latest.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measures", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--known-truth", required=True)
    args = parser.parse_args()
    records = read(args.measures)
    bad = [r for r in records if r["status"] != "ok"]
    if bad:
        raise SystemExit(f"{len(bad)} failed examinations, for example {bad[0]['cohort']} {bad[0]['case']}: {bad[0]['error']}")
    frame = pd.DataFrame([one(r) for r in records]).sort_values(["cohort", "case"])
    frame.to_csv(args.out, index=False, float_format="%.6g")
    truth = pd.DataFrame([row for r in records for row in known_truth_rows(r)])
    truth.to_csv(args.known_truth, index=False, float_format="%.6g")
    print(f"{len(frame)} examinations; {truth[['cohort', 'case']].drop_duplicates().shape[0]} in the cut experiment, {len(truth)} rows")


if __name__ == "__main__":
    main()
