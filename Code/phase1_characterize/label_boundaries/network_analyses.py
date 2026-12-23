#!/usr/bin/env python3
"""Tables of what the network assigned to the gap, and of the diameter with a reference vena cava label.

    python network_analyses.py --examinations EX --scores DIR --reference JSONL --annotations JSONL --out OUTDIR

scores.csv                  class scores of the cardiac network inside the gap, from the records of gap_scores.py
reference_measurement.csv   path and apparent narrowing in AMOS with the predicted vena cava label, with the reference
                            label in its place, and with both, from the records of reference_measurement.py
annotation_junctions.csv    the junctions in the released annotations, from the records of annotation_junctions.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import further_analyses as FA  # noqa: E402

AN, RS, KEY = FA.AN, FA.RS, FA.KEY
THRESHOLDS = ("0.5", "0.3", "0.2", "0.1", "0.05", "0.01")
SOURCES = ("predicted", "reference", "both")


def flat(record):
    """One row of numbers from one record of gap_scores.py; the four shifted controls are averaged over their voxels."""
    row = {k: record.get(k) for k in KEY + ["class26", "merged_joined", "merged_added", "bottleneck", "bridging_gap_mm", "voxels_that_differ"]}
    for t in THRESHOLDS:
        value = record.get("threshold", {}).get(t, {})
        row[f"joined_{t}"], row[f"added_{t}"] = value.get("joined"), value.get("added")
    sites = {"gap": [record.get("gap", {"n": 0})], "beside": record.get("beside", []), "contact": [record.get("contact", {"n": 0})]}
    for site, parts in sites.items():
        n = sum(p["n"] for p in parts)
        for key in ("background", "vein", "other", "won_by_background", "won_by_other", "background_at_least_90", "merged_vein"):
            row[f"{site}_{key}"] = sum(p["n"] * p[key] for p in parts if p["n"]) / n if n else np.nan
    return row


def read_scores(folder):
    rows = [json.loads(line) for path in sorted(pathlib.Path(folder).glob("*.jsonl")) for line in open(path)]
    bad = [r["case"] for r in rows if r["status"] != "ok"]
    if bad:
        raise ValueError(f"failed examinations: {bad[:5]}")
    frame = pd.DataFrame([flat(r) for r in rows])
    if frame.duplicated(KEY).any():
        raise ValueError("an examination was processed twice")
    return frame


def scores(m, s):
    """m: the measurable examinations; s: one row per examination from read_scores. All on the inference grid."""
    x = m.merge(s, on=KEY, how="left", validate="one_to_one", suffixes=("", "_scores"))
    if x.class26.isna().any():
        raise ValueError(f"{int(x.class26.isna().sum())} measurable examinations have no scores")
    rows = [{"quantity": "same class as the standard run", "group": "All", **RS.rate(x, x.class26 == x.inference_class26)}]
    opened = x[x.class26.eq("disconnected")].reset_index(drop=True)
    low, high = FA.limits(opened)
    hu = opened.inference_corridor_hu
    groups = {"disconnected": np.ones(len(opened), bool), "adequately opacified": opened.vein_core_hu >= 100,
              "gap has the attenuation of the vein": opened.distinct & (hu >= low) & (hu <= high),
              "bridging gap of 3 mm or less": opened.bridging_gap_mm <= 3 + 1e-3, "bridging gap above 3 mm": opened.bridging_gap_mm > 3 + 1e-3,
              **{cohort: opened.cohort.eq(cohort) for cohort in AN.COHORTS}}
    for name, chosen in groups.items():
        part = opened[np.asarray(chosen)].reset_index(drop=True)
        if part.empty:
            continue

        def add(quantity, value):
            rows.append({"quantity": quantity, "group": name, **RS.rate(part, value.astype(bool))})  # noqa: B023

        def middle(quantity, column, scale=100.0):
            rows.append({"quantity": quantity, "group": name, **RS.median(part.assign(value=scale * part[column].astype(float)), "value")})  # noqa: B023

        add("joined when the vein scores are added", part.merged_joined)
        for t in THRESHOLDS:
            add(f"joined at a vein score of at least {t}", part[f"joined_{t}"])
            middle(f"volume added at a vein score of at least {t}, percent", f"added_{t}")
        add("best route has a vein score below 0.1", part.bottleneck < 0.1)
        add("best route has a vein score below 0.01", part.bottleneck < 0.01)
        middle("vein score of the weakest point of the best route, percent", "bottleneck")
        add("background won most of the gap", part.gap_won_by_background > 0.5)
        add("another structure won most of the gap", part.gap_won_by_other > 0.5)
        add("background score of at least 0.9 in most of the gap", part.gap_background_at_least_90 > 0.5)
        for key in ("background", "vein", "other"):
            middle(f"mean {key} score in the gap, percent", f"gap_{key}")
        for key in ("background", "vein"):
            middle(f"mean {key} score beside the gap, percent", f"beside_{key}")
    contact = x[x.contact_vein.notna()].assign(value=lambda d: 100 * d.contact_vein)
    rows.append({"quantity": "mean vein score at the contact, percent", "group": "directly connected", **RS.median(contact.reset_index(drop=True), "value")})
    return pd.DataFrame(rows)


def reference_measurement(records):
    """records: list of the JSON rows of reference_measurement.py (one examination per participant)."""
    bad = [r["case"] for r in records if r["status"] != "ok"]
    if bad:
        raise ValueError(f"failed examinations: {bad[:5]}")
    base = pd.DataFrame([{k: r[k] for k in KEY} for r in records]).assign(participant=lambda d: d.cohort + ":" + d.case)
    for source in SOURCES:
        for key in ("path", "narrowing_pct", "minimum_d_mm", "reference_d_mm", "lowest_to_label_change_mm"):
            base[f"{source}_{key}"] = [r[source].get(key) for r in records]
        base[f"{source}_path"] = base[f"{source}_path"].eq(True)
        for key in ("narrowing_pct", "minimum_d_mm", "reference_d_mm", "lowest_to_label_change_mm"):
            base[f"{source}_{key}"] = pd.to_numeric(base[f"{source}_{key}"])
    rows = []
    for source in SOURCES:
        rows.append({"quantity": "no path", "source": source, **RS.rate(base, ~base[f"{source}_path"])})
        part = base[base[f"{source}_narrowing_pct"].notna()].reset_index(drop=True)
        rows.append({"quantity": "apparent narrowing", "source": source, **RS.median(part, f"{source}_narrowing_pct")})
        rows.append({"quantity": "smallest diameter", "source": source, **RS.median(part, f"{source}_minimum_d_mm")})
        rows.append({"quantity": "narrowing above 50 percent", "source": source, **RS.rate(part, part[f"{source}_narrowing_pct"] > 50)})
        rows.append({"quantity": "no path or narrowing above 50 percent", "source": source,
                     **RS.rate(base, ~base[f"{source}_path"] | (base[f"{source}_narrowing_pct"] > 50))})
    suspect = base.predicted_path & (base.predicted_narrowing_pct > 50) & (base.predicted_lowest_to_label_change_mm <= 3)
    for source in SOURCES[1:]:                                  # what becomes of a mask that the check flags for its narrowing
        part = base[suspect & base[f"{source}_narrowing_pct"].notna()].reset_index(drop=True)
        rows.append({"quantity": "flagged with the predicted label, narrowing of 50 percent or less with this label", "source": source, **RS.rate(part, part[f"{source}_narrowing_pct"] <= 50)})
    for source in SOURCES[1:]:
        both = base[base.predicted_narrowing_pct.notna() & base[f"{source}_narrowing_pct"].notna()].reset_index(drop=True)
        both["change"] = both[f"{source}_narrowing_pct"] - both.predicted_narrowing_pct
        rows.append({"quantity": "change of narrowing, same examinations", "source": f"{source} minus predicted", **RS.paired_median(both, "change")})
        for which in ("predicted", source):
            rows.append({"quantity": f"narrowing, same examinations as {source}", "source": which, **RS.median(both, f"{which}_narrowing_pct")})
            rows.append({"quantity": f"smallest diameter, same examinations as {source}", "source": which, **RS.median(both, f"{which}_minimum_d_mm")})
            rows.append({"quantity": f"diameter farther along, same examinations as {source}", "source": which, **RS.median(both, f"{which}_reference_d_mm")})
            rows.append({"quantity": f"narrowing above 50 percent, same examinations as {source}", "source": which, **RS.rate(both, both[f"{which}_narrowing_pct"] > 50)})
    return pd.DataFrame(rows)


def annotation_junctions(records):
    """records: list of the JSON rows of annotation_junctions.py. The rule for a usable junction is that of build_tables.py."""
    bad = [r["case"] for r in records if r["status"] != "ok"]
    if bad:
        raise ValueError(f"failed cases: {bad[:5]}")
    base = pd.DataFrame([{k: r[k] for k in KEY + ["class26"]} for r in records]).assign(participant=lambda d: d.case)
    if base.case.duplicated().any():
        raise ValueError("a case was read twice")
    vein = base[base.class26.ne("nonmeasurable")].reset_index(drop=True)
    rows = [{"junction": "IVC to left iliac vein", **RS.rate(vein, vein.class26.eq("disconnected"))}]
    for name, text in AN.JUNCTIONS.items():
        j = [r["junctions"][name] for r in records]
        usable = np.array([bool(x["n_first"] and x["n_second"] and not x["second_touches_border"]) for x in j])
        apart = np.array([x.get("linked") is False for x in j])
        ok = base[usable].reset_index(drop=True)
        rows.append({"junction": text, **RS.rate(ok, apart[usable])})
        both = usable & base.class26.ne("nonmeasurable").to_numpy()
        part = base[both].reset_index(drop=True)
        rows.append({"junction": f"IVC to left iliac vein minus {text}", **RS.change(part, apart[both], part.class26.eq("disconnected"))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examinations", required=True)
    parser.add_argument("--scores")
    parser.add_argument("--reference")
    parser.add_argument("--annotations")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    if args.scores:
        _, m = AN.load(args.examinations)
        table = scores(m, read_scores(args.scores))
        table.to_csv(out / "scores.csv", index=False, float_format="%.10g")
        print("wrote scores", len(table))
    if args.reference:
        table = reference_measurement([json.loads(line) for line in open(args.reference)])
        table.to_csv(out / "reference_measurement.csv", index=False, float_format="%.10g")
        print("wrote reference_measurement", len(table))
    if args.annotations:
        table = annotation_junctions([json.loads(line) for line in open(args.annotations)])
        table.to_csv(out / "annotation_junctions.csv", index=False, float_format="%.10g")
        print("wrote annotation_junctions", len(table))


if __name__ == "__main__":
    main()
