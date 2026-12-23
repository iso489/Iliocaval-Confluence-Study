#!/usr/bin/env python3
"""Tables of the diameter with a reference vena cava label, and of the junctions in the released annotations.

    python network_analyses.py --reference JSONL --annotations JSONL --out OUTDIR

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
SOURCES = ("predicted", "reference", "both")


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
    parser.add_argument("--reference")
    parser.add_argument("--annotations")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = pathlib.Path(args.out)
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
