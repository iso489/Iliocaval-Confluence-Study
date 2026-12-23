#!/usr/bin/env python3
"""Source data of the charts as one workbook.

    python source_data.py --examinations EX --sampling CSV --out Source_Data.xlsx

Every sheet is computed from the per-examination tables, so it can be compared with the figure and with the text.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyse as AN  # noqa: E402
import boundary_statistics as RS  # noqa: E402

ORDER = ["direct", "right_iliac_mediated", "disconnected"]
NAMES = {"direct": "Direct", "right_iliac_mediated": "Right-iliac-mediated", "disconnected": "Disconnected"}
KEY = ["cohort", "case"]


def figure_2d(m):
    t = pd.crosstab(m.cohort, m.native_class26).loc[list(AN.COHORTS), ORDER]
    t.loc["All"] = t.sum()
    out = t.rename(columns=NAMES)
    out.insert(0, "Examinations", t.sum(axis=1))
    for key in ORDER:
        out[f"{NAMES[key]}, %"] = 100 * t[key] / t.sum(axis=1)
    return out.rename_axis("Cohort").reset_index()


def figure_4b(s):
    """Percentage disconnected by interval; a sample that lost a label counts as connected (lower bound), as in the figure."""
    rows = []
    for column, rule in (("class26", "faces, edges, corners (26-connectivity)"), ("class6", "faces only (6-connectivity)")):
        base = s.drop_duplicates(KEY).reset_index(drop=True)
        before = base[f"baseline_{column}"].eq("disconnected")
        rows.append({"Neighbors": rule, "Slice interval, mm": "native, 1.5 or less", "Examinations": len(base), "Disconnected, %": 100 * before.mean()})
        for interval, part in s.groupby("target_spacing_mm"):
            part = part.assign(after=part[f"fixed_{column}"].eq("disconnected") & part.primary_label_lost.eq(0), before=part[f"baseline_{column}"].eq("disconnected"))
            e = part.groupby(KEY + ["participant"], as_index=False)[["before", "after"]].mean()
            c = RS.change(e, e.before, e.after)
            rows.append({"Neighbors": rule, "Slice interval, mm": f"{interval:g}", "Examinations": len(e), "Disconnected, %": 100 * e.after.mean(),
                         "Change from native, percentage points": c["pct"], "95% CI of the change, lower": c["lo"], "95% CI of the change, upper": c["hi"]})
    return pd.DataFrame(rows)


def figure_4c(s):
    d = s[s.baseline_class26.eq("disconnected")].assign(joined=lambda x: x.fixed_class26.ne("disconnected") | x.primary_label_lost.ne(0))
    e = d.groupby(KEY + ["target_spacing_mm"], as_index=False).joined.sum()
    e["group"] = pd.cut(e.joined, [-1, 0, 3, 4], labels=["no offset", "1 to 3 offsets", "all 4 offsets"])
    t = pd.crosstab(e.target_spacing_mm, e.group)
    out = t.copy()
    for c in t.columns:
        out[f"{c}, %"] = 100 * t[c] / t.sum(axis=1)
    return out.rename_axis("Slice interval, mm").reset_index()


def figure_5c(m):
    t = pd.crosstab(m.inference_class26, m.native_class26).reindex(index=ORDER, columns=ORDER, fill_value=0)
    t.index = [f"Inference grid: {NAMES[k]}" for k in t.index]
    t.columns = [f"Native grid: {NAMES[k]}" for k in t.columns]
    return t.rename_axis("Class").reset_index()


def figure_5d(m):
    rows = []
    for cohort in (*AN.COHORTS, "All"):
        part = m if cohort == "All" else m[m.cohort.eq(cohort)]
        for name, low, high in (("all", 0, 99), ("1.5 mm or less", 0, 1.501), ("more than 1.5 to 3 mm", 1.501, 3.001), ("more than 3 mm", 3.001, 99)):
            k = part[(part.native_interval_mm > low) & (part.native_interval_mm <= high)]
            if len(k):
                rows.append({"Cohort": cohort, "Native slice interval": name, "Examinations": len(k), "Disconnected on the inference grid, %": 100 * k.inference_disc.mean(),
                             "Disconnected on the native grid, %": 100 * k.native_disc.mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "sampling", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    _, m = AN.load(args.examinations)
    s = pd.read_csv(args.sampling)
    sheets = {"Figure 2D": figure_2d(m), "Figure 4B": figure_4b(s), "Figure 4C": figure_4c(s), "Figure 5C": figure_5c(m), "Figure 5D": figure_5d(m)}
    with pd.ExcelWriter(args.out, engine="openpyxl") as book:
        for name, table in sheets.items():
            table.to_excel(book, sheet_name=name, index=False)
            sheet = book.sheets[name]
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = max(12, min(46, max(len(str(c.value)) for c in column if c.value is not None) + 2))
                for cell in column[1:]:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0"
    for name, table in sheets.items():
        print(f"== {name}\n{table.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
