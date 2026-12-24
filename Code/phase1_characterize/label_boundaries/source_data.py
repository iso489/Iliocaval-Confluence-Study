#!/usr/bin/env python3
"""Source data of the charts as one workbook, one sheet per panel.

    python source_data.py --places PLACES.json --out Source_Data.xlsx

PLACES.json names the result tables and the measurements (see figure_data.py). Every panel is read from figure_data.py,
from which the figures are drawn, after its numbers have been compared with the result tables that the text cites.
The last sheets hold results that the text cites and no figure or table shows in full.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyse as AN  # noqa: E402
import boundary_statistics as RS  # noqa: E402

ORDER = ["direct", "right_iliac_mediated", "disconnected"]
NAMES = {"direct": "Direct", "right_iliac_mediated": "Right-iliac-mediated", "disconnected": "Disconnected"}
KEY = ["cohort", "case"]


def figure_2d(m, grid="native"):
    t = pd.crosstab(m.cohort, m[f"{grid}_class26"]).loc[list(AN.COHORTS), ORDER]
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
                row = {"Cohort": cohort, "Native slice interval": name, "Examinations": len(k)}
                for grid in ("inference", "native"):
                    r = RS.rate(k.reset_index(drop=True), k[f"{grid}_disc"].reset_index(drop=True))
                    row.update({f"Disconnected on the {grid} grid, %": r["pct"], f"95% CI on the {grid} grid, lower": r["lo"], f"95% CI on the {grid} grid, upper": r["hi"]})
                rows.append(row)
    return pd.DataFrame(rows)


CONTENTS = (
    ("Results", "For every chart: the question, the unit of analysis, the examinations or CTs that enter, the interval, and the test."),
    ("Fig. 2e", "Classes of the connection on the inference grid and on the native grid."),
    ("Fig. 2f", "Bridging gap of every disconnected examination on each grid."),
    ("Fig. 2g", "Contact that joins the labels: the strictest rule for neighboring voxels under which a path still exists."),
    ("Fig. 2h", "Diameter of the largest ball that passes from one trunk to the other, in every examination in which they are joined."),
    ("Fig. 3f", "Attenuation along the straight line between the nearest voxels of the vena cava and of the left iliac vein, in the examinations of Fig. 3a and b."),
    ("Fig. 3g", "Attenuation in the gap and 10 mm beside it, from muscle (0) to the darker of the two veins (100)."),
    ("Fig. 3g, veins", "Attenuation in the same gaps beside that of the darker and of the brighter vein, in HU, with the paired differences."),
    ("Fig. 4b", "Width from front to back along the vessels, on the mask and on the CT. Position 0 is the end of the label of the trunk."),
    ("Fig. 4c", "Median of the paired difference between mask and CT, front to back, at the same position in the same examination, in mm. The band holds for all positions together."),
    ("Fig. 4d", "Outcome of the measurement and apparent narrowing of every examination on the native grid, for four vessels."),
    ("Iliac and chest veins", "Narrowing of the left iliac vein and of junctions of the chest and neck in the examinations with a result at both."),
    ("Fig. 4e", "Narrowing of every vein on the mask and on the CT, each at its own narrowest point."),
    ("Fig. 4f", "Width from front to back on the mask and on the CT (midpoint threshold) at two places, one row per vein and place."),
    ("Fig. 4g", "Percentage of vessels narrowed by more than each value, on the mask and on the CT. The band holds for all values together."),
    ("Mask against CT", "Limits of agreement at five places, and the paired difference in the percentage narrowed by more than 50 percent, for both thresholds."),
    ("Fig. 5a", "Pairs of labels that are not joined, in the annotations and in the predictions."),
    ("Fig. 5c", "Predictions that are not joined, by the state of the annotation of the same CT."),
    ("Fig. 5d", "From the annotation to the prediction of the same CT: width where the label of the trunk ends, in percent of the width beside it."),
    ("Fig. 5d, widths", "The width of the left iliac vein in every CT. Zero means not joined."),
    ("Fig. 5e", "The same width in the CTs in which annotation and prediction both join the veins."),
    ("Fig. 5f", "Height of the gap above the lower end of the aorta, in the CTs in which annotation and prediction are not joined."),
    ("Fig. 5g", "Mean class scores in the gap of every disconnected examination on the inference grid."),
    ("Same CT, paired", "Odds ratios, standardized risks, and the size and height of the gap in the prediction against the annotation of the same CT, in all CTs with both labels in annotation and prediction."),
    ("Junctions, resampled", "Rank correlation over the junctions with participants, or parts of the body as well, resampled, and for other limits on label size and scan end."),
    ("Fig. 6a", "Number of training CTs whose labels were cut, by network."),
    ("Cuts", "Volume that the cuts removed from the training labels, and the area over which the labels touched before."),
    ("Fig. 6c", "Change from the network with joined labels in the same examinations, in percentage points. Left, not joined. Right, no path, no distal diameter, or a narrowing above 50 percent."),
    ("Fig. 6d,e", "Outcome of the measurement and apparent narrowing of every examination, by network and training."),
    ("Fig. 6f", "Percentage of the training labels and of the predictions with a gap in the held-out CTs, by junction, network, and training."),
    ("Fig. 6g", "Narrowing from front to back of every vessel that was also measured on the CT, on the CT and on the masks. Without a value, the vessel had no path."),
    ("Fig. 6g, summary", "The same vessels: numbers without a path and above 50 percent, medians, and paired differences from the CT, front to back and for the diameter of equal area."),
    ("Junctions by network", "Junctions that are not joined among those with both labels, by network and training."),
    ("Dice by network", "Dice score of the label that was cut, and joined junctions, in the held-out CTs."),
    ("Training loss", "Score that minimizes the training loss for a voxel that a given share of the labels contain: with the formula of the Supplementary Methods, with the whole loss, and with cross-entropy alone."),
    ("Fig. 7c", "Classes on the inference grid and on the native grid."),
    ("Fig. 7d", "Disconnected examinations on both grids, by cohort and slice interval."),
    ("Fig. 7f", "Disconnected examinations when the mask is sampled at wider intervals."),
    ("Fig. 7f, offsets", "Masks disconnected on the native grid, by the number of the four offsets that join them."),
    ("Fig. 7g", "Percentage of 16 starts that join each pair of separate labels at 5 mm, and the percentage expected from the length of the gap."),
    ("Sampling, 16 starts", "Disconnected examinations over 16 starts at 2.5, 3, and 5 mm for three rules for neighboring voxels, with the limits for starts that lose a label."),
    ("Fig. 7h", "Apparent narrowing of every examination by the kind of connection, native grid."),
    ("Gaps by subgroup", "Bridging gap in disconnected examinations, median and quartiles, with the paired change between the grids."),
    ("Gaps by contrast", "Examinations with a gap by the difference in attenuation between vein and muscle, for TotalSegmentator by the length of the gap, and for our networks by adequate opacification."),
    ("Gaps, prediction", "Predictions of TotalSegmentator against the annotations of the same CTs: place, content, and size of the gaps, and the logistic models. Open means not joined."),
    ("Widths, prediction", "Width of the connection in annotations and predictions."),
    ("Cohorts, weights", "Percentage disconnected with equal weight for each participant or cohort, limits for examinations without a label, the change of the gap over all masks, the relation with attenuation, the classes under the other networks, and the agreement of repeated scans."),
    ("Other models", "Version 3.0.1 of TotalSegmentator (new) and the main version (old) in the released CTs, by the annotation of the same CT, and VISTA3D without AMOS, which belongs to its training data."),
    ("Known shapes", "Error of the measures on synthetic tubes of known width, narrowing, and gap."),
)
BOOT = "Percentile interval, participants resampled within cohorts"
BAND = "Band for all points together, participants resampled within cohorts"
RESULTS = (       # sheet, question, unit, who enters, interval, test
    ("Fig. 2e", "How often are the labels joined directly, through the right iliac label, or not at all?", "Examination", "Both labels present", BOOT, "Inference against native grid: McNemar test for clustered data, main family (Holm)"),
    ("Fig. 2f", "How large is the gap?", "Examination", "Disconnected on the grid shown", BOOT, "Paired change where disconnected on both grids: signed-rank test for clustered data, main family (Holm)"),
    ("Fig. 2g", "Which contact between voxels does the connection need?", "Examination", "Both labels present", BOOT, "None"),
    ("Fig. 2h", "How wide is the narrowest passage within the labels?", "Examination", "Joined on the grid shown", "None", "None"),
    ("Fig. 3f", "Does the attenuation change between the two labels?", "Position on the line", "The examinations of Fig. 3a and b", "None", "None"),
    ("Fig. 3g", "Does the CT show vein in the gap?", "Examination, and up to four places beside each gap", "Disconnected on the native grid, veins at least 40 HU from muscle", "None", "None"),
    ("Fig. 4b", "How wide are the mask and the vessel on the CT?", "Vessel", "Adequately opacified, joined, both widths readable at the position", "None", "None"),
    ("Fig. 4c", "Does the mask differ from the CT along the vessel?", "Vessel", "Adequately opacified, joined, both widths readable at the position", BAND, "None"),
    ("Fig. 4d", "What does a measurement return?", "Examination", "Both labels present", BOOT, "None"),
    ("Fig. 4e", "Does the mask identify the veins that are narrowed on the CT?", "Vessel", "Adequately opacified, joined, result on mask and CT", BOOT, "Fisher's exact test"),
    ("Fig. 4f", "How closely do the widths agree?", "Vessel", "Adequately opacified, joined, both widths readable at the place", "Limits of agreement, mean difference plus or minus 1.96 standard deviations. " + BOOT, "None"),
    ("Fig. 4g", "Does the excess of narrowed vessels depend on the criterion?", "Vessel", "Adequately opacified, joined, result on mask and CT", BAND, "None"),
    ("Fig. 5a", "Which junctions are not joined?", "Annotation or examination", "Both labels with at least 100 voxels, junction inside the scan", "Annotations: Wilson. Predictions: " + BOOT.lower(), "Rank correlation: anatomical groups resampled, exact permutation test on the group means"),
    ("Fig. 5c", "Is the prediction disconnected where its own annotation is?", "Released CT", "Both labels in annotation and prediction. For the right vein and the artery also the limits of Fig. 5a", "Percentages: Wilson. Odds ratios: Woolf", "Test split: Fisher's exact test"),
    ("Fig. 5d", "What becomes of the width of an annotated connection?", "Released CT", "Width readable in annotation and prediction", "None", "None"),
    ("Fig. 5e", "Is the predicted connection as wide as the annotated one?", "Released CT", "Joined in annotation and prediction, width readable in both", "Median paired difference: percentile interval, CTs resampled", "None"),
    ("Fig. 5f", "Does the gap lie where the annotation of the same CT has it?", "Released CT", "Not joined in annotation and prediction, aorta labeled", "Another CT: 95% of 10,000 random pairings", "Permutation of the annotations"),
    ("Fig. 5g", "What does the network decide in the gap?", "Examination", "Disconnected on the inference grid in the repeated run", "None", "None"),
    ("Fig. 6c", "What changes when only the training labels change?", "Examination", "300 examinations, 100 from each cohort, all outcomes counted", BOOT + ", for each training. Two trainings give no interval for the variation between trainings", "McNemar test for clustered data, not adjusted"),
    ("Fig. 6d,e", "What does a measurement return after each training?", "Examination", "300 examinations, 100 from each cohort. Narrowing: those with a path and a distal diameter", "None", "None"),
    ("Fig. 6f", "Do predictions have a gap more often when more training labels have one?", "Held-out CT", "Both labels present", "Wilson", "None"),
    ("Fig. 6g", "Are the connections narrower than the same vessels on the CT?", "Vessel", "Adequately opacified, measured on the CT, both labels present for every network", "None", "None"),
    ("Fig. 7c", "Which connections does the export join or separate?", "Examination", "Both labels present", "None", "McNemar test for clustered data, main family (Holm)"),
    ("Fig. 7d", "Does the native grid hide gaps?", "Examination", "Both labels present", BOOT, "None by subgroup"),
    ("Fig. 7f", "Do planes that lie farther apart hide gaps?", "Examination, mean over four offsets", "Slice interval of 1.5 mm or less", BOOT + ", for the change", "5 mm: test for clustered paired data on the mean over the offsets, main family (Holm)"),
    ("Fig. 7g", "Is a gap closed as often as its length predicts?", "Examination, percentage of 16 starts", "Slice interval of 1.5 mm or less, disconnected, labels above one another", BOOT, "None"),
    ("Fig. 7h", "Do connections made by the export look narrower?", "Examination", "Joined on the native grid, distal diameter present", BOOT, "Ranks regressed on the group with participant-clustered errors, main family (Holm)"),
)


def short(case):
    """The public name of an examination without the acquisition date that autoPET writes into its folder names."""
    part = str(case).split("_")
    return f"{part[0]}_{part[1]}_{case.rsplit('-', 1)[-1]}" if str(case).startswith("PETCT_") and "-" in str(case) else case


def sheets(data):
    out = {}
    networks = {"intact": "joined labels", "vein": "vein cut", "others": "artery cut", "half": "mixed labels"}

    def paired(name):
        d = data.table(f"paired_{name}")
        d = d.drop(columns=[c for c in ("method",) if c in d]).dropna(axis=1, how="all")
        return d.assign(arm=d.arm.replace(networks | {f"{k} minus intact": f"{v} minus joined labels" for k, v in networks.items()})) if "arm" in d else d
    fig = lambda *names: out.update({f"Fig. {name}": data.panel(name) for name in names})  # noqa: E731
    out["Results"] = pd.DataFrame(RESULTS, columns=["Sheet", "Question", "Unit of analysis", "Who enters", "95% interval", "Test"])
    drop = lambda d: d.drop(columns=[c for c in ("method", "p_holm", "family") if c in d]).dropna(axis=1, how="all")  # noqa: E731
    fig("2e", "2f", "2g", "2h", "3f", "3g")
    out["Fig. 3g, veins"] = data.table("gap_and_veins")
    fig("4b", "4c", "4d")
    o = data.table("other_confluences")
    out["Iliac and chest veins"] = drop(o[o.quantity.str.contains("same examinations")])
    fig("4e", "4f", "4g")
    w = paired("width")
    out["Mask against CT"] = w[~w.quantity.str.startswith("share narrowed")].dropna(axis=1, how="all")
    fig("5a", "5c")
    out["Fig. 5d"], out["Fig. 5d, widths"] = data.panel("5d_changes"), data.panel("5d")
    fig("5e", "5f", "5g")
    out["Same CT, paired"], out["Junctions, resampled"] = paired("origin"), paired("junctions")
    fig("6a")
    out["Cuts"] = paired("cuts")
    out["Fig. 6c"] = data.panel("6c_changes")
    out["Fig. 6d,e"] = data.panel("6d")
    fig("6f", "6g")
    sources = {"intact": "Joined labels", "vein": "Vein cut", "others": "Artery cut", "half": "Mixed labels", "total": "TotalSegmentator"}
    s = data.table("same_vessels")
    out["Fig. 6g, summary"] = s.assign(source=s.source.replace(sources), vessel=s.vessel.replace({"left_vein": "Left iliac vein", "left_artery": "Left common iliac artery"}))
    out["Junctions by network"], out["Dice by network"], out["Training loss"] = data.panel("6c"), data.panel("dice"), data.table("loss_optimum")
    fig("7c", "7d", "7f")
    out["Fig. 7f, offsets"] = figure_4c(data.table("sampling"))
    fig("7g")
    out["Sampling, 16 starts"] = paired("offsets")
    fig("7h")
    g, k = data.table("gap_sizes"), data.table("gap_contrast")
    out["Gaps by subgroup"] = drop(g[g.column.eq("bridging_gap_mm")])
    out["Gaps by contrast"] = drop(k.assign(source=k.source.replace(sources)))
    out["Gaps, prediction"] = drop(data.table("gap_origin"))
    out["Widths, prediction"] = drop(data.table("label_ends"))
    r = data.table("review")
    out["Cohorts, weights"], out["Other models"], out["Known shapes"] = paired("cohort"), drop(r[r.topic.isin(["released_v3", "vista"])]), data.table("phantom_measures")
    if list(out) != [k for k, _ in CONTENTS]:
        raise ValueError("the sheets and their list of contents differ")
    for name, d in out.items():
        d = d.copy()
        if "case" in d:
            keys = [c for c in d.columns if c in ("cohort", "case", "grid", "vessel", "labels", "network", "training", "connection", "place")]
            before = d[keys].drop_duplicates().shape[0]
            d["case"] = d["case"].map(short)
            if d[keys].drop_duplicates().shape[0] != before:
                raise ValueError(f"{name}: two examinations have the same short name")
        out[name] = d.rename(columns=lambda c: str(c).replace("_", " "))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("places", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    import figure_data as FD                       # it reads the chart tables above, so it is imported here
    data = FD.Data(json.loads(pathlib.Path(args.places).read_text()))
    print(len(FD.check(data)), "numbers of the figures agree with the result tables")
    tables = sheets(data)
    with pd.ExcelWriter(args.out, engine="openpyxl") as book:
        pd.DataFrame(CONTENTS, columns=["Sheet", "Content"]).to_excel(book, sheet_name="Contents", index=False)
        for name, table in tables.items():
            table.to_excel(book, sheet_name=name, index=False)
        for sheet in book.sheets.values():
            for column in sheet.iter_cols(max_row=min(sheet.max_row, 400)):
                sheet.column_dimensions[column[0].column_letter].width = max(10, min(70, max(len(str(c.value)) for c in column if c.value is not None) + 2))
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.00"
            sheet.freeze_panes = "A2"
    print({name: len(table) for name, table in tables.items()})


if __name__ == "__main__":
    main()
