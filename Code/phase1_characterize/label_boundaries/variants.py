#!/usr/bin/env python3
"""Other ways to run the segmentation, on the same examinations.

    python variants.py --examinations examinations.csv.gz --runs DIR --out DIR

DIR holds one folder per run (control, v3, cubic, ct15, fast, vista3d, released, unprocessed) with one JSON line per examination
(gpu_variants.py, vista3d_run.py). Every comparison is paired with the standard run and uses the examinations
that are measurable in both; the number that lost a label is given beside it. Writes variants.csv,
variant_overlap.csv, released_pairs.csv and ct15.csv (one row per examination, the input of analyse.py --ct15).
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

GRIDS = (("input_grid", "native"), ("inference", "inference"))


def read(folder):
    rows = [json.loads(line) for path in sorted(pathlib.Path(folder).glob("*.jsonl")) for line in open(path)]
    good = {(r["cohort"], r["case"]): r for r in rows if r["status"] == "ok"}
    bad = sorted({(r["cohort"], r["case"]) for r in rows if r["status"] != "ok"} - set(good))
    if bad:
        raise SystemExit(f"{len(bad)} examinations failed in {folder}: {bad[:5]}")
    return list(good.values())


def table(records):
    out = []
    for r in records:
        row = {"cohort": r["cohort"], "case": r["case"]}
        for source, name in GRIDS:
            g = r[source]
            row.update({f"v_{name}_class26": g["class26"], f"v_{name}_bridging_gap_mm": g.get("bridging_gap_mm"), f"v_{name}_interval_mm": g["spacing"][2],
                        **{f"v_{name}_n_{k}": v for k, v in g["voxels"].items()}})
            for j, v in g["junctions"].items():
                row[f"v_{name}_{j}_linked"] = v.get("linked")
        for key in ("dice_with_record", "dice_with_totalsegmentator"):
            row.update({f"dice_{k}": v for k, v in r.get(key, {}).items()})
        out.append(row)
    return pd.DataFrame(out)


def subsets(k):
    yield "All", k
    for c in AN.COHORTS:
        yield c, k[k.cohort.eq(c)]
    yield "adequately opacified", k[k.adequate]
    yield "interval <=1.5 mm", k[k.native_interval_mm <= 1.501]


def compare(name, v, full):
    k = full.merge(v, on=["cohort", "case"], how="inner", validate="one_to_one")
    if len(k) != len(v):
        raise SystemExit(f"{name}: {len(v) - len(k)} examinations are not in the standard run")
    rows = []
    for grid in ("native", "inference"):
        both = k[k.native_class26.ne("nonmeasurable") & k[f"v_{grid}_class26"].ne("nonmeasurable")].reset_index(drop=True)
        lost = int((k.native_class26.ne("nonmeasurable") & k[f"v_{grid}_class26"].eq("nonmeasurable")).sum())
        gained = int((k.native_class26.eq("nonmeasurable") & k[f"v_{grid}_class26"].ne("nonmeasurable")).sum())
        for subset, part in subsets(both):
            part = part.reset_index(drop=True)
            if part.empty:
                continue
            new = part[f"v_{grid}_class26"].eq("disconnected")
            base = {"run": name, "grid": grid, "subset": subset, "examinations_run": len(k), "label_lost": lost, "label_gained": gained}
            rows.append({**base, "measure": "disconnected, standard", **RS.rate(part, part[f"{grid}_disc"])})
            rows.append({**base, "measure": "disconnected, this run", **RS.rate(part, new)})
            rows.append({**base, "measure": "disconnected, this run minus standard", **RS.change(part, part[f"{grid}_disc"], new)})
            rows.append({**base, "measure": "same class as the standard run", **RS.rate(part, part[f"v_{grid}_class26"].eq(part[f"{grid}_class26"]))})
            same = part[f"v_{grid}_class26"].eq("disconnected") & part[f"{grid}_disc"]
            rows.append({**base, "measure": "disconnected in both runs", **RS.rate(part, same)})
            before = part[f"{grid}_disc"]
            if before.any() and not before.all():
                rows.append({**base, "measure": "disconnected, this run, where the standard run was disconnected", **RS.rate(part[before].reset_index(drop=True), new[before])})
                rows.append({**base, "measure": "disconnected, this run, where the standard run was joined", **RS.rate(part[~before].reset_index(drop=True), new[~before])})
            wide = part[new].reset_index(drop=True)
            rows.append({**base, "measure": "gap (mm) when disconnected, this run", **RS.median(wide, f"v_{grid}_bridging_gap_mm")})
        a, b = both.v_native_class26.eq("disconnected"), both.v_inference_class26.eq("disconnected")
        if grid == "native":
            ok = both.v_inference_class26.ne("nonmeasurable")
            rows.append({"run": name, "grid": "inference minus native", "subset": "All", "examinations_run": len(k),
                         "measure": "disconnected, within this run", **RS.change(both[ok].reset_index(drop=True), a[ok], b[ok])})
    for junction in ("aorta_iliac_artery_left", "ivc_rciv"):
        for grid in ("native", "inference"):
            column, text = f"{grid}_{junction}_linked", AN.JUNCTIONS[junction]
            ok = k[k[f"v_{column}"].notna() & k[f"{grid}_{junction}_complete"].eq(True) & k.native_class26.ne("nonmeasurable")].reset_index(drop=True)
            base = {"run": name, "grid": grid, "subset": "All", "examinations_run": len(k)}
            standard, new = ok[column].eq(False), ok[f"v_{column}"].eq(False)
            rows += [{**base, "measure": f"open, {text}, standard", **RS.rate(ok, standard)}, {**base, "measure": f"open, {text}, this run", **RS.rate(ok, new)},
                     {**base, "measure": f"open, {text}, this run minus standard", **RS.change(ok, standard, new)}]
    return rows


def overlap(name, v, full):
    k = full.merge(v, on=["cohort", "case"])
    k = k[k.native_class26.ne("nonmeasurable")]
    rows = []
    for column in [c for c in k if c.startswith("dice_")]:
        for group, part in (("All", k), ("joined in both", k[~k.native_disc & k.v_native_class26.isin(["direct", "right_iliac_mediated"])]),
                            ("disconnected in at least one", k[k.native_disc | k.v_native_class26.eq("disconnected")])):
            rows.append({"run": name, "structure": column[5:], "group": group, **RS.median(part.reset_index(drop=True), column)})
    return rows


def repeat_voxels(path):
    """Voxels that only one of two runs labels, summed over examinations (repeat_difference.csv)."""
    d = pd.read_csv(path)
    g = d.groupby("structure")[["repeat", "standard", "only_repeat", "only_standard", "only_repeat_in_iliopsoas"]].sum()
    g.loc["both iliac veins"] = g.loc[["iliac_vena_left", "iliac_vena_right"]].sum()
    g = g.assign(examinations=d.case.nunique(), only_standard_max=d.groupby("structure").only_standard.max())
    return pd.concat([g.reset_index().assign(quantity="only in the repeat, iliopsoas in the standard run", events=g.only_repeat_in_iliopsoas.to_numpy(), n=g.only_repeat.to_numpy()),
                      g.reset_index().assign(quantity="only in the repeat", events=g.only_repeat.to_numpy(), n=g["repeat"].to_numpy()),
                      g.reset_index().assign(quantity="only in the standard run", events=g.only_standard.to_numpy(), n=g.standard.to_numpy())]
                     ).assign(pct=lambda x: 100 * x.events / x.n)


def released(records):
    """TotalSegmentator on the CTs of its own released dataset: the prediction beside the annotation of the same CT."""
    ref = pd.read_csv(AN.ROOT / "connectivity/reference_cases.csv").set_index("case")
    d = []
    for r in records:
        a, p = r["annotation"], r["input_grid"]
        d.append({"cohort": "released", "case": r["case"], "participant": r["case"], "split": ref.loc[r["case"], "split"],
                  "annotation_class26": a["class26"], "prediction_class26": p["class26"], "inference_class26": r["inference"]["class26"],
                  "annotation_gap_mm": a.get("bridging_gap_mm"), "prediction_gap_mm": p.get("bridging_gap_mm"),
                  **{f"dice_{n}": v for n, v in r["dice"].items()}})
    d = pd.DataFrame(d)
    known = ref.class26.reindex(d.case).to_numpy()
    if (d.annotation_class26.eq("disconnected") != (known == "disconnected")).any():
        raise SystemExit("the disconnected annotations differ from the recorded audit")
    print("annotations joined in another way than in the recorded audit:", int((d.annotation_class26 != known).sum()))
    rows = []
    for split, g in [("All", d)] + list(d.groupby("split")):
        m = g[g.prediction_class26.ne("nonmeasurable")].reset_index(drop=True)
        a, p = m.annotation_class26.eq("disconnected"), m.prediction_class26.eq("disconnected")
        base = {"split": split, "cases": len(g), "label_lost": int(len(g) - len(m))}
        rows += [{**base, "measure": "annotation disconnected", **RS.rate(m, a)}, {**base, "measure": "prediction disconnected", **RS.rate(m, p)},
                 {**base, "measure": "prediction minus annotation", **RS.change(m, a, p)},
                 {**base, "measure": "prediction disconnected where the annotation is disconnected", **RS.rate(m[a].reset_index(drop=True), p[a])},
                 {**base, "measure": "prediction disconnected where the annotation is joined", **RS.rate(m[~a].reset_index(drop=True), p[~a])}]
        agree = float((a == p).mean())
        chance = a.mean() * p.mean() + (1 - a.mean()) * (1 - p.mean())
        rows.append({**base, "measure": "kappa", "n": len(m), "value": (agree - chance) / (1 - chance)})
        both = m[a & p].reset_index(drop=True)
        if len(both) >= 10:
            r = both.annotation_gap_mm.corr(both.prediction_gap_mm, method="spearman")
            rows.append({**base, "measure": "gap size, Spearman correlation where both are disconnected", "n": len(both), "value": float(r)})
        for n in ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"):
            for group, part in (("joined", m[~p]), ("disconnected", m[p])):
                rows.append({**base, "measure": f"Dice, {n}, prediction {group}", **RS.median(part.reset_index(drop=True), f"dice_{n}")})
            if split == "All" or len(m) >= 40:
                rows.append({**base, "measure": f"Dice, {n}, disconnected minus joined", **RS.median_difference(m.assign(g=p), f"dice_{n}", "g")})
                rows.append({**base, "measure": f"share with Dice of at least 0.9 among disconnected, {n}", **RS.rate(m[p].reset_index(drop=True), m.loc[p, f"dice_{n}"] >= 0.9)})
    return d, pd.DataFrame(rows)


def unprocessed(records, full):
    """The examinations that had no segmentation export: how many are disconnected, alone and added to the main analysis."""
    v = table(records)
    rows = []
    for name, part in [("All", v)] + list(v.groupby("cohort")):
        for grid in ("native", "inference"):
            both = part[part[f"v_{grid}_class26"].ne("nonmeasurable")]
            rows.append({"group": name, "grid": grid, "examinations": len(part), "events": int(both[f"v_{grid}_class26"].eq("disconnected").sum()), "n": len(both)})
    for grid in ("native", "inference"):
        main, extra = full[f"{grid}_class26"], v[f"v_{grid}_class26"]
        events, n = (int(x.sum() + y.sum()) for x, y in ((main.eq("disconnected"), extra.eq("disconnected")), (main.ne("nonmeasurable"), extra.ne("nonmeasurable"))))
        rows.append({"group": "added to the main analysis", "grid": grid, "examinations": len(full) + len(v), "events": events, "n": n})
    rows = [{**r, "pct": 100 * r["events"] / r["n"] if r["n"] else None} for r in rows]
    return v[["cohort", "case", "v_native_class26", "v_inference_class26"]], pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "runs", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--only", default="control,v3,cubic,ct15,fast,vista3d,released,unprocessed")
    args = parser.parse_args()
    full = pd.read_csv(args.examinations, low_memory=False)
    _, m = AN.load(args.examinations)
    full = full.merge(m[["cohort", "case", "native_disc", "inference_disc", "adequate"]], on=["cohort", "case"], how="left")
    for column in ("native_disc", "inference_disc", "adequate"):
        full[column] = full[column].eq(True)
    out, rows, dice = pathlib.Path(args.out), [], []
    for name in args.only.split(","):
        records = read(pathlib.Path(args.runs) / name)
        if name == "released":
            cases, summary = released(records)
            cases.to_csv(out / "released_cases.csv", index=False)
            summary.to_csv(out / "released_pairs.csv", index=False, float_format="%.10g")
            continue
        if name == "unprocessed":
            cases, summary = unprocessed(records, full)
            cases.to_csv(out / "unprocessed_cases.csv", index=False)
            summary.to_csv(out / "unprocessed.csv", index=False)
            continue
        v = table(records)
        rows += compare(name, v, full)
        if name == "control" and (pathlib.Path(args.runs) / name / "repeat_difference.csv").exists():
            repeat_voxels(pathlib.Path(args.runs) / name / "repeat_difference.csv").to_csv(out / "repeat_voxels.csv", index=False, float_format="%.10g")
        if any(c.startswith("dice_") for c in v):
            dice += overlap(name, v, full)
        if name == "ct15":
            ok = v[v.v_native_class26.ne("nonmeasurable")]
            pd.DataFrame({"cohort": ok.cohort, "case": ok.case, "ct15_disc": ok.v_native_class26.eq("disconnected")}).to_csv(out / "ct15.csv", index=False)
        print("compared", name, len(v), flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(out / "variants.csv", index=False, float_format="%.10g")
    if dice:
        pd.DataFrame(dice).to_csv(out / "variant_overlap.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
