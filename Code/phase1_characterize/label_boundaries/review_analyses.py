#!/usr/bin/env python3
"""Further checks of the main results. Every input except the first is optional.

    python review_analyses.py --examinations EX --out review.csv [--measures DIR] [--lumen DIR] [--acquisition CSV] [--structures CSV] [--vista DIR]
        [--topology JSONL] [--crossing JSONL] [--pinch JSONL] [--released JSONL --split META --released-v3 JSONL] [--arterial JSONL]

One long table; the column `topic` names the question:

discrimination  Does a severe narrowing of the mask tell which veins are narrowed on the CT? Two-by-two counts, predictive values, rank correlation
returned        What the measurement returned in the adequately opacified examinations
chance          The share of the searched stretch that lies within 3 mm of a change of label, which is the chance level for the narrowest point
passage         The largest ball that can pass from one trunk to the other where they are joined, in the vein and in the left common iliac
                artery of the same examinations (arterial_control.py). It needs no centerline
junctions       The rank correlation over 21 junctions with the anatomical group as the unit: exact permutation test over the group means
collections     The rate in SAROS with whole collections resampled
vista           VISTA3D and TotalSegmentator without AMOS, on which VISTA3D was trained
topology        Overlap and topology of the merged labels against the annotation of the same CT (topology_metrics.py)
crossing        The boundary of the labels and the crossing of the right common iliac artery (arterial_crossing.py)
pinch           The scores of the network where the annotation has vein at the boundary and the prediction has none (pinch_scores.py)
released_v3     Version 3 of the network on the released CTs, against the same annotations
"""
from __future__ import annotations

import argparse
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_tables as BT  # noqa: E402
import mechanism_analyses as MA  # noqa: E402

RS, KEY = MA.RS, MA.KEY
NEAR_MM = 3.0


def discrimination(m, records):
    import ct_lumen as CL
    chosen = m[(m.vein_core_hu >= 100) & ~m.native_disc]
    by_case = {(r["cohort"], r["case"]): r["vein"] for r in records}
    rows = []
    for source, group in (("ct", "midpoint threshold"), ("strict", "strict threshold")):
        d = pd.DataFrame([{"cohort": c.cohort, "case": c.case, "participant": c.participant, **CL.compare(by_case[c.cohort, c.case], "front", source)} for c in chosen.itertuples()])
        d = d[d.get("ct_minimum_mm").notna() & d.mask_narrowing_pct.notna() & d.ct_narrowing_pct.notna()].reset_index(drop=True)
        mask, ct = d.mask_narrowing_pct > 50, d.ct_narrowing_pct > 50

        def add(quantity, value):
            rows.append({"topic": "discrimination", "group": group, "quantity": quantity, **value})  # noqa: B023
        for name, part, value in (("severe on the CT where severe on the mask", mask, ct), ("severe on the CT where not severe on the mask", ~mask, ct),
                                  ("sensitivity of the mask", ct, mask), ("specificity of the mask", ~ct, ~mask), ("negative predictive value of the mask", ~mask, ~ct)):
            add(name, RS.rate(d[part].reset_index(drop=True), value[part].to_numpy()))
        table = pd.crosstab(mask, ct).reindex(index=[True, False], columns=[True, False], fill_value=0).to_numpy()
        add("association", {"n": len(d), "p": sps.fisher_exact(table)[1]})
        add("rank correlation of the two narrowings", MA.rank_correlation(d.mask_narrowing_pct, d.ct_narrowing_pct))
    return rows


def returned(m):
    d = m[m.vein_core_hu >= 100].reset_index(drop=True)
    narrow = pd.to_numeric(d.native_narrowing_pct, errors="coerce")
    base = {"topic": "returned", "group": "adequately opacified"}
    return [{**base, "quantity": name, **RS.rate(d, value.to_numpy())} for name, value in (
        ("no path", d.native_disc), ("narrowing above 50 percent", narrow > 50), ("no path or narrowing above 50 percent", d.native_disc | (narrow > 50)))]


def near_share(s, label):
    """The share of the points from the start of the path to 60 mm beyond the junction that lie within 3 mm of a change of label."""
    s, label = np.asarray(s, float), np.asarray(label)
    left, changes = label == 2, np.flatnonzero(np.diff(label) != 0)
    if not left.any() or left.all() or not len(changes):
        return np.nan
    whole = s <= s[np.flatnonzero(~left)[-1]] + BT.REACH_MM
    offset = np.abs(s[whole][:, None] - (s[changes] + BT.STEP_MM / 2)[None]).min(axis=1)
    return 100 * float((offset <= NEAR_MM).mean())


def chance(m, measures, lumen):
    use, rows = m.set_index(KEY), []
    found = []
    for r in measures:
        key, path = (r["cohort"], r["case"]), (r.get("native") or {}).get("centerline") or {}
        if path.get("path") and path.get("profile") and np.isfinite(use.native_narrowing_pct.get(key, np.nan)):
            found.append({"cohort": key[0], "case": key[1], "participant": r["participant"], "share": near_share(path["profile"]["s_mm"], path["profile"]["label"])})
    d = pd.DataFrame(found).drop_duplicates(KEY)          # one examination was measured again after a failed first attempt
    if len(d) != use.native_narrowing_pct.notna().sum():
        raise ValueError(f"{len(d)} profiles for {use.native_narrowing_pct.notna().sum()} veins with a result")
    rows.append({"topic": "chance", "group": "left iliac vein", "quantity": "searched stretch within 3 mm of a change of label, percent", "mean": d.share.mean(), **RS.median(d, "share")})
    a = pd.DataFrame([{"cohort": r["cohort"], "case": r["case"], "participant": r["participant"], "share": near_share(r["artery"]["s_mm"], r["artery"]["label"])}
                      for r in lumen if r["artery"]["state"] == "measured"])
    rows.append({"topic": "chance", "group": "left iliac artery", "quantity": "searched stretch within 3 mm of a change of label, percent", "mean": a.share.mean(), **RS.median(a, "share")})
    return rows


def passage(m, records, wide_mm=5.0):
    """The width of the connection between the labels without a centerline: twice the radius of the largest ball that passes."""
    by_case, rows = {(r["cohort"], r["case"]): r for r in records}, []
    if len(by_case) != len(records) or not set(zip(m.cohort, m.case)) <= set(by_case):       # the records also hold those without a left iliac label
        raise ValueError("the arterial records do not cover the examinations once each")
    for grid in ("inference", "native"):
        d = m[KEY + ["participant"]].copy()
        d["vein"] = 2 * pd.to_numeric(m[f"{grid}_cl_bottleneck_radius_mm"])
        d["artery"] = [2 * by_case[k][grid].get("bottleneck_radius_mm", np.nan) for k in zip(m.cohort, m.case)]
        both = d.vein.notna() & d.artery.notna()
        for vessel in ("vein", "artery"):
            for group, keep in ((vessel, d[vessel].notna()), (f"{vessel}, both joined", both)):
                part = d[keep].reset_index(drop=True)
                rows.append({"topic": "passage", "group": f"{grid}, {group}", "quantity": "largest ball, mm", **RS.median(part, vessel)})
                rows.append({"topic": "passage", "group": f"{grid}, {group}", "quantity": f"a ball of {wide_mm:g} mm passes", **RS.rate(part, part[vessel].ge(wide_mm).to_numpy())})
    return rows


def junction_permutation(structures):
    """Exact test over the seven groups: the ranks of the junctions are averaged within a group, and the groups are permuted."""
    s = structures[structures.junction.str.contains(" to ") & structures.source.isin(("annotations", "predictions"))]
    wide = s.pivot(index="junction", columns="source", values="pct").dropna()
    ranks = wide.rank().assign(group=[MA.region(name) for name in wide.index]).groupby("group").mean()
    a, b = ranks.annotations.to_numpy(), ranks.predictions.to_numpy()
    seen = sps.spearmanr(a, b)[0]
    every = np.array([sps.spearmanr(a, b[list(order)])[0] for order in itertools.permutations(range(len(b)))])
    return [{"topic": "junctions", "group": "group means", "quantity": "rank correlation", "n": len(ranks), "rho": seen, "p": float((np.abs(every) >= abs(seen) - 1e-12).mean())},
            {"topic": "junctions", "group": "all junctions", "quantity": "rank correlation", "n": len(wide), "rho": sps.spearmanr(wide.annotations, wide.predictions)[0]}]


def collections(m, acquisition, n_boot=10000):
    d = m[m.cohort.eq("SAROS")].merge(acquisition[KEY + ["collection"]], on=KEY, how="left", validate="one_to_one")
    if d.collection.isna().any():
        raise ValueError("an examination has no collection")
    rows, rng = [], np.random.default_rng(RS.SEED)
    for grid in ("native", "inference"):
        t = d.groupby("collection")[f"{grid}_disc"].agg(["sum", "size"]).to_numpy(float)
        draws = t[rng.integers(0, len(t), (n_boot, len(t)))].sum(axis=1)
        lo, hi = np.percentile(100 * draws[:, 0] / draws[:, 1], (2.5, 97.5))
        rows.append({"topic": "collections", "group": f"SAROS, {grid}", "quantity": "disconnected, collections resampled", "n": len(d), "events": int(t[:, 0].sum()), "pct": 100 * t[:, 0].sum() / t[:, 1].sum(), "lo": lo, "hi": hi,
                     "groups": len(t), "largest": int(t[:, 1].max())})
    return rows


def vista(m, records):
    new = {(r["cohort"], r["case"]): r for r in records}
    d = m[~m.cohort.eq("AMOS")].reset_index(drop=True)
    rows = []
    for grid, field in (("native", "native"), ("inference", "inference")):
        kind = [(new[key].get(field) or new[key].get("input_grid", {})).get("class26") if key in new else None for key in zip(d.cohort, d.case)]
        kind = pd.Series(kind)
        ok = kind.notna() & kind.ne("nonmeasurable")
        part, other = d[ok].reset_index(drop=True), kind[ok].eq("disconnected").to_numpy()
        for name, value in (("VISTA3D", other), ("TotalSegmentator", part[f"{grid}_disc"].to_numpy())):
            rows.append({"topic": "vista", "group": f"without AMOS, {grid}", "quantity": f"disconnected, {name}", **RS.rate(part, value)})
        rows.append({"topic": "vista", "group": f"without AMOS, {grid}", "quantity": "VISTA3D minus TotalSegmentator", **RS.change(part, part[f"{grid}_disc"], other)})
    return rows


def cases(records):
    return pd.DataFrame([{"cohort": "released", "case": r["case"], "participant": r["case"], **{k: v for k, v in r.items() if k not in ("cohort", "case")}} for r in records])


def topology(records):
    rows = []
    for tree in ("vein", "artery"):
        d = pd.DataFrame([{"cohort": "released", "case": r["case"], "participant": r["case"], "annotation": r[tree]["joined"]["annotation"], "prediction": r[tree]["joined"]["prediction"],
                           **{k: r[tree][k] for k in ("dice", "centerline_dice", "surface_share")}, "pieces_differ": abs(r[tree]["large_pieces"]["prediction"] - r[tree]["large_pieces"]["annotation"]),
                           "pieces_ideal": r[tree]["large_pieces"]["prediction"] - 1} for r in records if r[tree]["state"] == "ok"])
        for (a, p), part in list(d.groupby(["annotation", "prediction"])) + [(("any", False), d[~d.prediction]), (("any", True), d[d.prediction])]:
            part = part.reset_index(drop=True)
            word = {True: "joined", False: "apart", "any": "any"}
            base = {"topic": "topology", "group": f"{tree}: annotation {word[a]}, prediction {word[p]}"}
            for column in ("dice", "centerline_dice", "surface_share"):
                rows.append({**base, "quantity": column, **RS.median(part.assign(value=100 * part[column]), "value")})
            rows.append({**base, "quantity": "number of pieces as in the annotation", **RS.rate(part, part.pieces_differ.eq(0))})
            rows.append({**base, "quantity": "one piece", **RS.rate(part, part.pieces_ideal.eq(0))})
        both = d[~d.annotation].reset_index(drop=True)
        if len(both) >= 20:           # against an annotation with a gap: is a prediction with the same gap scored better than a joined one?
            for column in ("dice", "centerline_dice", "surface_share", "pieces_differ"):
                rows.append({"topic": "topology", "group": f"{tree}: annotation apart", "quantity": f"{column}, prediction apart minus joined",
                             "difference": both[~both.prediction][column].mean() - both[both.prediction][column].mean(), "p": sps.mannwhitneyu(both[~both.prediction][column], both[both.prediction][column])[1]})
    return rows


def crossing(m, records):
    new = pd.DataFrame(MA.checked(records, "crossing"))
    d = m.merge(new[KEY + [c for c in ("state", "above_mm", "artery_mm", "artery_farther_mm") if c in new]], on=KEY, how="left", validate="one_to_one")
    rows = [{"topic": "crossing", "group": "all", "quantity": f"state: {state}", **RS.rate(d, d.state.eq(state).to_numpy())} for state in sorted(d.state.unique())]
    for group, part in (("all", d), ("disconnected", d[d.inference_disc]), ("joined", d[~d.inference_disc]), ("AMOS", d[d.cohort.eq("AMOS")]), ("SAROS", d[d.cohort.eq("SAROS")]), ("autoPET", d[d.cohort.eq("autoPET")])):
        near = part[part.artery_mm.notna()].reset_index(drop=True)
        rows.append({"topic": "crossing", "group": group, "quantity": "boundary to the surface of the artery, mm", **RS.median(near, "artery_mm")})
        rows.append({"topic": "crossing", "group": group, "quantity": "boundary within 5 mm of the artery", **RS.rate(near, near.artery_mm <= 5)})
        far = near[near.artery_farther_mm.notna()].reset_index(drop=True)
        rows.append({"topic": "crossing", "group": group, "quantity": "30 mm farther down, to the surface of the artery, mm", **RS.median(far, "artery_farther_mm")})
        rows.append({"topic": "crossing", "group": group, "quantity": "30 mm farther down, within 5 mm of the artery", **RS.rate(far, far.artery_farther_mm <= 5)})
        ok = near[near.state.eq("ok")].reset_index(drop=True)
        rows.append({"topic": "crossing", "group": group, "quantity": "crossing above the boundary, mm", **RS.median(ok, "above_mm")})
        rows.append({"topic": "crossing", "group": group, "quantity": "distance along the body, mm", **RS.median(ok.assign(value=ok.above_mm.abs()), "value")})
        for limit in (10, 20):
            rows.append({"topic": "crossing", "group": group, "quantity": f"within {limit} mm along the body", **RS.rate(ok, ok.above_mm.abs() <= limit)})
    return rows


def pinch(records):
    rows, d = [], [r for r in MA.checked(records, "pinch") if r.get("state") == "ok"]
    for group, use in (("all", d), ("prediction joined", [r for r in d if r["prediction_joined"]]), ("prediction apart", [r for r in d if not r["prediction_joined"]])):
        for place in ("boundary", "elsewhere"):
            for kind in ("missed", "missed, inside", "found", "annotated"):
                key = f"{place}, {kind}"
                part = pd.DataFrame([{"cohort": "released", "case": r["case"], "participant": r["case"], "voxels": r[key]["n"], **{k: 100 * r[key][k] for k in ("median", "between_20_and_80", "below_10")}}
                                     for r in use if r[key]["n"] >= 10])
                if len(part) < 10:
                    continue
                base = {"topic": "pinch", "group": f"{group}, {key}"}
                rows.append({**base, "quantity": "voxels", **RS.median(part, "voxels")})
                for column, name in (("median", "median vein score, percent"), ("between_20_and_80", "voxels with a score of 20 to 80 percent, percent"), ("below_10", "voxels with a score below 10 percent, percent")):
                    rows.append({**base, "quantity": name, **RS.median(part.rename(columns={"median": "middle"}), "middle" if column == "median" else column)})
    return rows


def released_v3(old, new, split):
    """Both versions of the network on the released CTs, in the CTs in which the annotation and both predictions hold both labels."""
    kind = lambda r, source: r[source]["class26"]  # noqa: E731
    before = {r["case"]: r for r in old}
    d = pd.DataFrame([{"cohort": "released", "case": r["case"], "participant": r["case"], "split": split.get(r["case"], ""), "annotation": kind(r, "annotation"),
                       "new": kind(r, "inference"), "old": kind(before[r["case"]], "inference")} for r in MA.checked(new, "released, version 3")])
    d = d[~(d[["annotation", "new", "old"]] == "nonmeasurable").any(axis=1)].reset_index(drop=True)
    rows = []
    for group, part in (("all", d), ("test part", d[d.split.eq("test")])):
        for version in ("old", "new"):
            for name, use in (("annotation open", part.annotation.eq("disconnected")), ("annotation joined", part.annotation.ne("disconnected"))):
                p = part[use].reset_index(drop=True)
                rows.append({"topic": "released_v3", "group": group, "quantity": f"{version}: disconnected, {name}", **RS.rate(p, p[version].eq("disconnected"))})
            table = pd.crosstab(part.annotation.eq("disconnected"), part[version].eq("disconnected")).reindex(index=[True, False], columns=[True, False], fill_value=0).to_numpy()
            rows.append({"topic": "released_v3", "group": group, "quantity": f"{version}: association", "n": len(part), "odds_ratio": table[0, 0] * table[1, 1] / (table[0, 1] * table[1, 0]), "p": sps.fisher_exact(table)[1]})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examinations", required=True)
    parser.add_argument("--out", required=True)
    for name in ("measures", "lumen", "acquisition", "structures", "vista", "topology", "crossing", "pinch", "released", "split", "released-v3", "arterial"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args(argv)
    m = MA.AN.load(args.examinations)[1].reset_index(drop=True)
    rows = returned(m)
    records = MA.checked(MA.rows_of(args.lumen), "lumen") if args.lumen else None
    if records:
        rows += discrimination(m, records)
    if args.measures and records:
        rows += chance(m, MA.rows_of(args.measures), records)
    if args.arterial:
        rows += passage(m, MA.checked(MA.rows_of(args.arterial), "arterial"))
    if args.structures:
        rows += junction_permutation(pd.read_csv(args.structures))
    if args.acquisition:
        rows += collections(m, pd.read_csv(args.acquisition, low_memory=False))
    if args.vista:
        rows += vista(m, MA.checked(MA.rows_of(args.vista), "vista"))
    if args.topology:
        rows += topology(MA.checked(MA.rows_of(args.topology), "topology"))
    if args.crossing:
        rows += crossing(m, MA.rows_of(args.crossing))
    if args.pinch:
        rows += pinch(MA.rows_of(args.pinch))
    if args.released_v3:
        meta = pd.read_csv(args.split, sep=";", encoding="utf-8-sig")
        rows += released_v3(MA.checked(MA.rows_of(args.released), "released"), MA.rows_of(args.released_v3), dict(zip(meta.image_id, meta.split)))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, float_format="%.10g")
    print(out[[c for c in ("topic", "group", "quantity", "n", "events", "pct", "lo", "hi", "median", "q1", "q3", "rho", "p", "mean") if c in out]].round(3).to_string())


if __name__ == "__main__":
    main()
