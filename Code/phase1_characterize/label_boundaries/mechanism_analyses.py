#!/usr/bin/env python3
"""Tables on the origin of the gaps. Every input is optional; each writes its own table.

    python mechanism_analyses.py --out OUTDIR [--examinations EX --structures DIR --annotation-classes JSONL]
        [--released DIR --meta meta.csv] [--released-narrowing JSONL] [--lumen DIR] [--flare JSONL] [--experiment DIR --cases JSON --cuts JSONL --epochs N [--experiment-repeat DIR]]
        [--experiment-diameters JSONL] [--experiment-diameters-repeat JSONL]
        [--gap-origin JSONL --meta meta.csv] [--boundary-profile JSONL] [--contact-area JSONL] [--variant-narrowing A,B]

structures.csv     21 junctions between labels that divide one structure: how often they are open in the released annotations
                   and in the predictions of the cohorts (structure_junctions.py), and the rank correlation between the two
gap_origin.csv     where the gaps of the network lie in its labels, what the CT holds in the gaps of the labels, and what predicts a gap (gap_origin.py)
inheritance.csv    the same CT: is the prediction open where its own annotation is open, and joined where it is joined
overlap_own.csv    the same CT: the Dice score of the prediction with its own annotation, and whether the prediction is disconnected
variant_narrowing.csv  the diameter measurement on the labels of the other settings and of VISTA3D (second_reference.py labels)
labels_narrow.csv  the narrowing of the joined annotations and of the predictions on the same CTs (second_reference.py)
lumen.csv          the width of the vessel on the CT where the mask is narrowest (ct_lumen.py)
profile.csv        the width of the mask and of the vessel on the CT along the vein (ct_lumen.py)
label_ends.csv     the width of the mask where two labels meet, in annotation and prediction (boundary_profile.py)
contact_area.csv   the area of contact between neighboring labels, in annotation and prediction (contact_area.py)
flare.csv          the diameter with the vena cava label of the FLARE22 challenge (second_reference.py)
experiment.csv     the networks trained on joined labels and on labels that were cut (label_experiment.py), and experiment_design.csv; experiment_repeat.csv is
                   the same for a second training of the four networks from other starting weights
experiment_diameters.csv  the diameter measurement on the labels of these networks and of TotalSegmentator in the same examinations;
                   experiment_diameters_repeat.csv is the same for the second training
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import further_analyses as FA  # noqa: E402

AN, RS, KEY = FA.AN, FA.RS, FA.KEY
MIN_VOXELS, END_MM, MIN_CASES = 100, 10.0, 50          # both labels; an open junction near the end of the scan; per source
LEFT = "inferior_vena_cava to iliac_vena_left"
ILIAC = {"ivc_lciv": "IVC to left iliac vein", "ivc_rciv": "IVC to right iliac vein",
         "aorta_iliac_artery_left": "Aorta to left common iliac artery", "aorta_iliac_artery_right": "Aorta to right common iliac artery"}


def rows_of(path):
    path = pathlib.Path(path)
    return [json.loads(line) for p in (sorted(path.glob("*.jsonl")) if path.is_dir() else [path]) for line in open(p)]


def checked(records, what):
    bad = [r["case"] for r in records if r["status"] != "ok"]
    if bad:
        raise ValueError(f"{what}: {len(bad)} failed, first {bad[:5]}")
    keys = [(r.get("cohort", "released"), r["case"]) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{what}: an examination was processed twice")
    return records


# --- 21 junctions ---------------------------------------------------------------------------

def judged(record, name, classes):
    """(open, gap in mm, share of background, reason for leaving it out) of one junction; the left iliac vein uses the class of the main analysis."""
    q = record["junctions"][name]
    if "linked" not in q or min(q["n"]) < MIN_VOXELS:
        return None, np.nan, np.nan, "label absent or below 100 voxels"
    linked = q["linked"]
    if name == LEFT:
        linked = classes[(record.get("cohort", "released"), record["case"])] != "disconnected"
    if linked:
        return False, np.nan, np.nan, ""
    if q["end_mm"] < END_MM:
        return None, np.nan, np.nan, "at the end of the scan"
    return True, q["gap_mm"], np.nan if q["between"] is None else q["between"], ""


def region(name):
    """The part of the body to which a junction belongs; junctions of one part are not independent of each other."""
    for part, words in (("iliac veins", ("iliac_vena",)), ("iliac arteries", ("iliac_artery",)), ("arteries of the neck and arm", ("carotid", "subclavian", "brachiocephalic_trunk")),
                        ("veins of the chest", ("brachiocephalic_vein",)), ("heart", ("heart",)), ("digestive tract", ("stomach", "duodenum", "small_bowel")), ("nervous system", ("brain",))):
        if any(w in name for w in words):
            return part
    raise ValueError(name)


def structures(annotations, predictions, classes):
    rows, points = [], []
    for name in annotations[0]["junctions"]:
        pair = {"junction": name}
        for source, records in (("annotations", annotations), ("predictions", predictions)):
            d = pd.DataFrame([(r.get("cohort", "released"), r.get("participant", r["case"]), *judged(r, name, classes)) for r in records],
                             columns=["cohort", "participant", "open", "gap", "between", "why"])
            ok = d[d.open.notna()].reset_index(drop=True)
            r = RS.rate(ok, ok.open.astype(bool)) if len(ok) else {"n": 0}
            gaps = ok[ok.open.astype(bool)]
            rows.append({"junction": name, "source": source, **r, "median_gap_mm": gaps.gap.median(), "background_pct": 100 * gaps.between.mean(),
                         "at_the_end_of_the_scan": int(d.why.eq("at the end of the scan").sum())})
            pair[source], pair[f"n_{source}"] = r.get("pct"), r["n"]
        points.append(pair)
    p = pd.DataFrame(points)
    used = p[(p.n_annotations >= MIN_CASES) & (p.n_predictions >= MIN_CASES)]
    for label, part in (("all junctions", used), ("without the iliac veins", used[~used.junction.str.contains("iliac_vena")]),
                        ("without any iliac vessel", used[~used.junction.str.contains("iliac")])):
        rows.append({"junction": label, "source": "rank correlation of the open shares", **rank_correlation(part.annotations, part.predictions, part.junction.map(region)),
                     "mean_difference": float((part.annotations - part.predictions).abs().mean())})
    parts = used.junction.map(region)
    for left_out in dict.fromkeys(parts):
        part = used[parts != left_out]
        rows.append({"junction": f"without the {left_out}", "source": "rank correlation, one part of the body left out", "n": len(part), "groups": part.junction.map(region).nunique(),
                     "rho": float(sps.spearmanr(part.annotations, part.predictions).statistic)})
    for source in ("annotations", "predictions"):
        rows.append({"junction": "median junction", "source": source, "n": int(used[source].notna().sum()), "pct": float(used[source].median()),
                     "lowest": float(used[source].min()), "highest": float(used[source].max()), "below_10": int((used[source] < 10).sum())})
    return pd.DataFrame(rows)


# --- the same CT ----------------------------------------------------------------------------

def is_open(measured, name):
    if name == "ivc_lciv":
        return None if measured["class26"] == "nonmeasurable" else measured["class26"] == "disconnected"
    j = measured["junctions"][name]
    return None if j.get("linked") is None or j.get("second_touches_border") else not j["linked"]


def gap_of(measured, name):
    return measured["bridging_gap_mm"] if name == "ivc_lciv" else measured["junctions"][name]["gap_mm"]


def inheritance(records, split):
    """Prediction against annotation on the inference grid, for the CTs of the released dataset."""
    rows = []
    for name, text in ILIAC.items():
        d = pd.DataFrame([{"cohort": "released", "participant": r["case"], "split": split[r["case"]], "annotation": is_open(r["annotation"], name),
                           "prediction": is_open(r["inference"], name), "r": r} for r in records])
        d = d[d.annotation.notna() & d.prediction.notna()].reset_index(drop=True)
        d["annotation"], d["prediction"] = d.annotation.astype(bool), d.prediction.astype(bool)
        for group, part in (("all", d), ("training and validation part", d[d.split != "test"]), ("test part", d[d.split == "test"])):
            part = part.reset_index(drop=True)
            for q, sub, value in (("annotation open", part, part.annotation), ("prediction open", part, part.prediction),
                                  ("prediction open where the annotation is open", part[part.annotation], part.prediction[part.annotation]),
                                  ("prediction open where the annotation is joined", part[~part.annotation], part.prediction[~part.annotation])):
                rows.append({"junction": text, "group": group, "quantity": q, **RS.rate(sub.reset_index(drop=True), value.reset_index(drop=True))})
            table = pd.crosstab(part.annotation, part.prediction).reindex(index=[False, True], columns=[False, True], fill_value=0)
            exact = sps.fisher_exact(table.to_numpy()).pvalue
            rows.append({"junction": text, "group": group, "quantity": "difference between the two", **RS.rate_difference(part, part.prediction, part.annotation), "p": exact, "method": "exact test"})
        both = d[d.annotation & d.prediction].reset_index(drop=True)
        gaps = pd.DataFrame({"a": [gap_of(r["annotation"], name) for r in both.r], "p": [gap_of(r["inference"], name) for r in both.r]})
        if len(gaps) >= 20:
            rows.append({"junction": text, "group": "all", "quantity": "rank correlation of the gap sizes", **rank_correlation(gaps.a, gaps.p)})
            for key, q in (("a", "annotation"), ("p", "prediction")):
                rows.append({"junction": text, "group": "all", "quantity": f"gap in the {q}, both open", **RS.median(both.assign(value=gaps[key]), "value")})
    return pd.DataFrame(rows)


def overlap_own(records):
    """Overlap of the prediction with its own annotation, of the kind on which the network was trained, against connection."""
    d = pd.DataFrame([{"cohort": "released", "participant": r["case"], "ivc": r["dice"]["inferior_vena_cava"], "left": r["dice"]["iliac_vena_left"],
                       "open": is_open(r["inference"], "ivc_lciv"), "annotation": is_open(r["annotation"], "ivc_lciv")} for r in records])
    d = d[d.open.notna()].reset_index(drop=True)
    d["open"], low = d.open.astype(bool), d[["ivc", "left"]].astype(float).min(axis=1)
    rows = []
    for group, use in (("all", low.ge(0)), ("Dice of both labels at least 0.9", low.ge(0.9)), ("Dice of a label below 0.9", low.lt(0.9)), ("Dice of both labels at least 0.95", low.ge(0.95))):
        part = d[use].reset_index(drop=True)
        rows.append({"group": group, "quantity": "disconnected", **RS.rate(part, part.open)})
    for group, use in (("disconnected", d.open), ("joined", ~d.open)):
        for name in ("ivc", "left"):
            rows.append({"group": group, "quantity": f"Dice, {name}", **RS.median(d[use].reset_index(drop=True).assign(value=lambda x: x[name].astype(float)), "value")})  # noqa: B023
    return pd.DataFrame(rows)


def content_of(hu, core, sd):
    """The rule of analyse.corridor_content: the attenuation of a place against the range of the two trunks beside it."""
    width = max(20.0, 2 * max(sd))
    return "brighter" if hu > max(core) + width else "vein-like" if hu >= min(core) - width else "fat" if hu < -20 else "darker"


def origin(records, meta):
    """Where the gaps of the network lie in its labels, what the CT holds in the gaps of the labels, and what predicts a gap of the network."""
    import statsmodels.api as sm
    rows = []
    for name in records[0]["junctions"]:
        use = [r for r in records if r["junctions"][name]["state"] == "ok"]
        flat = []
        for r in use:
            q = r["junctions"][name]
            truth, found, about = q["annotation"], q["prediction"], meta[r["case"]]
            line = {"cohort": "released", "participant": r["case"], "split": about["split"], "annotation": not truth["joined"], "prediction": not found["joined"],
                    "female": {"f": 1.0, "m": 0.0}.get(about["gender"], np.nan), "decade": pd.to_numeric(about["age"], errors="coerce") / 10,
                    "hu": np.nan if None in truth["core_hu"] else float(np.mean(truth["core_hu"]))}
            for source, part in (("annotation", truth), ("prediction", found)):
                gap = part.get("gap", {"n": 0})
                line[f"{source}_gap_n"] = gap["n"]
                line[f"{source}_gap_vessel"] = 100 * gap["vessel"] / gap["n"] if gap["n"] else np.nan
                line[f"{source}_gap_empty"] = 100 * gap["unlabeled"] / gap["n"] if gap["n"] else np.nan
            line["trunk_end"], line["branch_end"] = found["trunk_z"][0] - truth["trunk_z"][0], found["branch_z"][1] - truth["branch_z"][1]
            line["apart"] = float(np.linalg.norm(np.subtract(found["gap_xyz"], truth["gap_xyz"]))) if "gap_xyz" in found and "gap_xyz" in truth else np.nan
            distinct = None not in truth["core_hu"] and r["muscle_hu"] is not None and min(truth["core_hu"]) - r["muscle_hu"] >= 40
            for source, part in (("annotation", truth), ("prediction", found)):
                known = distinct and "hu" in part and part["hu"]["gap"] is not None
                line[f"{source}_content"] = content_of(part["hu"]["gap"], truth["core_hu"], truth["core_sd"]) if known else None
                line[f"{source}_beside"] = [content_of(v, truth["core_hu"], truth["core_sd"]) for v in part["hu"]["beside"] if v is not None] if known else []
            flat.append(line)
        d = pd.DataFrame(flat)
        for group, part in (("all", d), ("training and validation part", d[d.split != "test"]), ("test part", d[d.split == "test"])):
            part = part.reset_index(drop=True)

            def add(quantity, value, junction=name, label=group):
                rows.append({"junction": junction, "group": label, "quantity": quantity, **value})
            for state, words in ((True, "open"), (False, "joined")):
                gap = part[part.prediction & part.annotation.eq(state) & part.prediction_gap_n.gt(0)].reset_index(drop=True)
                add(f"gap of the prediction, annotation {words}: at least half without a label in the annotation", RS.rate(gap, gap.prediction_gap_empty >= 50))
                add(f"gap of the prediction, annotation {words}: at least half vessel in the annotation", RS.rate(gap, gap.prediction_gap_vessel >= 50))
                if len(gap) >= 10:
                    add(f"gap of the prediction, annotation {words}: share without a label in the annotation", RS.median(gap, "prediction_gap_empty"))
                    add(f"gap of the prediction, annotation {words}: share vessel in the annotation", RS.median(gap, "prediction_gap_vessel"))
            empty = part[part.annotation & part.annotation_gap_n.gt(0)].reset_index(drop=True)
            add("gap of the annotation: at least half vessel in the prediction", RS.rate(empty, empty.annotation_gap_vessel >= 50))
            add("open", RS.rate(part, part.prediction))
            far = part[part.apart.notna()].reset_index(drop=True)
            if len(far) >= 10:
                add("distance between the centers of the two gaps, mm", RS.median(far, "apart"))
                add("centers of the two gaps within 10 mm", RS.rate(far, far.apart <= 10))
            for column, words in (("trunk_end", "lower end of the trunk"), ("branch_end", "upper end of the branch")):
                if len(part) >= 10:
                    add(f"{words}, prediction minus annotation, mm", RS.paired_median(part, column))
                    add(f"{words}, within 5 mm of the annotation", RS.rate(part, part[column].abs() <= 5))
            for source in ("annotation", "prediction"):
                judged_ = part[part[f"{source}_content"].notna()].reset_index(drop=True)
                add(f"gap of the {source} is vein-like", RS.rate(judged_, judged_[f"{source}_content"].eq("vein-like")))
                pairs = [(k, v) for k, values in judged_[f"{source}_beside"].items() for v in values]
                if pairs:
                    add(f"10 mm beside the gap of the {source} is vein-like", RS.rate(judged_.loc[[k for k, _ in pairs], ["cohort", "participant"]].reset_index(drop=True), np.array([v == "vein-like" for _, v in pairs])))
        known = d.dropna(subset=["female", "decade", "hu"]).reset_index(drop=True)
        if known.annotation.sum() < 20 or known.prediction.sum() < 20:
            continue
        terms = pd.DataFrame({"gap in the annotation": known.annotation.astype(float), "attenuation, per 20 HU": known.hu / 20, "female": known.female, "age, per 10 years": known.decade})
        fit = sm.Logit(known.prediction.astype(float), sm.add_constant(terms)).fit(disp=0)
        bounds = np.exp(fit.conf_int())
        rows += [{"junction": name, "group": "all", "quantity": f"odds ratio, {t}", "n": len(known), "events": int(known.prediction.sum()), "odds_ratio": float(np.exp(fit.params[t])),
                  "or_lo": float(bounds.loc[t, 0]), "or_hi": float(bounds.loc[t, 1]), "p": float(fit.pvalues[t])} for t in terms]
        for label, columns in (("the annotation alone", ["gap in the annotation"]), ("attenuation, sex, and age", [c for c in terms if c != "gap in the annotation"]), ("all four", list(terms))):
            score = pd.Series(sm.Logit(known.prediction.astype(float), sm.add_constant(terms[columns])).fit(disp=0).predict())
            frame = known.assign(score=score)
            rows.append({"junction": name, "group": "all", "quantity": f"area under the curve, {label}", "n": len(known), "pct": 100 * FA.area_under_curve(score, known.prediction), **FA.curve_interval(frame, "score", known.prediction)})
    return pd.DataFrame(rows)


def rank_correlation(a, b, groups=None, n_boot=2000):
    """Spearman correlation with a bootstrap interval; whole groups are drawn together where they are given."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng, groups = np.random.default_rng(RS.SEED), np.arange(len(a)) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in dict.fromkeys(groups.tolist())]
    boot = []
    for _ in range(n_boot):
        chosen = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if len(set(a[chosen])) > 1 and len(set(b[chosen])) > 1:
            boot.append(sps.spearmanr(a[chosen], b[chosen]).statistic)
    return {"n": len(a), "groups": len(members), "rho": float(sps.spearmanr(a, b).statistic), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975))}


def variant_narrowing(records, people=None, main=None):
    """The diameter measurement on the labels of another setting or model, on the grid of that network.

    `people` maps (cohort, case) to the participant; without it every examination counts as its own participant.
    `main` holds the columns `path`, `narrowing`, `distal`, and `smallest` of the main run on its inference grid, by cohort and
    case. The left iliac vein is then also compared with the main run within each examination."""
    people = people or {}
    rows = []
    for variant in dict.fromkeys(r["variant"] for r in records):
        for vessel in ("vein", "artery"):
            d = pd.DataFrame([{"cohort": r["cohort"], "case": r["case"], "participant": people.get((r["cohort"], r["case"]), f"{r['cohort']}:{r['case']}"), "present": r[vessel].get("class26", r[vessel].get("status")) not in ("nonmeasurable", "empty label", "the parent vessel lies outside the crop"),
                               "path": r[vessel].get("path"), "narrowing": r[vessel].get("narrowing_pct"), "from_change": r[vessel].get("lowest_to_label_change_mm"),
                               "distal": r[vessel].get("reference_d_mm"), "smallest": r[vessel].get("minimum_d_mm")} for r in records if r["variant"] == variant])
            d = d[d.present].reset_index(drop=True)
            d[["narrowing", "from_change", "distal", "smallest"]] = d[["narrowing", "from_change", "distal", "smallest"]].astype(float)
            known = d[d.narrowing.notna()].reset_index(drop=True)
            base = {"variant": variant, "vessel": vessel}
            rows += [{**base, "quantity": "no path", **RS.rate(d, d.path.ne(True))}, {**base, "quantity": "narrowing", **RS.median(known, "narrowing")},
                     {**base, "quantity": "narrowing above 50 percent", **RS.rate(known, known.narrowing > 50)},
                     {**base, "quantity": "no path or narrowing above 50 percent", **RS.rate(d, d.path.ne(True) | (d.narrowing > 50))}]
            place = known[known.from_change.notna()].reset_index(drop=True)
            if len(place):
                rows.append({**base, "quantity": "narrowest point within 3 mm of a label boundary", **RS.rate(place, place.from_change <= 3)})
            if main is not None and vessel == "vein":
                rows += [{**base, **row} for row in against_main(d, main)]
    return pd.DataFrame(rows)


def against_main(d, main):
    """This run and the main run in the same examinations: failure of the measurement in all, and narrowing where both had a path."""
    both = d.merge(main[main.present][["cohort", "case", "path", "narrowing", "distal", "smallest"]], on=["cohort", "case"], suffixes=("", "_main"), validate="one_to_one")
    failed = lambda path, narrowing: path.ne(True) | (narrowing > 50)  # noqa: E731
    before, after = failed(both.path_main, both.narrowing_main), failed(both.path, both.narrowing)
    pair = both[both.narrowing.notna() & both.narrowing_main.notna()].reset_index(drop=True)
    pair["difference"] = pair.narrowing - pair.narrowing_main
    return [{"quantity": "no path or narrowing above 50 percent, main run", **RS.rate(both, before)},
            {"quantity": "no path or narrowing above 50 percent, this run minus main run", **RS.change(both, before, after)},
            *({"quantity": f"{name}, both with a result, {run} run", **RS.median(pair, column + end)}
              for name, column in (("narrowing", "narrowing"), ("smallest diameter (mm)", "smallest"), ("distal diameter (mm)", "distal")) for run, end in (("main", "_main"), ("this", ""))),
            {"quantity": "narrowing, this run minus main run", **RS.paired_median(pair, "difference")},
            {"quantity": "narrowing above 50 percent, both with a result, this run minus main run", **RS.change(pair, pair.narrowing_main > 50, pair.narrowing > 50)}]


def labels_narrow(records):
    """Narrowing of the joined annotations, and of the predictions on the same CTs."""
    rows = []
    for vessel in ("vein", "artery"):
        d = pd.DataFrame([{"cohort": "released", "participant": r["case"], **{s: r[s][vessel].get("narrowing_pct") for s in ("annotation", "prediction")}} for r in records])
        d[["annotation", "prediction"]] = d[["annotation", "prediction"]].astype(float)
        both = d[d.annotation.notna() & d.prediction.notna()].reset_index(drop=True)
        both["change"] = both.prediction - both.annotation
        for source in ("annotation", "prediction"):
            for group, part in (("all with a result", d[d[source].notna()].reset_index(drop=True)), ("both with a result", both)):
                rows.append({"vessel": vessel, "source": source, "group": group, "quantity": "narrowing", **RS.median(part, source)})
                rows.append({"vessel": vessel, "source": source, "group": group, "quantity": "narrowing above 50 percent", **RS.rate(part, part[source] > 50)})
        if len(both) >= 20:
            rows.append({"vessel": vessel, "source": "prediction minus annotation", "group": "both with a result", "quantity": "change of narrowing", **RS.paired_median(both, "change")})
            rows.append({"vessel": vessel, "source": "rank correlation", "group": "both with a result", "quantity": "narrowing", **rank_correlation(both.annotation, both.prediction)})
    return pd.DataFrame(rows)


# --- the CT itself --------------------------------------------------------------------------

def lumen(m, records):
    """The width on the CT, in the examinations with adequate opacification of the veins and a path."""
    import ct_lumen as CL
    chosen = m[m.vein_core_hu >= 100][KEY + ["participant", "native_class26", "native_disc"]]
    by_case = {(r["cohort"], r["case"]): r for r in records}
    rows = []
    for vessel in ("vein", "artery"):
        states = [by_case[key][vessel]["state"] for key in zip(chosen.cohort, chosen.case)]
        if vessel == "vein":           # the path is that of the main analysis, which looks at the whole label of the vena cava and not at its lower part
            states = ["no path" if disconnected else state for state, disconnected in zip(states, chosen.native_disc)]
        rows.append({"vessel": vessel, "width": "", "quantity": "examinations, veins adequately opacified", "n": len(chosen)})
        for state in ("no path", "not bright enough", "measured"):
            rows.append({"vessel": vessel, "width": "", "quantity": f"state: {state}", **RS.rate(chosen.reset_index(drop=True), np.array(states) == state)})
        for width, source, name in (("local", "ct", "largest circle at the path"), ("local", "strict", "largest circle at the path, strict threshold"),
                                    ("front", "ct", "front to back"), ("front", "strict", "front to back, strict threshold"), ("area", "ct", "diameter of equal area")):
            d = pd.DataFrame([{**{k: getattr(c, k) for k in KEY + ["participant"]}, "native_class26": c.native_class26, **(CL.compare(by_case[(c.cohort, c.case)][vessel], width, source) if s == "measured" else {})} for c, s in zip(chosen.itertuples(), states)])
            d = d[d.mask_mm.notna() & d.mask_reference_mm.notna()].reset_index(drop=True)
            ok = d[d.ct_mm.notna() & d.ct_reference_mm.notna()].reset_index(drop=True)
            ok["site_difference"], ok["reference_difference"] = ok.ct_mm - ok.mask_mm, ok.ct_reference_mm - ok.mask_reference_mm
            ok["narrowing_difference"] = ok.ct_narrowing_there_pct - ok.mask_narrowing_pct

            def add(quantity, value):
                rows.append({"vessel": vessel, "width": name, "quantity": quantity, **value})  # noqa: B023
            add("measured on the mask", {"n": len(d)})
            add("lumen found on the CT at both places", RS.rate(d, d.ct_mm.notna() & d.ct_reference_mm.notna()))
            add("no result on the CT at the narrowest point", RS.rate(d, d.ct_mm.isna()))
            if len(ok) < 10:
                continue
            for quantity, column in (("mask, narrowest point", "mask_mm"), ("CT, same point", "ct_mm"), ("mask, farther along", "mask_reference_mm"), ("CT, farther along", "ct_reference_mm"),
                                     ("narrowing on the mask", "mask_narrowing_pct"), ("narrowing on the CT, same point", "ct_narrowing_there_pct")):
                add(quantity, RS.median(ok, column))
            for quantity, column in (("CT minus mask, narrowest point", "site_difference"), ("CT minus mask, farther along", "reference_difference"), ("narrowing, CT minus mask", "narrowing_difference")):
                add(quantity, RS.paired_median(ok, column))
            add("narrowing above 50 percent on the mask", RS.rate(ok, ok.mask_narrowing_pct > 50))
            add("narrowing above 50 percent on the CT, same point", RS.rate(ok, ok.ct_narrowing_there_pct > 50))
            high = ok[ok.mask_narrowing_pct > 50].reset_index(drop=True)
            if len(high) >= 10:
                add("above 50 percent on the mask, 50 percent or less on the CT", RS.rate(high, high.ct_narrowing_there_pct <= 50))
            whole = ok[ok.ct_minimum_mm.notna()].reset_index(drop=True)
            add("narrowing on the CT, its own narrowest point", RS.median(whole, "ct_narrowing_pct"))
            add("narrowing above 50 percent on the CT, its own narrowest point", RS.rate(whole, whole.ct_narrowing_pct > 50))
            for cohort in sorted(whole.cohort.unique()):
                add(f"examinations of {cohort} among those with a narrowest point on the CT", {"events": int(whole.cohort.eq(cohort).sum()), "n": len(whole), "pct": 100 * float(whole.cohort.eq(cohort).mean())})
            severe, wide = whole[whole.mask_narrowing_pct > 50].reset_index(drop=True), whole[whole.mask_narrowing_pct <= 50].reset_index(drop=True)
            if len(severe) >= 10:
                add("above 50 percent on the mask, 50 percent or less on the CT, its own narrowest point", RS.rate(severe, severe.ct_narrowing_pct <= 50))
            if len(wide) >= 10:
                add("50 percent or less on the mask, above 50 percent on the CT, its own narrowest point", RS.rate(wide, wide.ct_narrowing_pct > 50))
            add("narrowing above 50 percent, mask minus CT, its own narrowest point", RS.change(whole, whole.ct_narrowing_pct > 50, whole.mask_narrowing_pct > 50))
            # the definition of a clinically meaningful error, with the CT as the comparison
            error = (ok.ct_mm - ok.mask_mm).abs().ge(2) | (ok.ct_narrowing_there_pct > 50).ne(ok.mask_narrowing_pct > 50)
            add("meaningful error of the mask against the CT", RS.rate(ok, error))
            for name_, kind in (("directly connected", "direct"), ("right-iliac-mediated", "right_iliac_mediated")):
                if vessel == "vein":
                    use = ok.native_class26.eq(kind)
                    add(f"meaningful error of the mask against the CT, {name_}", RS.rate(ok[use].reset_index(drop=True), error[use].to_numpy()))
    return pd.DataFrame(rows)


POSITIONS, HALF_BIN = tuple(range(-30, 41, 5)), 1.0


def along(s, label, values, start):
    """The median of each width within 1 mm of the positions around the end of the trunk label; negative is on the side of the trunk."""
    out = {}
    for name, v in values.items():
        v = np.array([np.nan if x is None else x for x in v], float)
        near = {x: v[(np.abs(s - start - x) <= HALF_BIN) & np.isfinite(v)] for x in POSITIONS}
        out.update({(name, x): float(np.median(w)) for x, w in near.items() if len(w)})
    return out


def end_of_trunk(s, label):
    """Where the label of the trunk ends for good on the way to the branch; None if the path does not hold both labels."""
    trunk, branch = np.flatnonzero(label == 1), np.flatnonzero(label == 2)
    return None if not len(trunk) or not len(branch) or trunk[-1] + 1 >= len(s) else float(s[trunk[-1]] + s[trunk[-1] + 1]) / 2


def profile_rows(frames, base):
    d = pd.DataFrame(frames)
    rows = []
    for name, x in [c for c in d.columns if isinstance(c, tuple)]:
        part = d[d[(name, x)].notna()].reset_index(drop=True)
        if len(part) >= 10:
            rows.append({**base, "width": name, "position_mm": x, **RS.median(part.assign(value=part[(name, x)])[["cohort", "participant", "value"]], "value")})
    return rows


def profile(m, records):
    """Width of the mask and of the lumen on the CT along the vessel, around the end of the label of the trunk."""
    chosen = m[m.vein_core_hu >= 100][KEY + ["participant", "native_class26", "native_disc"]]
    by_case, rows = {(r["cohort"], r["case"]): r for r in records}, []
    for vessel in ("vein", "artery"):
        frames = []
        for c in chosen.itertuples():
            q = by_case[(c.cohort, c.case)][vessel]
            if q["state"] != "measured" or (vessel == "vein" and c.native_disc):
                continue
            s, label = np.asarray(q["s_mm"], float), np.asarray(q["label"])
            start = end_of_trunk(s, label)
            if start is not None:
                values = {"mask, front to back": q["mask_front_mm"], "CT, front to back": q["ct_front_mm"], "CT, front to back, strict threshold": q["strict_front_mm"], "mask, diameter of equal area": q["d_mm"]}
                frames.append({"cohort": c.cohort, "participant": c.participant, "kind": c.native_class26, **along(s, label, values, start)})
        groups = [("all", frames)] + ([(t, [f for f in frames if f["kind"] == k]) for t, k in (("directly connected", "direct"), ("right-iliac-mediated", "right_iliac_mediated"))] if vessel == "vein" else [])
        for group, part in groups:
            rows += profile_rows(part, {"source": "cohorts", "vessel": vessel, "group": group})
    return pd.DataFrame(rows)


SIDE_MM, HALF, FULL = (20.0, 40.0), 50.0, 80.0
WIDTHS = (("not joined", lambda w: w.eq(0)), ("joined, below 50 percent", lambda w: w.gt(0) & w.lt(HALF)), ("50 to below 80 percent", lambda w: w.ge(HALF) & w.lt(FULL)), ("80 percent or more", lambda w: w.ge(FULL)))


def boundary_width(q):
    """Diameter of the mask where the label of the trunk ends, in percent of the narrower of its two sides 20 to 40 mm away.

    Zero where the labels are not joined; missing where the vessel is not labeled far enough on both sides."""
    if q["state"] != "ok":
        return np.nan
    if not q["joined"]:
        return 0.0
    if "path" not in q:
        return np.nan
    s, d, label = (np.asarray(q["path"][k], float) for k in ("s_mm", "d_mm", "label"))
    start = end_of_trunk(s, label)
    if start is None:
        return np.nan
    here = d[np.abs(s - start) <= HALF_BIN]
    sides = [d[(k * (s - start) >= SIDE_MM[0]) & (k * (s - start) <= SIDE_MM[1])] for k in (-1, 1)]
    if not len(here) or min(map(len, sides)) < 5:
        return np.nan
    return 100 * float(np.median(here)) / min(float(np.median(x)) for x in sides)


def label_ends(records, origins, split):
    """The width at the boundary of two labels, in the annotation and in the prediction of the same CT."""
    level = {r["case"]: {v: q["annotation"]["core_hu"] for v, q in r["junctions"].items() if q["state"] == "ok"} for r in origins}
    rows = []
    for name in records[0]["junctions"]:
        d = pd.DataFrame([{"cohort": "released", "participant": r["case"], "split": split[r["case"]], "hu": min(h) if None not in (h := level[r["case"]].get(name, [None])) else np.nan,
                           **{source: boundary_width(r["junctions"][name][source]) for source in ("annotation", "prediction")}} for r in records])

        def add(group, source, quantity, value):
            rows.append({"junction": name, "group": group, "source": source, "quantity": quantity, **value})  # noqa: B023
        for source in ("annotation", "prediction"):
            part = d[d[source].notna()].reset_index(drop=True)
            for text, rule in WIDTHS:
                add("all", source, text, RS.rate(part, rule(part[source])))
            joined = part[part[source] > 0].reset_index(drop=True)
            add("joined", source, "width at the boundary", RS.median(joined, source))
        both = d[d.annotation.gt(0) & d.prediction.gt(0)].reset_index(drop=True)
        both["change"] = both.prediction - both.annotation
        groups = (("joined in both", both), ("joined in both, test part", both[both.split == "test"]), ("joined in both, adequately opacified", both[both.hu >= 100]))
        for group, part in groups:
            part = part.reset_index(drop=True)
            if len(part) >= 10:
                for source in ("annotation", "prediction"):
                    add(group, source, "width at the boundary", RS.median(part, source))
                add(group, "prediction minus annotation", "width at the boundary", RS.paired_median(part, "change"))
        add("joined in both", "rank correlation", "width at the boundary", rank_correlation(both.annotation, both.prediction))
        full = d[d.annotation.ge(FULL) & d.prediction.notna()]
        for group, part in (("annotation at 80 percent or more", full), ("annotation at 80 percent or more, test part", full[full.split == "test"]), ("annotation at 80 percent or more, adequately opacified", full[full.hu >= 100])):
            part = part.reset_index(drop=True)
            if part.empty:
                continue
            for text, rule in WIDTHS:
                add(group, "prediction", text, RS.rate(part, rule(part.prediction)))
            add(group, "prediction", "not joined or below 50 percent", RS.rate(part, part.prediction < HALF))
    return pd.DataFrame(rows)


def contact_area(records, split):
    """How much of the annotated contact between two labels the prediction of the same CT keeps, at every junction of the vascular network."""
    rows, points = [], []
    for name in records[0]["junctions"]:
        d = pd.DataFrame([{"cohort": "released", "participant": r["case"], "split": split[r["case"]], "size": min(min(q["n"]) for q in r["junctions"][name].values()),
                           **{f"{k}_{source}": q[k] for source, q in r["junctions"][name].items() for k in ("area_mm2", "touch")}} for r in records])
        d = d[d["size"] >= MIN_VOXELS].reset_index(drop=True)
        if len(d) < MIN_CASES:
            continue
        for source in ("annotation", "prediction"):
            rows.append({"junction": name, "quantity": f"labels do not touch, {source}", **RS.rate(d, ~d[f"touch_{source}"].astype(bool))})
        both = d[d.area_mm2_annotation > 0].reset_index(drop=True)
        both["kept"] = 100 * both.area_mm2_prediction / both.area_mm2_annotation
        for source in ("annotation", "prediction"):
            rows.append({"junction": name, "quantity": f"contact area in the {source}, mm2", **RS.median(both, f"area_mm2_{source}")})
        rows.append({"junction": name, "quantity": "contact area kept, percent", **RS.median(both, "kept")})
        rows.append({"junction": name, "quantity": "more than half of the contact area lost", **RS.rate(both, both.kept < 50)})
        rows.append({"junction": name, "quantity": "all contact lost", **RS.rate(both, both.kept.eq(0))})
        test = both[both.split == "test"].reset_index(drop=True)
        if len(test) >= 5:
            rows.append({"junction": name, "quantity": "contact area kept, percent, test part", **RS.median(test, "kept")})
        points.append({"junction": name, "apart": 100 * float((~d.touch_annotation.astype(bool)).mean()), "kept": float(both.kept.median()), "lost": 100 * float((both.kept < 50).mean()), "area": float(both.area_mm2_annotation.median())})
    p = pd.DataFrame(points)
    for label, part in (("all junctions", p), ("without the iliac veins", p[~p.junction.str.contains("iliac_vena")])):
        parts = part.junction.map(region)
        rows.append({"junction": label, "quantity": "rank correlation, annotations that do not touch and contact area kept", **rank_correlation(part.apart, part.kept, parts)})
        rows.append({"junction": label, "quantity": "rank correlation, annotations that do not touch and more than half lost", **rank_correlation(part.apart, part.lost, parts)})
        rows.append({"junction": label, "quantity": "rank correlation, contact area in the annotation and contact area kept", **rank_correlation(part.area, part.kept, parts)})
    others = p[~p.junction.str.contains("iliac_vena")]
    rows.append({"junction": "the other junctions", "quantity": "contact area kept, percent: range of the medians", "n": len(others), "lowest": float(others.kept.min()), "highest": float(others.kept.max()), "median": float(others.kept.median())})
    return pd.DataFrame(rows)


# --- a second dataset with a reference label of the vena cava -------------------------------

def flare(records):
    """FLARE22: how many CTs reach far enough for each question, and what the exchange of the label changes in them. Its CTs
    end near the confluence, so the diameter farther along, and with it the narrowing in percent, is seldom available."""
    use = [r for r in records if r["predicted"]["class26"] != "nonmeasurable"]
    both = [r for r in use if r["reference"]["class26"] != "nonmeasurable"]
    number = lambda r, s, k: np.nan if r[s].get(k) is None else float(r[s][k])  # noqa: E731
    size = [r for r in both if np.isfinite([number(r, s, "minimum_d_mm") for s in ("predicted", "reference")]).all()]
    whole = [r for r in size if np.isfinite([number(r, s, "narrowing_pct") for s in ("predicted", "reference")]).all()]
    rows = [{"quantity": q, "source": "count", "n": len(records), "events": len(part)}
            for q, part in (("vena cava and left iliac vein predicted", use), ("connectivity measurable with both vena cava labels", both),
                            ("smallest diameter measurable with both", size), ("narrowing measurable with both", whole))]
    base = pd.DataFrame([{k: r[k] for k in KEY} for r in both]).assign(participant=lambda d: d.cohort + ":" + d.case)
    open_ = {s: np.array([r[s]["class26"] == "disconnected" for r in both]) for s in ("predicted", "reference")}
    rows += [{"quantity": "disconnected", "source": s, **RS.rate(base, open_[s])} for s in open_]
    rows.append({"quantity": "disconnected, reference minus predicted", "source": "change", **RS.change(base, open_["predicted"], open_["reference"])})
    lower = pd.DataFrame([{"participant": r["case"], "cohort": "FLARE22", "value": r["reference_ends_lower_mm"]} for r in both])
    rows.append({"quantity": "reference ends lower than predicted, mm", "source": "reference", **RS.median(lower, "value")})
    pairs = pd.DataFrame([{"participant": r["case"], "cohort": "FLARE22", **{s: number(r, s, "minimum_d_mm") for s in open_}} for r in size])
    rows += [{"quantity": "smallest diameter at the junction, mm", "source": s, **RS.median(pairs, s)} for s in open_]
    pairs["change"] = pairs.reference - pairs.predicted
    rows.append({"quantity": "change of the smallest diameter, mm", "source": "reference minus predicted", **RS.paired_median(pairs, "change")})
    return pd.DataFrame(rows)


# --- the experiment -------------------------------------------------------------------------

ARMS = ("intact", "vein", "others", "half")


def experiment(records, m=None):
    """Open junctions per arm, and the paired change from the network that learned from the joined labels. With the
    table of examinations, also the rate of TotalSegmentator at the left iliac vein in the same examinations."""
    arms = [a for a in ARMS if a in records[0]]
    names = [n for n in records[0]["intact"] if n not in ("class26", "dice")]
    rows = []
    for group in ("held-out CTs", "examinations of the cohorts"):
        part = [r for r in records if (r["cohort"] == "released") == (group == "held-out CTs")]
        if not part:
            continue
        base = pd.DataFrame([{k: r[k] for k in ("cohort", "participant")} for r in part])
        for name in names:
            values = {}
            for arm in arms:
                q = [r[arm][name] for r in part]
                present = np.array([min(x["n"]) >= MIN_VOXELS for x in q])
                state = np.array([not x.get("linked", True) for x in q])
                if name == LEFT:
                    state = np.array([r[arm]["class26"] == "disconnected" for r in part])
                values[arm] = present, state
                ok = base[present].reset_index(drop=True)
                rows.append({"group": group, "junction": name, "arm": arm, "quantity": "open", **RS.rate(ok, state[present])})
                gaps = pd.Series([x.get("gap_mm", np.nan) for x, s, p in zip(q, state, present) if s and p], dtype=float)
                if gaps.notna().sum() >= 10:      # fewer gaps are shown as a dash
                    rows.append({"group": group, "junction": name, "arm": arm, "quantity": "gap when open", "n": int(gaps.notna().sum()), "median": gaps.median(),
                                 "q1": gaps.quantile(0.25), "q3": gaps.quantile(0.75)})
            for arm in arms[1:]:
                both = values["intact"][0] & values[arm][0]
                rows.append({"group": group, "junction": name, "arm": arm, "quantity": "open, minus intact",
                             **RS.change(base[both].reset_index(drop=True), values["intact"][1][both], values[arm][1][both])})
        if m is not None and group != "held-out CTs":
            known = m.set_index(KEY).inference_class26.reindex([(r["cohort"], r["case"]) for r in part])
            ok = known.notna().to_numpy()
            rows.append({"group": group, "junction": LEFT, "arm": "TotalSegmentator", "quantity": "open",
                         **RS.rate(base[ok].reset_index(drop=True), known[ok].eq("disconnected").to_numpy())})
        if group == "held-out CTs":
            for arm in arms:
                for label in part[0][arm]["dice"]:
                    d = base.assign(value=[r[arm]["dice"][label] for r in part])
                    rows.append({"group": group, "junction": label, "arm": arm, "quantity": "Dice", **RS.median(d, "value")})
    return pd.DataFrame(rows)


def experiment_diameters(records, m=None):
    """What the diameter measurement returns on the labels of each network: no path, a narrowing above 50%, or neither.

    `records` holds one line per examination and network (label_experiment.py diameters); the network "total" is TotalSegmentator."""
    bad = [(r["case"], r["arm"]) for r in records if r["status"] != "ok"]
    if bad:
        raise ValueError(f"diameters: {len(bad)} failed, first {bad[:5]}")
    person = dict(zip(zip(m.cohort, m.case), m.participant)) if m is not None else {}
    at = {(r["cohort"], r["case"], r["arm"]): r for r in records}
    if len(at) != len(records):
        raise ValueError("an examination occurs twice for the same network")
    arms, rows = [a for a in (*ARMS, "total") if any(k[2] == a for k in at)], []
    for group in ("held-out CTs", "examinations of the cohorts"):
        cases = sorted({k[:2] for k in at if (k[0] == "released") == (group == "held-out CTs")})
        for vessel in ("left_vein", "left_artery") if cases else ():
            part = {arm: pd.DataFrame([{"cohort": c[0], "case": c[1], "participant": person.get(c, c[1]), **at.get((*c, arm), {}).get(vessel, {"state": "absent"})} for c in cases]) for arm in arms}
            part = {arm: d.assign(narrowing_pct=d["narrowing_pct"] if "narrowing_pct" in d else np.nan) for arm, d in part.items() if not d.state.eq("absent").all()}
            state = {}
            for arm, d in part.items():
                if d.state.eq("absent").any() and arm != "total":
                    raise ValueError(f"{group}: the network {arm} did not see every examination")
                usable = ~d.state.isin(["absent", "nonmeasurable"])
                none, severe = d.state.eq("no path"), d.narrowing_pct.gt(50)
                state[arm] = usable.to_numpy(), (none | severe).to_numpy(), d.narrowing_pct.to_numpy(float), (d.minimum_d_mm if "minimum_d_mm" in d else d.narrowing_pct * np.nan).where(d.narrowing_pct.notna()).to_numpy(float)
                here = lambda q, frame, x: rows.append({"group": group, "vessel": vessel, "arm": arm, "quantity": q, **RS.rate(frame.reset_index(drop=True), x)})  # noqa: E731, B023
                here("both labels present", d, usable.to_numpy())
                here("no path", d[usable], none[usable].to_numpy())
                here("no path or narrowing above 50%", d[usable], (none | severe)[usable].to_numpy())
                known = d[d.narrowing_pct.notna()]
                if len(known) >= 10:      # fewer results are shown as a dash
                    here("narrowing above 50%, where measured", known, known.narrowing_pct.gt(50).to_numpy())
                    rows.append({"group": group, "vessel": vessel, "arm": arm, "quantity": "narrowing, %", **RS.median(known.reset_index(drop=True), "narrowing_pct")})
                    here("narrowest point within 3 mm of a change of label", known, known.minimum_to_label_change_mm.le(3).to_numpy())
                    for column, name in (("minimum_d_mm", "smallest diameter, mm"), ("reference_d_mm", "distal diameter, mm")):
                        rows.append({"group": group, "vessel": vessel, "arm": arm, "quantity": name, **RS.median(known.reset_index(drop=True), column)})
            for arm in [a for a in part if a != "intact" and "intact" in part]:
                both = state["intact"][0] & state[arm][0]
                rows.append({"group": group, "vessel": vessel, "arm": arm, "quantity": "no path or narrowing above 50%, minus intact",
                             **RS.change(part["intact"][both].reset_index(drop=True), state["intact"][1][both], state[arm][1][both])})
                for k, name in ((2, "narrowing, minus intact"), (3, "smallest diameter, minus intact")):
                    pair = part["intact"][["cohort", "participant"]].assign(value=state[arm][k] - state["intact"][k]).dropna()
                    if len(pair) >= 10:
                        rows.append({"group": group, "vessel": vessel, "arm": arm, "quantity": name, **RS.paired_median(pair.reset_index(drop=True), "value")})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "structures", "annotation-classes", "released", "gap-origin", "meta", "released-narrowing", "boundary-profile", "contact-area", "variant-narrowing", "lumen", "flare", "experiment", "experiment-repeat", "experiment-diameters", "experiment-diameters-repeat", "cases", "cuts"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    tables = {}
    m = AN.load(args.examinations)[1] if args.examinations else None
    if args.structures:
        annotations = checked(rows_of(pathlib.Path(args.structures) / "annotations.jsonl"), "annotations")
        predictions = checked([r for p in sorted(pathlib.Path(args.structures).glob("predictions_*.jsonl")) for r in rows_of(p)], "predictions")
        classes = {("released", r["case"]): r["class26"] for r in rows_of(args.annotation_classes)}
        classes.update({(c, k): v for c, k, v in zip(m.cohort, m.case, m.inference_class26)})
        tables["structures"] = structures(annotations, predictions, classes)
    if args.released:
        split = {r["image_id"]: r["split"] for r in csv.DictReader(open(args.meta, encoding="utf-8-sig"), delimiter=";")}
        tables["inheritance"] = inheritance(checked(rows_of(args.released), "released"), split)
        tables["overlap_own"] = overlap_own(checked(rows_of(args.released), "released"))
    if args.gap_origin:
        about = {r["image_id"]: r for r in csv.DictReader(open(args.meta, encoding="utf-8-sig"), delimiter=";")}
        tables["gap_origin"] = origin(checked(rows_of(args.gap_origin), "gap origin"), about)
    if args.released_narrowing:
        tables["labels_narrow"] = labels_narrow(checked(rows_of(args.released_narrowing), "released narrowing"))
    if args.variant_narrowing:
        tables["variant_narrowing"] = variant_narrowing([r for path in args.variant_narrowing.split(",") for r in checked(rows_of(path), path)],
                                                         None if m is None else dict(zip(zip(m.cohort, m.case), m.participant)),
                                                         None if m is None else m[["cohort", "case"]].assign(present=m.inference_class26.ne("nonmeasurable"), path=m.inference_cl_path.eq(True), narrowing=m.inference_narrowing_pct,
                                                                                                                  distal=m.inference_reference_d_mm, smallest=m.inference_minimum_d_mm))
    if args.lumen:
        widths = checked(rows_of(args.lumen), "lumen")
        tables["lumen"], tables["profile"] = lumen(m, widths), profile(m, widths)
    if args.contact_area:
        tables["contact_area"] = contact_area(checked(rows_of(args.contact_area), "contact area"), {r["image_id"]: r["split"] for r in csv.DictReader(open(args.meta, encoding="utf-8-sig"), delimiter=";")})
    if args.boundary_profile:
        tables["label_ends"] = label_ends(checked(rows_of(args.boundary_profile), "boundary profile"), checked(rows_of(args.gap_origin), "gap origin"),
                                         {r["image_id"]: r["split"] for r in csv.DictReader(open(args.meta, encoding="utf-8-sig"), delimiter=";")})
    if args.flare:
        records = checked(rows_of(args.flare), "FLARE22")
        tables["flare"] = flare(records)
    for name in ("experiment_diameters", "experiment_diameters_repeat"):
        if getattr(args, name):
            tables[name] = experiment_diameters(rows_of(getattr(args, name)), m)
    if args.experiment:
        records, cases = checked(rows_of(args.experiment), "experiment"), json.load(open(args.cases))
        tables["experiment"] = experiment(records, m)
        held = [r["case"] for r in records if r["cohort"] == "released"]
        if sorted(held) != cases["held_out"] or set(held) & set(cases["train"]):
            raise ValueError("the held-out CTs are not those of the design")
        if args.experiment_repeat:
            again = checked(rows_of(args.experiment_repeat), "repeat of the experiment")
            if {(r["cohort"], r["case"]) for r in again} != {(r["cohort"], r["case"]) for r in records} or len(again) != len(records):
                raise ValueError("the repeat of the experiment was evaluated in other CTs")
            tables["experiment_repeat"] = experiment(again)
        before = [r["released"]["esophagus to stomach"] for r in rows_of(args.cuts) if r["role"] == "training"]
        both = [q for q in before if q.get("linked") is not None]
        design = {"training cases": len(cases["train"]), "held-out cases": len(held), "epochs": args.epochs, "cohort examinations": len(records) - len(held),
                  "cases with cut veins in the fourth arm": len(cases["half_vein"]), "esophagus and stomach apart before the cut": len(both)}
        tables["experiment_design"] = pd.DataFrame({"item": list(design), "n": list(design.values()), "events": [""] * 5 + [sum(not q["linked"] for q in both)]})
    for name, table in tables.items():
        table.to_csv(pathlib.Path(args.out) / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", name, len(table))


if __name__ == "__main__":
    main()
