#!/usr/bin/env python3
"""Analyses that test the interpretation of the main results.

    python further_analyses.py --examinations EX --known-truth KT --acquisition A --amos JSONL --coverage JSONL \
        --released-volumes CSV --arterial DIR --right-vein DIR --out OUTDIR

further.csv     one row per quantity: narrowing by slice interval, the tail of the gap sizes,
                the kind of contact, the measurement check, attenuation above 80 HU, the content of the gap in stricter
                subsets, overlap as a predictor of disconnection, coverage of the released cases without a label,
                absent labels and pelvic bone, the experiment with known gaps by the width of the uncut mask, and the
                agreement of the class-score run with the main analysis
models.csv      odds ratios of the logistic models with slice thickness and with the size of the left iliac label
evidence.csv    what the CT or a reference label shows about the gap, one class per disconnected examination
examples.csv    the examination nearest to the median of each kind of failure in each cohort
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent


def _module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SU = _module("supporting")
AN, RS, KEY = SU.AN, SU.RS, SU.KEY
AREA_HALVED = 100 * (1 - 0.5 ** 0.5)        # narrowing of the diameter at which the cross-sectional area is halved
INTERVALS = (("1.5 mm or less", 0, 1.501), ("more than 1.5 to 3 mm", 1.501, 3.001), ("more than 3 mm", 3.001, np.inf))
LOWER_LEVELS = ["vertebrae_L4", "vertebrae_L5", "sacrum"]


def limits(m):
    """The range of attenuation called vein-like in each examination (the rule of analyse.corridor_content)."""
    low, high = np.fmin(m.ivc_core_hu, m.lciv_core_hu), np.fmax(m.ivc_core_hu, m.lciv_core_hu)
    width = np.fmax(20.0, 2 * np.fmax(m.ivc_core_sd, m.lciv_core_sd))
    return low - width, high + width


def flagged(path, narrowing, distance):
    """The check: no path, or a narrowing above 50% whose narrowest point lies within 3 mm of a change of label."""
    return ~path | ((narrowing > 50) & (pd.to_numeric(distance, errors="coerce") <= 3))


def area_under_curve(score, outcome):
    """Probability that an examination with the outcome has a higher score than one without; ties count one half."""
    rank = score.rank()
    n1, n0 = int(outcome.sum()), int((~outcome).sum())
    return (rank[outcome].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def curve_interval(frame, score, outcome, n_boot=2000, seed=20261025):
    """Percentile interval of the area under the curve from resampling examinations (one per participant)."""
    if frame.participant.duplicated().any():
        raise ValueError("one examination per participant is assumed")
    rng = np.random.default_rng(seed)
    s, y = frame[score].reset_index(drop=True), outcome.reset_index(drop=True)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(s), len(s))
        boot.append(area_under_curve(s.iloc[k].reset_index(drop=True), y.iloc[k].reset_index(drop=True)))
    return dict(zip(("lo", "hi"), 100 * np.quantile(boot, [0.025, 0.975])))


def further(m, k, amos, coverage, released, vessels):
    rows = []

    def add(quantity, frame, value, grid="", group="All"):
        frame, value = frame.reset_index(drop=True), pd.Series(np.asarray(value), index=range(len(frame)))
        rows.append({"quantity": quantity, "grid": grid, "group": group, **RS.rate(frame, value)})

    def middle(quantity, frame, column, grid="", group="All"):
        rows.append({"quantity": quantity, "grid": grid, "group": group, **RS.median(frame.reset_index(drop=True), column)})

    for g in AN.GRIDS:
        narrowing = f"{g}_narrowing_pct"
        groups = [(name, m.native_interval_mm.gt(low) & m.native_interval_mm.le(high)) for name, low, high in (("All", 0, np.inf),) + INTERVALS]
        groups += [(name, m[f"{g}_class26"].eq(kind)) for name, kind in (("directly connected", "direct"), ("right-iliac-mediated", "right_iliac_mediated"))]
        for name, use in groups:
            part = m[use & m[narrowing].notna()]
            middle("apparent narrowing", part, narrowing, g, name)
            add("narrowing above 50 percent", part, part[narrowing] > 50, g, name)
            add("cross-sectional area more than halved", part, part[narrowing] > AREA_HALVED, g, name)
        bright_ = m[m.vein_core_hu >= 100]
        add("path, adequately opacified", bright_, ~bright_[f"{g}_disc"], g)
        add("path without a diameter farther along", m, ~m[f"{g}_disc"] & m[narrowing].isna(), g)
        add("narrowing above 50 percent, of all measurable examinations", m, m[narrowing] > 50, g)
        add("narrowing of 50 percent or less, of all measurable examinations", m, m[narrowing] <= 50, g)
        twice = m[~m.native_disc & ~m.inference_disc & m[narrowing].notna()]
        middle("apparent narrowing", twice, narrowing, g, "joined on both grids")
        add("narrowing above 50 percent", twice, twice[narrowing] > 50, g, "joined on both grids")
        gap = m[m[f"{g}_disc"]]
        add("bridging gap of 5 mm or less", gap, gap[f"{g}_bridging_gap_mm"] <= 5 + 1e-3, g, "disconnected")
        add("bridging gap above 10 mm", gap, gap[f"{g}_bridging_gap_mm"] > 10 + 1e-3, g, "disconnected")
        add("trunks more than 20 mm apart", gap, gap[f"{g}_dominant_gap_mm"] > 20 + 1e-3, g, "disconnected")
        joined = m[~m[f"{g}_disc"]]
        add("joined through edges or corners only", joined, joined[f"{g}_disc6"], g, "connected")
        bright = m[m.vein_core_hu >= 80]
        add("disconnected", bright, bright[f"{g}_disc"], g, "80 HU or more")
        direct = joined[joined[f"{g}_class26"].eq("direct")]
        add("centerline enters the right iliac label", direct, direct[f"{g}_cl_mm_in_rciv"].fillna(0) > 0, g, "directly connected")

    for name, v in vessels.items():
        for g in AN.GRIDS:
            part = v[v.grid.eq(g)].reset_index(drop=True)
            add("fails the check", part, flagged(part.path.eq(True), part.narrowing_pct, part.lowest_to_label_change_mm), g, name)
            near = part[part.narrowing_pct.notna() & pd.to_numeric(part.lowest_to_label_change_mm, errors="coerce").notna()]
            for label, chosen in (("all with a result", near.narrowing_pct.notna()), ("narrowing of 50 percent or less", near.narrowing_pct <= 50), ("narrowing above 50 percent", near.narrowing_pct > 50)):
                if chosen.any():
                    add("narrowest point within 3 mm of a label boundary", near[chosen], near[chosen].lowest_to_label_change_mm <= 3, g, f"{name}, {label}")

    low, high = limits(m)
    hu = m.native_corridor_hu
    vein_like = (hu >= low) & (hu <= high)
    testable = m.distinct & m.native_disc & hu.notna()
    no_muscle = testable & (m.muscle_hu < low)
    no_artery = testable & ((m.aorta_core_hu > high) | (m.aorta_core_hu < low))
    for name, chosen in (("testable", testable), ("muscle outside the range", no_muscle), ("aorta outside the range", no_artery), ("muscle and aorta outside the range", no_muscle & no_artery)):
        add("gap is vein-like", m[chosen], vein_like[chosen], "native", name)
    add("gap is nearer to the vein than to muscle", m[testable], ((hu - m.vein_core_hu).abs() < (hu - m.muscle_hu).abs())[testable], "native", "testable")

    outcome = amos.predicted_class.eq("disconnected")
    for column, label in (("ivc_dice", "whole label"), ("ivc_dice_lowest_30mm", "lowest 30 mm")):
        frame = amos.assign(participant=amos.case, score=-amos[column])
        rows.append({"quantity": "area under the curve of the Dice score for disconnection", "grid": "native", "group": label, "n": len(frame),
                     "pct": 100 * area_under_curve(frame.score, outcome), **curve_interval(frame, "score", outcome)})

    frame = amos.assign(participant=amos.case, value=100 * (amos.n_predicted / amos.n_manual - 1))
    rows.append({"quantity": "volume of the predicted vena cava minus the reference, percent", "grid": "native", "group": "AMOS", **RS.median(frame, "value")})
    direct = m[m.native_class26.eq("direct")]
    add("traced path stays outside the right iliac label", direct, direct.native_cl_mm_in_rciv.fillna(0).eq(0), "native", "directly connected")

    whole = released[LOWER_LEVELS].notna().all(axis=1)
    lost = released.absent
    add("inferior vena cava or left iliac label absent", released[whole], lost[whole], group="released, L4 to sacrum inside the scan")
    add("inferior vena cava or left iliac label absent", released[~whole], lost[~whole], group="released, L4 to sacrum not inside the scan")

    empty = coverage[coverage.reason.eq("empty label")]
    for name, chosen in (("caval label ends more than 20 mm above the scan end", empty.end_mm > 20), ("caval label ends lower", ~(empty.end_mm > 20))):
        add("pelvic bone on at least 50 mm", empty[chosen], empty[chosen].bone_mm >= 50, group=f"left iliac label absent, {name}")

    k = k.merge(m[KEY + ["inference_reference_d_mm"]], on=KEY, how="left", validate="many_to_one")
    k = k[k.inference_reference_d_mm.notna()].reset_index(drop=True)
    uncut = k[k.cut_mm.eq(0) & k.repair.eq("none")]             # the width does not depend on whether a later repair left a path
    uncut = uncut[KEY].assign(wide=(uncut.true_minimum_mm >= uncut.inference_reference_d_mm / 2).to_numpy())
    again = k[k.cut_mm.eq(0) & k.repair.eq("none")].reset_index(drop=True)
    crossed = (again.minimum_mm < again.inference_reference_d_mm / 2) != (again.true_minimum_mm < again.inference_reference_d_mm / 2)
    near = ~again.missed & ((again.minimum_mm - again.true_minimum_mm).abs() < 2)
    bad = again.missed | ~near | crossed
    add("repeated measurement of the uncut mask not usable", again, bad, "inference")
    add("the error was below 2 mm and only the threshold was crossed", again[bad], (near & crossed)[bad], "inference", "repeated measurement not usable")
    k = k[k.cut_mm.isin([1.5, 3.0])].reset_index(drop=True)
    half = k.inference_reference_d_mm / 2
    k["usable"] = ~k.missed & ((k.minimum_mm - k.true_minimum_mm).abs() < 2) & ((k.minimum_mm < half) == (k.true_minimum_mm < half))
    k = k.merge(uncut, on=KEY, how="inner", validate="many_to_one")
    for (cut, name, wide), part in k[k.repair.isin(["planes_3mm", "closing_4.5mm"])].groupby(["cut_mm", "repair", "wide"]):
        e = part.groupby(KEY + ["participant"], as_index=False).usable.mean()
        rows.append({"quantity": f"usable measurement after a {cut:g}-mm cut and {name}", "grid": "inference",
                     "group": "at least half of the reference diameter before the cut" if wide else "below half of the reference diameter before the cut",
                     **RS.rate(e, e.usable, wilson=False)})
    return pd.DataFrame(rows)


def class_score_agreement(everyone, runs):
    """Whether the separate run that saved the class scores gives the class of the main analysis when its labels are copied."""
    x = everyone[KEY + ["participant", "native_class26"]].merge(runs[KEY + ["nearest_class26"]], on=KEY, how="left", validate="one_to_one")
    if x.nearest_class26.isna().any():
        raise ValueError("an examination is missing from the class-score run")
    return pd.DataFrame([{"quantity": "same class as the main analysis", "grid": "native", "group": "labels copied in the class-score run",
                          **RS.rate(x, x.nearest_class26.fillna("nonmeasurable") == x.native_class26.fillna("nonmeasurable"))}])


def models(m, acquisition):
    """The logistic model of supporting.characteristics with one more covariate: thickness, or the size of the left iliac label."""
    import statsmodels.api as sm
    x = m.merge(acquisition[KEY + ["sex", "age", "interval_mm", "thickness_mm"]], on=KEY, how="left", validate="one_to_one")
    x["size"] = x.inference_lciv_voxels * 1.5 ** 3 / (x.inference_lciv_high_z - x.inference_lciv_low_z + 1.5) / 100
    x = x[x.sex.isin(["F", "M"]) & x.age.notna() & x.vein_core_hu.notna()]
    rows = []
    for g in AN.GRIDS:
        for name, part, extra in (("all covariates", x, []), ("with the size of the left iliac label", x, [("left iliac cross-section, per 100 mm2", "size")]),
                                  ("with thickness, SAROS and autoPET", x[x.thickness_mm.notna()], [("slice thickness, per mm", "thickness_mm")]),
                                  ("with thickness, SAROS", x[x.thickness_mm.notna() & x.cohort.eq("SAROS")], [("slice thickness, per mm", "thickness_mm")]),
                                  ("80 HU or more", x[x.vein_core_hu >= 80], []), ("attenuation in classes", x, [])):
            part = part.reset_index(drop=True)
            design = pd.DataFrame({"const": 1.0, "female": part.sex.eq("F").astype(float), "age, per 10 years": part.age / 10,
                                   "attenuation, per 20 HU": part.vein_core_hu / 20, "slice interval, per mm": part.interval_mm})
            for label, column in extra:
                design[label] = part[column]
            if name == "attenuation in classes":                    # five classes instead of a straight line; the reference is below 55 HU
                del design["attenuation, per 20 HU"]
                for low, high in zip(AN.HU_BINS[1:-1], AN.HU_BINS[2:]):
                    design[f"{low} to {high} HU" if np.isfinite(high) else f"{low} HU or more"] = ((part.vein_core_hu >= low) & (part.vein_core_hu < high)).astype(float)
            for cohort in AN.COHORTS[1:] if part.cohort.eq("AMOS").any() else AN.COHORTS[2:] if part.cohort.nunique() > 1 else ():
                design[cohort] = part.cohort.eq(cohort).astype(float)
            fit = sm.GLM(part[f"{g}_disc"].astype(float), design, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(part.participant)[0]})
            bounds = np.exp(fit.conf_int())
            rows += [{"grid": g, "model": name, "term": term, "n": len(part), "odds_ratio": float(np.exp(fit.params[term])), "or_lo": float(bounds.loc[term, 0]),
                      "or_hi": float(bounds.loc[term, 1]), "p": float(fit.pvalues[term])} for term in design.columns[1:]]
    return pd.DataFrame(rows)


def evidence(m, amos):
    """One class per examination that is disconnected on the native grid.

    The gap holds vein by the reference label when at least half of it lies inside the vena cava label that radiologists
    corrected (AMOS), and by the CT when the veins stand out from muscle and the gap is in their range. The rest is
    split by what limits the judgment.
    """
    d = m.merge(amos[KEY + ["corridor_in_manual_ivc"]], on=KEY, how="left", validate="one_to_one")
    d = d[d.native_disc].reset_index(drop=True)
    low, high = limits(d)
    testable = d.distinct & d.native_corridor_hu.notna()
    image = testable & (d.native_corridor_hu >= low) & (d.native_corridor_hu <= high)
    label = d.corridor_in_manual_ivc >= 0.5
    classes = np.select([label, image, testable, d.vein_core_hu.isna() | (d.vein_core_hu < 55)],
                        ["inside the reference vena cava", "attenuation of the neighboring veins", "other attenuation", "cannot be judged, vein below 55 HU"],
                        "cannot be judged, vein not distinct from muscle")
    rows = [{"evidence": name, **RS.rate(d, classes == name)} for name in dict.fromkeys(
        ["inside the reference vena cava", "attenuation of the neighboring veins", "other attenuation", "cannot be judged, vein below 55 HU", "cannot be judged, vein not distinct from muscle"])]
    rows.append({"evidence": "vein by either test", **RS.rate(d, label | image)})
    known = d[d.corridor_in_manual_ivc.notna()].reset_index(drop=True)
    for name, chosen in (("below 55 HU", known.vein_core_hu < 55), ("55 HU or more", known.vein_core_hu >= 55)):
        part = known[chosen].reset_index(drop=True)
        rows.append({"evidence": f"inside the reference vena cava, of AMOS examinations {name}", **RS.rate(part, part.corridor_in_manual_ivc >= 0.5)})
    if sum(r["events"] for r in rows[:5]) != len(d):
        raise ValueError("the classes must divide the disconnected examinations")
    return pd.DataFrame(rows)


def examples(m):
    """The examination nearest to the median of its group, by cohort: the gap where there is one, else the narrowing.

    Distance is measured in ranks, so the choice does not depend on the unit; ties go to the lower case identifier.
    """
    rows = []
    for name, rule in AN.GROUPS:
        for cohort in AN.COHORTS:
            g = m[rule(m) & m.cohort.eq(cohort)].copy()
            column = {"disconnected on both grids": "native_bridging_gap_mm", "joined by the export": "inference_bridging_gap_mm",
                      "separated by the export": "native_bridging_gap_mm"}.get(name, "native_narrowing_pct")
            g = g[g[column].notna()]
            if g.empty:
                continue
            g["away"] = (g[column].rank() - (len(g) + 1) / 2).abs()
            best = g.sort_values(["away", "case"]).iloc[0]
            rows.append({"group": name, "cohort": cohort, "case": best.case, "of": len(g), "interval_mm": best.native_interval_mm, "vein_hu": best.vein_core_hu,
                         "class_native": best.native_class26, "class_inference": best.inference_class26, "gap_native_mm": best.native_bridging_gap_mm,
                         "gap_inference_mm": best.inference_bridging_gap_mm, "smallest_mm": best.native_minimum_d_mm, "narrowing_pct": best.native_narrowing_pct})
    return pd.DataFrame(rows)


def read_coverage(path):
    rows = [json.loads(line) for line in open(path)]
    return pd.DataFrame([{"cohort": r["cohort"], "case": r["case"], "participant": f"{r['cohort']}:{r['case']}", "reason": r["reason"],
                          "bone_mm": r["bone"]["mm_of_pelvic_bone"], "end_mm": r["ivc_end_above_scan_end_mm"]} for r in rows if r["status"] == "ok"])


def read_released(path):
    v = pd.read_csv(path)
    a = pd.read_csv(SU.CONNECTIVITY / "reference_cases.csv")
    a["absent"] = ~(a.ivc_present.eq(1) & a.lciv_present.eq(1))
    v = v.merge(a[["case", "absent"]], on="case", how="left", validate="one_to_one")
    if v.absent.isna().any():
        raise ValueError("a released case has no annotation record")
    return v.assign(cohort="released", participant=v.case, absent=v.absent.astype(bool))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "known-truth", "acquisition", "amos", "coverage", "released-volumes", "arterial", "right-vein", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    everyone, m = AN.load(args.examinations)
    acquisition = pd.read_csv(args.acquisition, low_memory=False)
    amos = pd.DataFrame([json.loads(line) for line in open(args.amos)])
    left = pd.concat([m.assign(grid=g, path=~m[f"{g}_disc"], narrowing_pct=m[f"{g}_narrowing_pct"], lowest_to_label_change_mm=m[f"{g}_lowest_to_label_change_mm"])
                      [KEY + ["participant", "grid", "path", "narrowing_pct", "lowest_to_label_change_mm"]] for g in AN.GRIDS], ignore_index=True)
    vessels = {"left iliac vein": left}
    for name, folder in (("left iliac artery", args.arterial), ("right iliac vein", args.right_vein)):
        v = SU.all_measured(SU.measured(folder), m, name)
        vessels[name] = v[~v.state.isin(["no label", "empty label"])].merge(m[KEY], on=KEY, how="inner")
    out = pathlib.Path(args.out)
    main_rows = further(m, pd.read_csv(args.known_truth), amos, read_coverage(args.coverage), read_released(args.released_volumes), vessels)
    agreement = class_score_agreement(everyone, pd.read_csv(AN.ROOT / "class_score_resampling/class_score_cases.csv"))
    for name, table in (("further", pd.concat([main_rows, agreement], ignore_index=True)),
                        ("models", models(m, acquisition)), ("evidence", evidence(m, amos)), ("examples", examples(m))):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", name, len(table), flush=True)


if __name__ == "__main__":
    main()
