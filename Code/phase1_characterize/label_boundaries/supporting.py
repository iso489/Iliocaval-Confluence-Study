#!/usr/bin/env python3
"""Supporting tables.

    python supporting.py --examinations examinations.csv.gz --acquisition acquisition.csv --arterial DIR
                         --right-vein DIR --amos amos.jsonl --coverage coverage.jsonl --out DIR [--only a,b]

connectivity.csv  the three classes on both grids, by cohort and under other definitions
crosstab.csv      classes on the two grids, crossed
controls.csv      the same centerline measurement in the left iliac artery and the right iliac vein
amos_reference.csv  the public reference IVC labels of AMOS beside the predicted ones
coverage.csv      examinations excluded for coverage or with an empty left iliac label
absent.csv        absent labels as a separate failure, in the predictions and in the annotations
phase.csv         disconnection by estimated contrast phase and by recorded description
cohort.csv        cohort characteristics
class_score.csv   interpolating the class scores instead of copying labels (class_score_resampling.py)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyse as AN  # noqa: E402
import boundary_statistics as RS  # noqa: E402

CONNECTIVITY = AN.ROOT / "connectivity"
KEY = ["cohort", "case"]
LEVELS = ("vertebrae_T12", "vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4", "vertebrae_L5", "vertebrae_S1", "sacrum")


def lines(path):
    files = sorted(pathlib.Path(path).glob("*.jsonl*")) if pathlib.Path(path).is_dir() else [pathlib.Path(path)]
    rows = {}
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if r["status"] == "ok" or (r["cohort"], r["case"]) not in rows:
                    rows[r["cohort"], r["case"]] = r
    return list(rows.values())


def with_archive(m):
    a = pd.read_csv(CONNECTIVITY / "analysis_cases.csv", low_memory=False)
    return m.merge(a[KEY + ["lciv_touches_image_boundary", "earliest_examination"]], on=KEY, how="left", validate="one_to_one")


def connectivity(d, m, acquisition):
    m = with_archive(m).merge(acquisition[KEY + ["age"]], on=KEY, how="left")
    parts = list(AN.subsets(m)) + [
        ("one examination per participant", m[m.earliest_examination.eq(1)]),
        ("no left label on an image face", m[m.lciv_touches_image_boundary.eq(0)]),
        ("participants under 18 excluded", m[~(pd.to_numeric(m.age, errors="coerce") < 18)])]
    rows = []
    for name, part in parts:
        part = part.reset_index(drop=True)
        for g in AN.GRIDS:
            for value in ("direct", "right_iliac_mediated", "disconnected"):
                rows.append({"subset": name, "grid": g, "outcome": value, **RS.rate(part, part[f"{g}_class26"].eq(value))})
            rows.append({"subset": name, "grid": g, "outcome": "disconnected, faces only", **RS.rate(part, part[f"{g}_disc6"])})
            rows.append({"subset": name, "grid": g, "outcome": "path through shared faces", **RS.rate(part, ~part[f"{g}_disc6"])})
            c = part[~part[f"{g}_disc"]].reset_index(drop=True)
            rows.append({"subset": name, "grid": g, "outcome": "connected only by edges or corners", **RS.rate(c, c[f"{g}_disc6"])})
        rows.append({"subset": name, "grid": "inference minus native", "outcome": "disconnected", **RS.change(part, part.native_disc, part.inference_disc)})
        rows.append({"subset": name, "grid": "inference minus native", "outcome": "disconnected, faces only", **RS.change(part, part.native_disc6, part.inference_disc6)})
    for g in AN.GRIDS:       # every processed examination; an empty label counts as a failure
        everyone = d.reset_index(drop=True)
        rows.append({"subset": "empty labels counted", "grid": g, "outcome": "disconnected or no left label",
                     **RS.rate(everyone, everyone[f"{g}_class26"].isin(["disconnected", "nonmeasurable"]))})
    neither = m[m.native_ivc_rciv_complete.eq(True)].reset_index(drop=True)
    for g in AN.GRIDS:
        part = neither[neither[f"{g}_disc"]].reset_index(drop=True)
        rows.append({"subset": "disconnected", "grid": g, "outcome": "IVC reaches neither iliac label", **RS.rate(part, part[f"{g}_ivc_rciv_linked"].eq(False))})
    return pd.DataFrame(rows)


def crosstab(m):
    t = m.groupby(["inference_class26", "native_class26"]).size().rename("n").reset_index()
    full = pd.MultiIndex.from_product([["direct", "right_iliac_mediated", "disconnected"]] * 2, names=["inference", "native"])
    t = t.set_index(["inference_class26", "native_class26"]).n.reindex(full, fill_value=0).reset_index()
    joined = m.sampling_joined
    extra = [("total", "joined by sampling", joined.sum()), ("total", "opened by sampling", (~m.inference_disc & m.native_disc).sum()),
             ("total", "joined by sampling, direct", (joined & m.native_class26.eq("direct")).sum()),
             ("total", "joined by sampling, right_iliac_mediated", (joined & m.native_class26.eq("right_iliac_mediated")).sum()),
             ("total", "joined by sampling, bridging gap of at most one plane", (joined & (m.inference_bridging_gap_mm <= 1.501)).sum()),
             ("total", "joined by sampling, connected by edges or corners only", (joined & m.native_disc6).sum())]
    return pd.concat([t, pd.DataFrame(extra, columns=["inference", "native", "n"])], ignore_index=True)


def measured(folder):
    rows = []
    for r in lines(folder):
        if r["status"] != "ok":
            continue
        for g in AN.GRIDS:
            v = r[g]
            rows.append({"cohort": r["cohort"], "case": r["case"], "participant": r["participant"], "grid": g, "path": v.get("path"),
                         "state": v["status"], **{k: v.get(k) for k in ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "narrowing_beyond_pct",
                                                                       "lowest_to_label_change_mm")}})
    return pd.DataFrame(rows)


def all_measured(v, m, name):
    """`v` itself, if it has a record of every measurable examination: a file that was copied before its job ended is refused."""
    absent = set(zip(m.cohort, m.case)) - set(zip(v.cohort, v.case))
    if absent:
        raise ValueError(f"{name}: {len(absent)} measurable examinations have no record, first {sorted(absent)[:3]}")
    return v


def vessel_frames(m, folders):
    """One row per examination and grid for every vessel: whether there is a path, and its diameters."""
    left = pd.concat([m.assign(grid=g, path=~m[f"{g}_disc"], **{c: m[f"{g}_{c}"] for c in ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "lowest_to_label_change_mm")})
                      [KEY + ["participant", "grid", "path", "adequate", "reference_d_mm", "minimum_d_mm", "narrowing_pct", "lowest_to_label_change_mm"]
                       + ([f"{g}_narrowing_beyond_pct"] if f"{g}_narrowing_beyond_pct" in m else [])].rename(columns={f"{g}_narrowing_beyond_pct": "narrowing_beyond_pct"})
                      for g in AN.GRIDS], ignore_index=True)
    vessels = {"left iliac vein": left}
    for name, path in folders.items():
        if path:                                       # a folder of files or one file; a vessel that was asked for is never left out silently
            v = measured(path)
            if v.empty:
                raise ValueError(f"{name}: no measurements in {path}")
            v = all_measured(v, m, name)
            v = v[~v.state.isin(["no label", "empty label"])]
            vessels[name] = v.merge(m[KEY + ["adequate"]], on=KEY, how="inner")
    return vessels


def controls(m, folders):
    vessels = vessel_frames(m, folders)
    left = vessels["left iliac vein"]
    rows = []
    for name, v in vessels.items():
        for g in AN.GRIDS:
            for group, part in (("All", v[v.grid.eq(g)]), ("adequately opacified", v[v.grid.eq(g) & v.adequate.eq(True)]),
                                *((c, v[v.grid.eq(g) & v.cohort.eq(c)]) for c in AN.COHORTS)):
                part = part.reset_index(drop=True)
                base = {"vessel": name, "grid": g, "group": group}
                rows.append({**base, "quantity": "no path", **RS.rate(part, part.path.ne(True))})
                k = part[part.narrowing_pct.notna()].reset_index(drop=True)
                along = part[part.path.eq(True)].reset_index(drop=True)
                rows.append({**base, "quantity": "path without a reference diameter", **RS.rate(along, along.reference_d_mm.isna())})
                for column in ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "narrowing_beyond_pct"):
                    if column in k and k[column].notna().sum() >= 10:
                        rows.append({**base, "quantity": column, **RS.median(k, column)})
                rows.append({**base, "quantity": "narrowing above 50 percent", **RS.rate(k, k.narrowing_pct > 50)})
                rows.append({**base, "quantity": "no path or narrowing above 50 percent", **RS.rate(part, part.path.ne(True) | (part.narrowing_pct > 50))})
                if "lowest_to_label_change_mm" in k:
                    q = k[pd.to_numeric(k.lowest_to_label_change_mm, errors="coerce").notna()].reset_index(drop=True)
                    if len(q):
                        rows.append({**base, "quantity": "narrowest point within 3 mm of a label boundary", **RS.rate(q, q.lowest_to_label_change_mm <= 3)})
                    near = pd.to_numeric(part.lowest_to_label_change_mm, errors="coerce") <= 3
                    rows.append({**base, "quantity": "no path or narrowest point within 3 mm of a label boundary", **RS.rate(part, part.path.ne(True) | near)})
                if name != "left iliac vein":
                    a = left[left.grid.eq(g)][KEY + ["participant", "narrowing_pct"]].merge(k[KEY + ["narrowing_pct"]], on=KEY, suffixes=("_vein", "_control"))
                    if group == "adequately opacified":
                        a = a.merge(m.loc[m.adequate, KEY], on=KEY)
                    a = a[a.narrowing_pct_vein.notna()].reset_index(drop=True)
                    a["difference"] = a.narrowing_pct_vein - a.narrowing_pct_control
                    rows += compare_narrowing(a, base)
                    if group == "All":          # the left path must not cross the right label, or both paths share a contact
                        apart = m.loc[m[f"{g}_class26"].eq("direct") & m[f"{g}_cl_mm_in_rciv"].fillna(0).eq(0), KEY]
                        rows += compare_narrowing(a.merge(apart, on=KEY), {**base, "group": "left path outside the right iliac label"})
    return pd.DataFrame(rows)


def compare_narrowing(a, base):
    """The left iliac vein against another vessel of the same examinations: medians, paired difference, discordant pairs."""
    left, other = a.narrowing_pct_vein > 50, a.narrowing_pct_control > 50
    return [{**base, "quantity": "left iliac vein, narrowing, same examinations", **RS.median(a, "narrowing_pct_vein")},
            {**base, "quantity": "this vessel, narrowing, same examinations", **RS.median(a, "narrowing_pct_control")},
            {**base, "quantity": "left iliac vein minus this vessel, narrowing, same examinations", **RS.median(a, "difference")},
            {**base, "quantity": "above 50 percent in the left iliac vein only", **RS.rate(a, left & ~other)},
            {**base, "quantity": "above 50 percent in this vessel only", **RS.rate(a, other & ~left)},
            {**base, "quantity": "above 50 percent, left iliac vein minus this vessel", **RS.change(a, other, left)}]


def characteristics(m, acquisition):
    """Disconnection by sex, and its adjusted association with sex, age, attenuation, and slice interval.

    One logistic model per grid with the cohort as a covariate and participant-clustered covariance. Examinations
    without a recorded sex (male or female), age, or attenuation value are left out of the model.
    """
    import statsmodels.api as sm
    k = m.merge(acquisition[KEY + ["sex", "age", "interval_mm"]], on=KEY, how="left", validate="one_to_one")
    rows = []
    for g in AN.GRIDS:
        for value, label in (("F", "female"), ("M", "male")):
            part = k[k.sex.eq(value)].reset_index(drop=True)
            rows.append({"grid": g, "quantity": "disconnected", "group": label, **RS.rate(part, part[f"{g}_disc"])})
        known = k[k.sex.isin(["F", "M"])].reset_index(drop=True)
        rows.append({"grid": g, "quantity": "disconnected", "group": "female minus male", **RS.rate_difference(known, known[f"{g}_disc"], known.sex.eq("F"))})
        x = known[known.age.notna() & known.vein_core_hu.notna()].reset_index(drop=True)
        design = pd.DataFrame({"const": 1.0, "female": x.sex.eq("F").astype(float), "age, per 10 years": x.age / 10, "attenuation, per 20 HU": x.vein_core_hu / 20,
                               "slice interval, per mm": x.interval_mm, "SAROS": x.cohort.eq("SAROS").astype(float), "autoPET": x.cohort.eq("autoPET").astype(float)})
        fit = sm.GLM(x[f"{g}_disc"].astype(float), design, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.participant)[0]})
        low_high = np.exp(fit.conf_int())
        rows += [{"grid": g, "quantity": "odds ratio", "group": name, "n": len(x), "odds_ratio": float(np.exp(fit.params[name])), "or_lo": float(low_high.loc[name, 0]),
                  "or_hi": float(low_high.loc[name, 1]), "p": float(fit.pvalues[name])} for name in design.columns[1:]]
    return pd.DataFrame(rows)


def amos_reference(m, path):
    d = pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
                       "manual_low": r["manual_z"][0] if r.get("manual_z") else None, "predicted_low": r["predicted_z"][0] if r.get("predicted_z") else None,
                       "left_high": r["left_z"][1] if r.get("left_z") else None,
                       "hu_manual": (r.get("core_manual") or {}).get("median"), "hu_predicted": (r.get("core_predicted") or {}).get("median")}
                      for r in lines(path) if r["status"] == "ok"])
    d["participant"] = "AMOS:" + d["case"]
    k = d[d.measurable.eq(True)].reset_index(drop=True)
    k["ends_lower_mm"] = k.predicted_low - k.manual_low           # positive: the reference cava reaches further down
    k["hu_change"] = k.hu_predicted - k.hu_manual
    k["disc"] = k.predicted_class.eq("disconnected")
    rows = [{"quantity": "examinations with public reference labels", "n": len(d)}]
    for column in ("ivc_dice", "aorta_dice", "ivc_dice_lowest_30mm", "ends_lower_mm", "hu_change", "manual_not_in_any_vein_label"):
        rows.append({"quantity": column, "group": "All", **RS.median(k, column)})
    for column in ("ivc_dice", "ivc_dice_lowest_30mm"):
        for name, part in (("connected", k[~k.disc]), ("disconnected", k[k.disc])):
            rows.append({"quantity": column, "group": name, **RS.median(part.reset_index(drop=True), column)})
        rows.append({"quantity": column, "group": "disconnected minus connected", **RS.median_difference(k, column, "disc")})
    rows.append({"quantity": "Dice of the IVC at least 0.9", "group": "disconnected", **RS.rate(k[k.disc].reset_index(drop=True), k[k.disc].ivc_dice >= 0.9)})
    rows.append({"quantity": "Dice of the IVC at least 0.9", "group": "connected", **RS.rate(k[~k.disc].reset_index(drop=True), k[~k.disc].ivc_dice >= 0.9)})
    for name, part in (("Dice at least 0.9", k[k.ivc_dice >= 0.9]), ("Dice below 0.9", k[k.ivc_dice < 0.9])):
        part = part.reset_index(drop=True)
        rows.append({"quantity": "disconnected", "group": name, **RS.rate(part, part.disc)})
    j = k[k.manual_class.notna()].reset_index(drop=True)
    rows.append({"quantity": "disconnected", "group": "predicted IVC", **RS.rate(j, j.disc)})
    rows.append({"quantity": "disconnected", "group": "reference IVC in place of the predicted one", **RS.rate(j, j.manual_class.eq("disconnected"))})
    rows.append({"quantity": "disconnected", "group": "reference minus predicted IVC", **RS.change(j, j.disc, j.manual_class.eq("disconnected"))})
    e = k[k.either_class.notna()].reset_index(drop=True)
    rows.append({"quantity": "disconnected", "group": "reference and predicted IVC together", **RS.rate(e, e.either_class.eq("disconnected"))})
    rows.append({"quantity": "disconnected", "group": "together minus predicted IVC", **RS.change(e, e.disc, e.either_class.eq("disconnected"))})
    c = k[k.disc & k.corridor_in_manual_ivc.notna()].reset_index(drop=True)
    rows.append({"quantity": "gap lies at least half inside the reference IVC", "group": "disconnected", **RS.rate(c, c.corridor_in_manual_ivc >= 0.5)})
    rows.append({"quantity": "reference IVC ends at least 5 mm below the predicted one", "group": "All", **RS.rate(k, k.ends_lower_mm >= 5)})
    crossed = (k.hu_manual >= 100) != (k.hu_predicted >= 100)
    rows.append({"quantity": "side of 100 HU changes with the reference IVC", "group": "All", **RS.rate(k, crossed)})
    return pd.DataFrame(rows)


def coverage(path):
    d = pd.DataFrame([{"reason": r["reason"], "cohort": r["cohort"], "case": r["case"], "lowest": max((v for v in r.get("levels") or {} if v in LEVELS), key=LEVELS.index, default=None),
                       "ivc_to_end_mm": r.get("ivc_end_above_scan_end_mm"), "pelvis_mm": r["bone"]["mm_of_pelvic_bone"],
                       "left": (r.get("veins") or {}).get("iliac_vena_left"), "right": (r.get("veins") or {}).get("iliac_vena_right")}
                      for r in lines(path) if r["status"] == "ok"])
    rows = []
    for reason, g in d.groupby("reason"):
        base = {"group": reason, "n": len(g)}
        rows += [{**base, "finding": "caval label ends on the lowest plane of the scan", "events": int((g.ivc_to_end_mm == 0).sum())},
                 {**base, "finding": "caval label ends within 10 mm of the scan end", "events": int((g.ivc_to_end_mm <= 10).sum())},
                 {**base, "finding": "caval label ends more than 20 mm above the scan end", "events": int((g.ivc_to_end_mm > 20).sum())},
                 {**base, "finding": "pelvic bone over at least 50 mm of the scan", "events": int((g.pelvis_mm >= 50).sum())}]
        for level, n in g.lowest.value_counts().items():
            rows.append({**base, "finding": f"lowest labelled vertebra {level}", "events": int(n)})
    t = pd.DataFrame(rows)
    t["pct"] = 100 * t.events / t.n
    return t


def absent(d):
    rows = []
    for g in AN.GRIDS:
        for c in AN.COHORTS + ("All",):
            part = d if c == "All" else d[d.cohort.eq(c)]
            rows.append({"source": "prediction", "grid": g, "group": c, "finding": "left iliac label absent", **RS.rate(part.reset_index(drop=True), part[f"{g}_lciv_voxels"].fillna(0).eq(0))})
    a = pd.read_csv(CONNECTIVITY / "reference_cases.csv")
    a["cohort"], a["participant"] = "released", a["case"]
    both = a.ivc_present.eq(1) & a.lciv_present.eq(1)
    kind = a.study_type.fillna("not recorded").str.lower()
    pelvic = kind.str.contains("pelvis|abdomen|whole|body|lower|leg|run")
    for name, part in (("All", a), ("study includes the abdomen or pelvis", a[pelvic]), ("other studies", a[~pelvic])):
        p = both[part.index]
        rows.append({"source": "annotation", "group": name, "finding": "IVC or left iliac label absent", **RS.rate(part.reset_index(drop=True), (~p).reset_index(drop=True))})
        rows.append({"source": "annotation", "group": name, "finding": "IVC present, left iliac label absent",
                     **RS.rate(part.reset_index(drop=True), (a.ivc_present.eq(1) & a.lciv_present.eq(0))[part.index].reset_index(drop=True))})
    k = a[both].reset_index(drop=True)
    for split, g in [("All", k)] + list(k.groupby("split")):
        g = g.reset_index(drop=True)
        rows.append({"source": "annotation", "group": split, "finding": "disconnected", **RS.rate(g, g.class26.eq("disconnected"))})
        rows.append({"source": "annotation", "group": split, "finding": "disconnected, faces only", **RS.rate(g, g.class6.eq("disconnected"))})
        rows.append({"source": "annotation", "group": split, "finding": "gap (mm), dominant components", **RS.median(g[g.class26.eq("disconnected")].reset_index(drop=True), "gap_mm")})
    broad = a[pelvic & (both | (a.ivc_present.eq(1) & a.lciv_present.eq(0)))].reset_index(drop=True)
    rows.append({"source": "annotation", "group": "study includes the abdomen or pelvis", "finding": "disconnected, or left iliac label absent with the IVC present",
                 **RS.rate(broad, broad.class26.eq("disconnected") | broad.lciv_present.eq(0))})
    for t, n in kind[~both].value_counts().items():
        rows.append({"source": "annotation", "group": t, "finding": "examinations without both labels", "events": int(n), "n": int((~both).sum())})
    return pd.DataFrame(rows)


def phase(m, acquisition):
    k = m.merge(acquisition[KEY + ["estimated_phase", "recorded_phase"]], on=KEY, how="left", validate="one_to_one")
    rows = []
    for column in ("estimated_phase", "recorded_phase"):
        for c, part in [("All", k)] + [(c, k[k.cohort.eq(c)]) for c in AN.COHORTS]:
            for value, g in part.groupby(column):
                g = g.reset_index(drop=True)
                for grid in AN.GRIDS:
                    rows.append({"source": column, "cohort": c, "phase": value, "grid": grid, **RS.rate(g, g[f"{grid}_disc"])})
    return pd.DataFrame(rows)


def cohort(d, m, acquisition, released):
    """`released` is the cohort table cohort_table1.csv, whose sex counts come from each dataset's own participant list; the
    public headers of SAROS leave sex blank for a third of the series."""
    released = pd.read_csv(released).set_index("cohort")
    rows = []
    add = lambda c, item, **r: rows.append({"cohort": c, "item": item, **r})  # noqa: E731
    for c in AN.COHORTS + ("All",):
        a = acquisition if c == "All" else acquisition[acquisition.cohort.eq(c)]
        p = a.sort_values("case").drop_duplicates("participant")
        k = m if c == "All" else m[m.cohort.eq(c)]
        add(c, "examinations", n=len(a))
        add(c, "participants", n=len(p))
        add(c, "measurable examinations", n=len(k))
        age = pd.to_numeric(p.age, errors="coerce").dropna()
        if len(age):
            add(c, "age", n=len(age), median=age.median(), q1=age.quantile(.25), q3=age.quantile(.75), min=age.min(), max=age.max())
        part = released if c == "All" else released.loc[[c]]
        f, n = int(part.female_n.sum()), int(part.sex_available_n.sum())
        add(c, "female", events=f, n=n, pct=100 * f / n)
        for column in ("interval_mm", "thickness_mm"):
            v = pd.to_numeric(a[column], errors="coerce").dropna()
            if len(v):
                add(c, column, n=len(v), median=v.median(), q1=v.quantile(.25), q3=v.quantile(.75), min=v.min(), max=v.max())
        for column in ("manufacturer", "estimated_phase", "recorded_phase"):
            for value, n in a[column].fillna("not recorded").value_counts().items():
                add(c, f"{column}: {value}", events=int(n), n=len(a), pct=100 * n / len(a))
        for name, low, high in (("<=1.5", 0, 1.501), (">1.5 to 3", 1.501, 3.001), (">3", 3.001, 99)):
            v = k.native_interval_mm
            n = int(((v > low) & (v <= high)).sum())
            add(c, f"interval {name} mm", events=n, n=len(k), pct=100 * n / len(k))
        add(c, "adequately opacified", events=int(k.adequate.sum()), n=len(k), pct=100 * k.adequate.mean())
        add(c, "vein attenuation (HU)", **RS.median(k.reset_index(drop=True), "vein_core_hu"))
    return pd.DataFrame(rows)


def class_score(m):
    """Every arm on the measurable examinations, in the same order, so equal proportions have equal intervals."""
    k = m.merge(pd.read_csv(AN.ROOT / "class_score_resampling/class_score_cases.csv")[KEY + [f"{a}_class26" for a in ("inference", "nearest", "linear", "slab")]],
                on=KEY, how="left", validate="one_to_one", suffixes=("", "_score_run"))
    k = k.rename(columns={"inference_class26_score_run": "grid_class26"}) if "inference_class26_score_run" in k else k
    names = {"grid": "inference grid", "nearest": "labels copied (export)", "linear": "scores interpolated", "slab": "scores averaged over the slice"}
    if k[[f"{a}_class26" for a in names]].isna().any().any():
        raise SystemExit("an examination has no class-score record")
    rows = []
    for subset, part in list(AN.subsets(k)):
        if subset != "All" and not subset.startswith("interval"):
            continue
        part = part.reset_index(drop=True)
        disc = {a: part[f"{a}_class26"].eq("disconnected") for a in names}
        rows += [{"subset": subset, "quantity": names[a], **RS.rate(part, disc[a])} for a in names]
        for a in ("linear", "slab"):
            for b in ("nearest", "grid"):
                rows.append({"subset": subset, "quantity": f"{names[a]} minus {names[b]}", **RS.change(part, disc[b], disc[a])})
    return pd.DataFrame(rows)


def phase_agreement(acquisition):
    """Estimated against recorded contrast phase, for every examination in which both exist."""
    a = acquisition[acquisition.recorded_phase.notna() & acquisition.recorded_phase.ne("") & acquisition.estimated_phase.notna()]
    rows = []
    for (cohort_name, recorded), part in a.groupby(["cohort", "recorded_phase"]):
        for estimated, n in part.estimated_phase.value_counts().items():
            rows.append({"cohort": cohort_name, "recorded": recorded, "estimated": estimated, "events": int(n), "n": len(part), "pct": 100 * n / len(part)})
    return pd.DataFrame(rows)


def acquisition_details(acquisition):
    """What each dataset records about the acquisition, as text. The autoPET entries come from its dataset article."""
    published = {"scanners": "Siemens Biograph mCT (one scanner)", "tube voltage (kV)": "120", "reconstruction kernel": "not released with the metadata",
                 "contrast agent": "iopromide 370 mg/mL, 90-120 mL, or none"}
    rows = []
    for c in AN.COHORTS:
        a = acquisition[acquisition.cohort.eq(c)]
        def listed(column, keep, unit=lambda v: str(v)):  # noqa: B023
            v = a[column].dropna() if column in a else pd.Series(dtype=object)  # noqa: B023
            v = v[v.astype(str).str.strip().ne("")]
            if not len(v):
                return "not released"
            top = v.value_counts()
            head = ", ".join(f"{unit(k)} ({n})" for k, n in top.head(keep).items())
            return head + (f", {len(top) - keep} others ({top.iloc[keep:].sum()})" if len(top) > keep else "") + f". Recorded in {len(v)}."
        items = {"scanners": listed("model", 5), "tube voltage (kV)": listed("kvp", 5, lambda v: f"{float(v):.0f}"),
                 "reconstruction kernel": listed("kernel", 5, lambda v: re.sub(r"[\[\]']", "", str(v)).split(",")[0]),
                 "contrast agent": "not released" if not a.agent.notna().any() else f"named or marked as given in {int(a.agent.notna().sum())} of {len(a)} headers"}
        if c == "autoPET":
            items = published
        rows += [{"cohort": c, "item": k, "text": v} for k, v in items.items()]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "acquisition", "amos", "coverage", "cohort-table", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--arterial", default="")
    parser.add_argument("--right-vein", default="")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    d, m = AN.load(args.examinations)
    acquisition = pd.read_csv(args.acquisition, low_memory=False)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    producers = {"connectivity": lambda: connectivity(d, m, acquisition), "crosstab": lambda: crosstab(m),
                 "controls": lambda: controls(m, {"left iliac artery": args.arterial, "right iliac vein": args.right_vein}),
                 "characteristics": lambda: characteristics(m, acquisition), "amos_reference": lambda: amos_reference(m, args.amos), "coverage": lambda: coverage(args.coverage), "absent": lambda: absent(d),
                 "phase": lambda: phase(m, acquisition), "cohort": lambda: cohort(d, m, acquisition, args.cohort_table),
                 "class_score": lambda: class_score(m), "phase_agreement": lambda: phase_agreement(acquisition),
                 "acquisition_details": lambda: acquisition_details(acquisition)}
    for name in args.only.split(",") if args.only else producers:
        producers[name]().to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
