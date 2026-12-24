#!/usr/bin/env python3
"""The main summary tables, from one row per examination (build_tables.py).

    python analyse.py --examinations examinations.csv.gz --known-truth known_truth.csv.gz --sampling sampling.csv --out DIR

Writes one CSV per analysis, and `main.csv` with the Holm-adjusted main comparisons.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import boundary_statistics as RS  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3] / "Results/phase1_characterize"        # used by supporting.py
GRIDS = ("native", "inference")
THRESHOLDS = (0, 1.5, 3, 5, 10)
COHORTS = ("AMOS", "SAROS", "autoPET")
ADEQUATE_HU, CONTRAST_HU = 100.0, 40.0
REPAIRS = ("closing_1.5", "closing_3", "closing_4.5", "closing_6", "dilation_1.5", "dilation_3")
JUNCTIONS = {"ivc_rciv": "IVC to right iliac vein", "svc_bcv_left": "Superior vena cava to left brachiocephalic vein",
             "svc_bcv_right": "Superior vena cava to right brachiocephalic vein",
             "aorta_iliac_artery_left": "Aorta to left common iliac artery",
             "aorta_iliac_artery_right": "Aorta to right common iliac artery",
             "aorta_brachiocephalic_trunk": "Aorta to brachiocephalic trunk",
             "aorta_carotid_left": "Aorta to left common carotid artery",
             "aorta_subclavian_left": "Aorta to left subclavian artery"}
HU_BINS = (-np.inf, 55, 80, 100, 125, np.inf)


def load(path):
    d = pd.read_csv(path, low_memory=False)
    d["measurable"] = d.native_class26.ne("nonmeasurable")
    m = d[d.measurable].reset_index(drop=True).copy()
    for g in GRIDS:
        m[f"{g}_disc"] = m[f"{g}_class26"].eq("disconnected")
        m[f"{g}_disc6"] = m[f"{g}_class6"].eq("disconnected")
        if not (m[f"{g}_disc"] == (m[f"{g}_bridging_gap_mm"] > 0)).all():
            raise ValueError("a bridging gap of zero and a connected class must coincide")
    m["adequate"] = m.vein_core_hu >= ADEQUATE_HU
    m["distinct"] = m.vein_core_hu - m.muscle_hu >= CONTRAST_HU
    m["sampling_joined"] = m.inference_disc & ~m.native_disc
    return d, m


def subsets(m):
    yield "All", m
    for c in COHORTS:
        yield c, m[m.cohort.eq(c)]
    yield "interval <=1.5 mm", m[m.native_interval_mm <= 1.501]
    yield "interval >1.5 to 3 mm", m[(m.native_interval_mm > 1.501) & (m.native_interval_mm <= 3.001)]
    yield "interval >3 mm", m[m.native_interval_mm > 3.001]
    yield "adequately opacified", m[m.adequate]
    yield "not adequately opacified", m[~m.adequate]


def gaps(m):
    """Share of examinations with a gap above, and at or above, each threshold.

    Gaps are multiples of the plane interval, so many equal a threshold exactly and the two rules can disagree.
    """
    rows = []
    for name, part in subsets(m):
        part = part.reset_index(drop=True)
        for measure in ("bridging gap", "dominant gap"):
            column = measure.replace(" ", "_") + "_mm"
            for t in THRESHOLDS:
                for rule in ("above_mm", "at_least_mm") if t else ("above_mm",):
                    a, b = (part[f"{g}_{column}"] > t if rule == "above_mm" else part[f"{g}_{column}"] >= t - 1e-3 for g in GRIDS)
                    base = {"subset": name, "measure": measure, rule: t}
                    rows += [{**base, "grid": g, **RS.rate(part, v)} for g, v in zip(GRIDS, (a, b))]
                    rows.append({**base, "grid": "inference minus native", **RS.change(part, a, b)})
    return pd.DataFrame(rows)


def gap_sizes(m):
    rows = []
    for g in GRIDS:
        for name, part in subsets(m[m[f"{g}_disc"]]):
            for column in ("bridging_gap_mm", "dominant_gap_mm"):
                rows.append({"grid": g, "subset": name, "column": column, **RS.median(part, f"{g}_{column}")})
    j = m[m.sampling_joined]
    rows.append({"grid": "inference", "subset": "joined by the native grid", "column": "bridging_gap_mm", **RS.median(j, "inference_bridging_gap_mm")})
    k = m[m.inference_disc & m.native_disc]
    rows.append({"grid": "inference", "subset": "open on both grids", "column": "bridging_gap_mm", **RS.median(k, "inference_bridging_gap_mm")})
    for name, part in subsets(k):
        for column in ("bridging_gap_mm", "dominant_gap_mm"):
            d = part.assign(difference=part[f"inference_{column}"] - part[f"native_{column}"]).reset_index(drop=True)
            rows.append({"grid": "inference minus native", "subset": name, "column": column, **RS.paired_median(d, "difference")})
    return pd.DataFrame(rows)


def repair(m):
    rows = []
    for g in GRIDS:
        for name, part in (("All", m), ("adequately opacified", m[m.adequate])):
            part = part.reset_index(drop=True)
            broken = part[part[f"{g}_disc"]].reset_index(drop=True)
            for r in REPAIRS:
                p = f"{g}_{r}_"
                left = part[f"{g}_disc"] & ~part[p + "linked"].astype(bool)
                rows.append({"grid": g, "subset": name, "repair": r,
                             **{f"joined_{k}": v for k, v in RS.rate(broken, broken[p + "linked"].astype(bool)).items()},
                             **{f"remaining_{k}": v for k, v in RS.rate(part, left).items()},
                             "added_pct_median": 100 * part[p + "added_fraction_of_union"].median(),
                             "added_pct_q1": 100 * part[p + "added_fraction_of_union"].quantile(.25),
                             "added_pct_q3": 100 * part[p + "added_fraction_of_union"].quantile(.75),
                             "added_other_label_pct_median": 100 * part[p + "added_other_label"].median(),
                             "added_fat_pct_median": 100 * part[p + "added_fat"].median()})
    return pd.DataFrame(rows)


def attenuation(m):
    rows = []
    bins = pd.cut(m.vein_core_hu, HU_BINS, right=False, labels=["<55", "55 to <80", "80 to <100", "100 to <125", ">=125"])
    for g in GRIDS:
        y = f"{g}_disc"
        for label in bins.cat.categories:
            part = m[bins.eq(label)].reset_index(drop=True)
            rows.append({"grid": g, "analysis": "by vein attenuation", "group": label, **RS.rate(part, part[y])})
        for cut in (80, 100, 125):
            known = m[m.vein_core_hu.notna()].reset_index(drop=True)
            rows.append({"grid": g, "analysis": "opacified versus not, cohort-standardized", "group": f">={cut}",
                         **RS.rate_difference(known, known[y], known.vein_core_hu >= cut)})
            part = known[known.vein_core_hu >= cut].reset_index(drop=True)
            rows.append({"grid": g, "analysis": "rate in opacified", "group": f">={cut}", **RS.rate(part, part[y])})
            for c in COHORTS:
                p = part[part.cohort.eq(c)].reset_index(drop=True)
                rows.append({"grid": g, "analysis": f"rate in opacified, {c}", "group": f">={cut}", **RS.rate(p, p[y])})
        # Direct standardization: each cohort's bin rates averaged over the pooled attenuation distribution.
        known = m[bins.notna()].reset_index(drop=True)
        b = bins[bins.notna()].reset_index(drop=True)
        share = b.value_counts(normalize=True)
        w = RS.participant_weights(known, 2000)
        v = known[y].to_numpy(float)
        for c in COHORTS:
            point, boot = 0.0, np.zeros(2000)
            for label, s in share.items():
                k = np.flatnonzero(known.cohort.eq(c) & b.eq(label))
                point += s * v[k].mean()
                total = w[:, k].sum(axis=1)
                boot += s * np.where(total > 0, w[:, k] @ v[k] / np.maximum(total, 1), v[k].mean())
            rows.append({"grid": g, "analysis": "standardized to the pooled attenuation distribution", "group": c,
                         "n": int(known.cohort.eq(c).sum()), "pct": 100 * point,
                         "lo": 100 * np.quantile(boot, .025), "hi": 100 * np.quantile(boot, .975)})
    part = m[m.adequate].reset_index(drop=True)
    rows.append({"grid": "inference minus native", "analysis": "change in opacified", "group": ">=100",
                 **RS.change(part, part.native_disc, part.inference_disc)})
    return pd.DataFrame(rows)


def corridor_content(m):
    """Attenuation in the gap where the vein can be told from muscle (at least 40 HU brighter)."""
    rows = []
    o = m[m.distinct]
    low = np.fmin(o.ivc_core_hu, o.lciv_core_hu)
    high = np.fmax(o.ivc_core_hu, o.lciv_core_hu)
    width = np.fmax(20.0, 2 * np.fmax(o.ivc_core_sd, o.lciv_core_sd))

    def kind(hu, k):
        return np.select([hu > high[k] + width[k], hu >= low[k] - width[k], hu < -20], ["brighter", "vein-like", "fat"], "darker")
    for g in GRIDS:
        gap = o[o[f"{g}_disc"] & o[f"{g}_corridor_hu"].notna()]
        contact = o[o[f"{g}_contact_hu"].notna()]
        control = [(k, h) for k, values in gap[f"{g}_corridor_controls"].dropna().items() for h in json.loads(values)]
        sets = {"gap": [(k, h) for k, h in gap[f"{g}_corridor_hu"].items()],
                "gap, bridging gap up to 3 mm": [(k, h) for k, h in gap.loc[gap[f"{g}_bridging_gap_mm"] <= 3, f"{g}_corridor_hu"].items()],
                "gap, bridging gap over 3 mm": [(k, h) for k, h in gap.loc[gap[f"{g}_bridging_gap_mm"] > 3, f"{g}_corridor_hu"].items()],
                "label contact (positive control)": [(k, h) for k, h in contact[f"{g}_contact_hu"].items()],
                "10 mm beside the gap (negative control)": control}
        for name, pairs in sets.items():
            if not pairs:
                continue
            index = [k for k, _ in pairs]
            frame = o.loc[index, ["cohort", "participant"]].reset_index(drop=True)
            kinds = np.array([str(kind(h, k)) for k, h in pairs])
            for value in ("vein-like", "brighter", "darker", "fat"):
                rows.append({"grid": g, "site": name, "content": value, "examinations": len(set(index)),
                             **RS.rate(frame, kinds == value)})
    return pd.DataFrame(rows)


def downstream(m):
    rows = []
    add = lambda **r: rows.append(r)  # noqa: E731
    for g in GRIDS:
        c = m[~m[f"{g}_disc"]].reset_index(drop=True)
        add(grid=g, quantity="no path (percent of measurable)", **RS.rate(m, m[f"{g}_disc"]))
        for column in ("reference_d_mm", "minimum_d_mm", "narrowing_pct"):
            add(grid=g, quantity=column, group="connected", **RS.median(c, f"{g}_{column}"))
            for name, part in (("direct", c[c[f"{g}_class26"].eq("direct")]), ("right_iliac_mediated", c[c[f"{g}_class26"].eq("right_iliac_mediated")]),
                               ("adequately opacified", c[c.adequate])):
                add(grid=g, quantity=column, group=name, **RS.median(part, f"{g}_{column}"))
        k = c[c[f"{g}_narrowing_pct"].notna()].reset_index(drop=True)
        add(grid=g, quantity="narrowing above 50 percent", group="connected", **RS.rate(k, k[f"{g}_narrowing_pct"] > 50))
        p = c[c[f"{g}_lowest_to_label_change_mm"].notna()].reset_index(drop=True)
        add(grid=g, quantity="narrowest point of the path within 3 mm of a label boundary", group="connected",
            **RS.rate(p, p[f"{g}_lowest_to_label_change_mm"] <= 3))
    c = m[~m.native_disc].reset_index(drop=True)
    add(grid="native", quantity="narrowing_pct, joined by sampling versus joined on both grids",
        **RS.median_difference(c, "native_narrowing_pct", "sampling_joined"))
    both = m[~m.native_disc & ~m.inference_disc & m.native_narrowing_pct.notna() & m.inference_narrowing_pct.notna()].reset_index(drop=True)
    both["difference_mm"] = both.native_minimum_d_mm - both.inference_minimum_d_mm
    both["difference_pct"] = both.native_narrowing_pct - both.inference_narrowing_pct
    add(grid="native minus inference", quantity="narrowing_pct, same examinations", group="all", **RS.paired_median(both, "difference_pct"))
    for g in GRIDS:
        add(grid=g, quantity="narrowing_pct, path on both grids", group="all", **RS.median(both, f"{g}_narrowing_pct"))
    coarse = both[both.native_interval_mm > 1.501].reset_index(drop=True)
    fine = both[both.native_interval_mm <= 1.501].reset_index(drop=True)
    for name, part in (("all", both), ("interval <=1.5 mm", fine), ("interval >1.5 mm", coarse)):
        add(grid="native minus inference", quantity="minimum diameter difference (mm)", group=name, **RS.median(part, "difference_mm"))
        add(grid="native minus inference", quantity="minimum diameter differs by 2 mm or more", group=name, **RS.rate(part, part.difference_mm.abs() >= 2))
        add(grid="native minus inference", quantity="50 percent threshold crossed", group=name,
            **RS.rate(part, (part.native_narrowing_pct > 50) != (part.inference_narrowing_pct > 50)))
    return pd.DataFrame(rows)


def known_truth(k, m):
    """The cut experiment, scored with the definition of a clinically meaningful error.

    The outcome is the smallest diameter within 1.5 mm of the cut. A measurement is usable when a path exists, this
    diameter is within 2 mm of that of the uncut mask, and both lie on the same side of 50% of the reference
    diameter of the examination. The uncut mask is the reference for the repair, not for the vein.
    """
    k = k.merge(m[["cohort", "case", "inference_reference_d_mm"]], on=["cohort", "case"], how="left", validate="many_to_one")
    k = k[k.inference_reference_d_mm.notna()].reset_index(drop=True)
    half = k.inference_reference_d_mm / 2
    k["error_mm"] = k.minimum_mm - k.true_minimum_mm
    k["usable"] = ~k.missed & (k.error_mm.abs() < 2) & ((k.minimum_mm < half) == (k.true_minimum_mm < half))
    k["wrong"] = ~k.missed & ~k.usable
    rows = []
    for (cut, name), g in k.groupby(["cut_mm", "repair"]):
        for subset, part in (("all", g), ("cut opened the vessel", g[g.opened])):
            if part.empty or (subset != "all" and not cut):
                continue
            # Phases are averaged within an examination, so each examination counts once.
            e = part.groupby(["cohort", "case", "participant"], as_index=False).agg(
                missed=("missed", "mean"), usable=("usable", "mean"), wrong=("wrong", "mean"), opened=("opened", "mean"))
            joined = part[~part.missed]
            rows.append({"cut_mm": cut, "repair": name, "subset": subset, "examinations": len(e),
                         **{f"{key}_{a}": b for key, column in (("no_path", "missed"), ("wrong", "wrong"), ("usable", "usable"))
                            for a, b in RS.rate(e, e[column], wilson=False).items() if a in ("pct", "lo", "hi")},
                         "opened_pct": 100 * e.opened.mean(), "uncut_mm_median": part.true_minimum_mm.median(),
                         "uncut_below_half_pct": 100 * (part.true_minimum_mm < part.inference_reference_d_mm / 2).mean(),
                         "error_mm_median": joined.error_mm.median(), "error_mm_q1": joined.error_mm.quantile(.25),
                         "error_mm_q3": joined.error_mm.quantile(.75)})
    return pd.DataFrame(rows)


GROUPS = (("disconnected on both grids", lambda m: m.inference_disc & m.native_disc),
          ("joined by the export", lambda m: m.inference_disc & ~m.native_disc),
          ("separated by the export", lambda m: ~m.inference_disc & m.native_disc),
          ("connected on both grids, by edges or corners only", lambda m: ~m.inference_disc & ~m.native_disc & (m.native_disc6 | m.inference_disc6)),
          ("connected on both grids, through faces", lambda m: ~m.inference_disc & ~m.native_disc & ~m.native_disc6 & ~m.inference_disc6))


def failure_groups(m):
    """What distinguishes the examinations of each kind of failure: acquisition, contrast, gap, content of the gap, measurement."""
    rows, seen = [], np.zeros(len(m), int)
    for name, rule in GROUPS:
        chosen = rule(m)
        seen += chosen.to_numpy(int)
        g = m[chosen].reset_index(drop=True)
        rows.append({"group": name, "quantity": "examinations", **RS.rate(m, chosen)})
        for c in COHORTS:
            rows.append({"group": name, "quantity": c, "events": int(g.cohort.eq(c).sum()), "n": len(g), "pct": 100 * g.cohort.eq(c).mean() if len(g) else np.nan})
        for column in ("native_interval_mm", "vein_core_hu", "inference_bridging_gap_mm", "native_bridging_gap_mm", "native_minimum_d_mm", "native_narrowing_pct"):
            k = g[g[column].notna()]
            k = k[k[column] > 0] if column.endswith("gap_mm") else k
            if len(k):
                rows.append({"group": name, "quantity": column, "n": len(k), "median": k[column].median(), "q1": k[column].quantile(.25), "q3": k[column].quantile(.75)})
        measured = g[g.native_narrowing_pct.notna()].reset_index(drop=True)
        known = g[g.vein_core_hu.notna()].reset_index(drop=True)
        shares = [("adequately opacified", known, known.adequate), ("path through the right iliac label, native grid", g, g.native_class26.eq("right_iliac_mediated")),
                  ("narrowing above 50 percent, native grid", measured, measured.native_narrowing_pct > 50)]
        o = g[g.distinct & g.inference_corridor_hu.notna()].reset_index(drop=True)
        if len(o):
            low, high = np.fmin(o.ivc_core_hu, o.lciv_core_hu), np.fmax(o.ivc_core_hu, o.lciv_core_hu)
            width = np.fmax(20.0, 2 * np.fmax(o.ivc_core_sd, o.lciv_core_sd))
            shares.append(("gap on the inference grid is vein-like", o, (o.inference_corridor_hu >= low - width) & (o.inference_corridor_hu <= high + width)))
        for label, frame, value in shares:
            if len(frame):
                rows.append({"group": name, "quantity": label, "events": int(value.sum()), "n": len(frame), "pct": 100 * value.mean()})
    if not (seen == 1).all():
        raise ValueError("the groups must divide the examinations")
    return pd.DataFrame(rows)


def junctions(m):
    rows = []
    frames = [(name, text, m) for name, text in JUNCTIONS.items()]
    frames += [("aorta_iliac_artery_left", f"{JUNCTIONS['aorta_iliac_artery_left']}, {c}", m[m.cohort.eq(c)]) for c in COHORTS]
    for name, text, k in frames:
        ok = k[k[f"native_{name}_complete"].eq(True) & k[f"inference_{name}_complete"].eq(True)].reset_index(drop=True)
        a, b = ok[f"native_{name}_linked"].eq(False), ok[f"inference_{name}_linked"].eq(False)
        for g, v in (("native", a), ("inference", b)):
            rows.append({"junction": text, "grid": g, **RS.rate(ok, v), "gap_mm_median_if_open": ok.loc[v, f"{g}_{name}_gap_mm"].median()})
        rows.append({"junction": text, "grid": "inference minus native", **RS.change(ok, a, b)})
        for g, v in (("native", a), ("inference", b)):
            rows.append({"junction": f"IVC to left iliac vein minus {text}", "grid": g, **RS.change(ok, v, ok[f"{g}_disc"])})
    return pd.DataFrame(rows)


def level(d, z):
    """Vertebral level as a number: 4 at the centre of L4, 5 at the centre of L5, 6 at the centre of S1."""
    points = [d[f"level_vertebrae_{v}_z"].to_numpy(float) for v in ("L3", "L4", "L5", "S1")]
    out = np.full(len(d), np.nan)
    for value, (upper, lower) in enumerate(zip(points[:-1], points[1:]), 3):
        with np.errstate(invalid="ignore"):
            inside = (z <= upper) & (z >= lower)
        out[inside] = value + (upper[inside] - z[inside]) / (upper[inside] - lower[inside])
    return out


def anatomy(m):
    rows = []
    for g in GRIDS:
        d = m.assign(ivc_end=level(m, m[f"{g}_ivc_low_z"].to_numpy(float)), rciv_start=level(m, m[f"{g}_rciv_high_z"].to_numpy(float)),
                     lciv_start=level(m, m[f"{g}_lciv_high_z"].to_numpy(float)),
                     ivc_above_lciv=m[f"{g}_ivc_low_z"] - m[f"{g}_lciv_high_z"], ivc_above_rciv=m[f"{g}_ivc_low_z"] - m[f"{g}_rciv_high_z"],
                     rciv_above_lciv=m[f"{g}_rciv_high_z"] - m[f"{g}_lciv_high_z"], path_in_rciv=pd.to_numeric(m[f"{g}_cl_mm_in_rciv"], errors="coerce"))
        for name, part in d.groupby(f"{g}_class26"):
            for column in ("ivc_end", "rciv_start", "lciv_start", "ivc_above_lciv", "ivc_above_rciv", "rciv_above_lciv", "path_in_rciv"):
                rows.append({"grid": g, "class": name, "quantity": column, **RS.median(part.reset_index(drop=True), column)})
    return pd.DataFrame(rows)


def decimation(path, statistic=False):
    """Disconnection after keeping every k-th plane of the masks with an interval of 1.5 mm or less.

    Four sampling offsets per examination and interval; each examination counts once, with the share of its
    offsets that are disconnected. A sample that lost a label entirely counts as disconnected in the upper bound.
    """
    d = pd.read_csv(path)
    rows, base = [], None
    for target, g in d.groupby("target_spacing_mm"):
        for bound, value in (("lower", g.fixed_class26.eq("disconnected")), ("upper", g.fixed_class26.eq("disconnected") | g.primary_label_lost.eq(1))):
            e = g.assign(open=value.astype(float), before=g.baseline_class26.eq("disconnected").astype(float)).groupby(
                ["cohort", "case", "participant"], as_index=False)[["open", "before"]].mean()
            if base is None:
                base = e
                rows.append({"interval_mm": "native, 1.5 or less", "bound": "lower", **RS.rate(e, e.before)})
            rows.append({"interval_mm": target, "bound": bound, **RS.rate(e, e.open, wilson=False)})
            rows.append({"interval_mm": f"{target:g} minus native", "bound": bound, **RS.change(e, e.before, e.open, statistic=statistic)})
        faces = g.assign(open=(g.fixed_class6.eq("disconnected") & g.primary_label_lost.eq(0)).astype(float), before=g.baseline_class6.eq("disconnected").astype(float)).groupby(
            ["cohort", "case", "participant"], as_index=False)[["open", "before"]].mean()
        if not any(r.get("bound") == "faces only" for r in rows):
            rows.append({"interval_mm": "native, 1.5 or less", "bound": "faces only", **RS.rate(faces, faces.before)})
        rows.append({"interval_mm": target, "bound": "faces only", **RS.rate(faces, faces.open, wilson=False)})
        rows.append({"interval_mm": f"{target:g} minus native", "bound": "faces only", **RS.change(faces, faces.before, faces.open)})
    return pd.DataFrame(rows)


def main_comparisons(m, sampling, ct15):
    """The seven comparisons of the plan, Holm-adjusted together."""
    tests = []
    add = lambda name, r, scale="points": tests.append({"comparison": name, "scale": scale, **r})  # noqa: E731
    add("disconnection, inference minus native grid", RS.change(m, m.native_disc, m.inference_disc, statistic=True))
    both = m[m.native_disc & m.inference_disc].reset_index(drop=True)
    r = RS.paired_median(both.assign(difference=both.inference_bridging_gap_mm - both.native_bridging_gap_mm), "difference", statistic=True)
    add("bridging gap, disconnected on both grids, inference minus native grid", {**r, "difference": r["median"]}, "mm")
    d = decimation(sampling, statistic=True)
    r = d[d.interval_mm.eq("5 minus native") & d.bound.eq("lower")].iloc[0].drop(["interval_mm", "bound"]).to_dict()
    add("disconnection, planes 5 mm apart minus native planes", r)
    name = "aorta_iliac_artery_left"
    ok = m[m[f"native_{name}_complete"].eq(True) & m[f"inference_{name}_complete"].eq(True)].reset_index(drop=True)
    add("disconnection, left iliac vein minus left common iliac artery, native grid", RS.change(ok, ok[f"native_{name}_linked"].eq(False), ok.native_disc, statistic=True))
    known = m[m.vein_core_hu.notna()].reset_index(drop=True)
    add("disconnection, adequately opacified minus other, native grid", RS.rate_difference(known, known.native_disc, known.adequate, statistic=True))
    if ct15 is not None:
        k = m.merge(ct15[["cohort", "case", "ct15_disc"]], on=["cohort", "case"])
        add("disconnection, CT resampled to 1.5 mm minus standard, native grid", RS.change(k, k.native_disc, k.ct15_disc, statistic=True))
    c = m[~m.native_disc].reset_index(drop=True)
    add("narrowing, joined by the native grid only minus joined on both grids", RS.median_difference(c, "native_narrowing_pct", "sampling_joined", statistic=True), "percent")
    t = pd.DataFrame(tests)
    if t[["lo", "hi", "p", "statistic"]].isna().any(axis=None):
        raise ValueError("a main comparison has no interval, no P value, or no test statistic")
    t["p_holm"] = RS.holm(t.p)
    t["family"] = len(t)
    return t


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("examinations", "known-truth", "sampling", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--ct15", default="", help="one row per examination with ct15_disc, from the resampled CT")
    args = parser.parse_args()
    _, m = load(args.examinations)
    k = pd.read_csv(args.known_truth)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    producers = {"gaps": lambda: gaps(m), "gap_sizes": lambda: gap_sizes(m), "repair": lambda: repair(m), "attenuation": lambda: attenuation(m),
                 "corridor_ct": lambda: corridor_content(m), "downstream": lambda: downstream(m), "known_truth": lambda: known_truth(k, m),
                 "junctions": lambda: junctions(m), "failure_groups": lambda: failure_groups(m), "anatomy": lambda: anatomy(m), "decimation": lambda: decimation(args.sampling),
                 "main": lambda: main_comparisons(m, args.sampling, pd.read_csv(args.ct15) if args.ct15 else None)}
    for name in args.only.split(",") if args.only else producers:
        producers[name]().to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
