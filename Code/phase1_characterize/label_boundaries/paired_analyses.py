#!/usr/bin/env python3
"""Paired comparisons with uncertainty for participants, positions, junctions, and trainings.

    python paired_analyses.py --examinations EX --out DIR --topic TOPIC [inputs of the topic]

Each topic writes DIR/paired_TOPIC.csv, one row per result. All intervals resample participants within cohorts.

width        mask against CT in the same veins and arteries: the share narrowed by more than t percent for every t from 0 to 90, the area between
             the two curves, and the limits of agreement of the front-to-back diameter at five places (--lumen)
profile      the mask minus the CT along the vessel, with a band that covers all positions together (--lumen)
training     the outcome of every examination for each network, and the difference in risk from the network with joined labels, per training (--trainings A B)
origin       the same CT: from the state of the annotation to that of the prediction, the standardized risk of a gap with and without a gap in the
             annotation, the odds ratio per part of the dataset, and whether the gap of the prediction lies where its own annotation has it, over all
             CTs and in the CTs of the test split alone (--gap-origin --boundary --meta)
junctions    the rank correlation over the junctions with the uncertainty of each rate, and for other limits on label size and scan end (--structures --annotation-classes)
cohort       rates with equal weight per participant and per cohort, how often two examinations of one participant have the same status, limits for the
             examinations without a label, the change of the gap over all masks, attenuation as a smooth term, and from TotalSegmentator to the other
             networks in the same examinations (--v3 --vista)
masks        the rule for voxel neighbors that a connection needs, on both grids, and the contact area (--grids)
offsets      thick slices from 16 starts, against the share that the length of the gap along the body predicts (--offsets)
cuts         what each cut of the training labels removed, over the training CTs (--cuts)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mechanism_analyses as MA  # noqa: E402

AN, RS, KEY = MA.AN, MA.RS, MA.KEY
N_BOOT = 2000
LEVELS = np.arange(0, 91)
CLASSES = {"direct": "joined directly", "right_iliac_mediated": "joined through the right iliac vein", "disconnected": "disconnected"}


# --- shared ---------------------------------------------------------------------------------
def weights_of(frame, n_boot=N_BOOT):
    return RS.participant_weights(frame, n_boot).astype(float)


def interval(draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return {"lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975))}


def together(estimate, draws):
    """A band that holds every point at once with 95% confidence: the largest standardized deviation of a resample sets its width."""
    se = np.nanstd(draws, axis=0, ddof=1)
    use = se > 0
    factor = float(np.quantile(np.nanmax(np.abs(draws[:, use] - estimate[use]) / se[use], axis=1), 0.95))
    return estimate - factor * se, estimate + factor * se, factor


def agreement(frame, first, second, n_boot=N_BOOT):
    """Mean difference (first minus second), limits of agreement, their intervals with participants resampled, the empirical 2.5th and 97.5th
    percentiles, and the slope of the difference on the mean of the two."""
    d = frame[frame[first].notna() & frame[second].notna()].reset_index(drop=True)
    x, mean = (d[first] - d[second]).to_numpy(float), ((d[first] + d[second]) / 2).to_numpy(float)
    w = weights_of(d, n_boot)
    n = w.sum(axis=1)
    m = w @ x / n
    sd = np.sqrt(np.maximum(w @ x ** 2 / n - m ** 2, 0) * n / (n - 1))
    mm = w @ mean / n
    slope = (w @ (x * mean) / n - m * mm) / (w @ mean ** 2 / n - mm ** 2)
    bias, spread = float(x.mean()), float(x.std(ddof=1))
    fit = np.polyfit(mean, x, 1)
    low, high = np.quantile(x, (0.025, 0.975))
    row = lambda value, draws: {"value": float(value), **interval(draws)}   # noqa: E731
    base = {"n": len(d), "participants": d.participant.nunique()}
    return {"bias": {**base, **row(bias, m)}, "lower limit": {**base, **row(bias - 1.96 * spread, m - 1.96 * sd)}, "upper limit": {**base, **row(bias + 1.96 * spread, m + 1.96 * sd)},
            "empirical lower limit": {**base, "value": float(low), **interval(RS.weighted_quantiles(x, RS.participant_weights(d, n_boot), 0.025))},
            "empirical upper limit": {**base, "value": float(high), **interval(RS.weighted_quantiles(x, RS.participant_weights(d, n_boot), 0.975))},
            "slope on the mean": {**base, **row(fit[0], slope)}}


# --- width of the mask against the CT -------------------------------------------------------
def opacified(m, records, vessel):
    """The examinations with bright veins in which the path is measured, with the record of the vessel."""
    by_case = {(r["cohort"], r["case"]): r[vessel] for r in records}
    chosen = m[m.vein_core_hu >= AN.ADEQUATE_HU]
    for c in chosen.itertuples():
        q = by_case[c.cohort, c.case]
        if q["state"] == "measured" and not (vessel == "vein" and c.native_disc):
            yield c, q


def width(m, records):
    import ct_lumen as CL
    rows, points = [], []
    for vessel in ("vein", "artery"):
        frame = []
        for c, q in opacified(m, records, vessel):
            at = {source: CL.compare(q, "front", source) for source in ("ct", "strict")}
            line = {"cohort": c.cohort, "case": c.case, "participant": c.participant, **{f"{k}_{source}": v for source, r in at.items() for k, v in r.items()}}
            start = MA.end_of_trunk(np.asarray(q["s_mm"], float), np.asarray(q["label"]))
            if start is not None:
                values = {"mask": q["mask_front_mm"], "ct": q["ct_front_mm"], "strict": q["strict_front_mm"]}
                line |= {f"{name}_at_{x}": v for (name, x), v in MA.along(np.asarray(q["s_mm"], float), None, values, start).items()}
            frame.append(line)
        d = pd.DataFrame(frame)
        for source, name in (("ct", "midpoint threshold"), ("strict", "strict threshold")):
            use = d[d[f"mask_narrowing_pct_{source}"].notna() & d[f"ct_narrowing_pct_{source}"].notna()].reset_index(drop=True)
            mask, ct = use[f"mask_narrowing_pct_{source}"].to_numpy(float), use[f"ct_narrowing_pct_{source}"].to_numpy(float)
            w = weights_of(use)
            n = w.sum(axis=1)[:, None]
            above = {k: (v[:, None] > LEVELS).astype(float) for k, v in (("mask", mask), ("CT", ct))}
            above["mask minus CT"] = above["mask"] - above["CT"]
            for k, a in above.items():
                draws, seen = 100 * (w @ a) / n, 100 * a.mean(axis=0)
                lo, hi, _ = together(seen, draws)
                q1, q2 = np.quantile(draws, (0.025, 0.975), axis=0)
                rows += [{"vessel": vessel, "group": name, "quantity": f"share narrowed by more than t percent, {k}", "position": int(t), "n": len(use), "value": seen[j], "lo": q1[j], "hi": q2[j], "band_lo": lo[j], "band_hi": hi[j]}
                         for j, t in enumerate(LEVELS)]
                if k == "mask minus CT":
                    area = np.trapezoid(draws, LEVELS, axis=1) / 100
                    rows.append({"vessel": vessel, "group": name, "quantity": "area between the curves, points of narrowing", "n": len(use), "value": float(np.trapezoid(seen, LEVELS)) / 100, **interval(area)})
            rows.append({"vessel": vessel, "group": name, "quantity": "above 50 percent, mask minus CT, points", "n": len(use), "participants": use.participant.nunique(),
                         **{k: v for k, v in RS.change(use, ct > 50, mask > 50).items() if k in ("lo", "hi", "p", "gained", "lost", "before", "after")}, "value": 100 * float(((mask > 50) * 1.0 - (ct > 50)).mean())})
            both = pd.crosstab(mask > 50, ct > 50).reindex(index=[True, False], columns=[True, False], fill_value=0).to_numpy()
            rows += [{"vessel": vessel, "group": name, "quantity": q, "n": len(use), "value": int(v)} for q, v in zip(("both", "mask only", "CT only", "neither"), both.ravel())]
            places = [("narrowest point of the mask", f"mask_mm_{source}", f"ct_mm_{source}"), ("along the vessel, beyond the junction", f"mask_reference_mm_{source}", f"ct_reference_mm_{source}")]
            places += [(f"{abs(x)} mm on the side of the {'trunk' if x < 0 else 'branch'}" if x else "end of the trunk label", f"mask_at_{x}", f"{source}_at_{x}") for x in (-20, 0, 30)]
            for place, a, b in places:
                for q, value in agreement(d, a, b).items():
                    rows.append({"vessel": vessel, "group": name, "place": place, "quantity": f"mask minus CT, mm: {q}", **value})
                if source == "ct":
                    part = d[["cohort", "case", "participant", a, b]].dropna()
                    points.append(part.set_axis(["cohort", "case", "participant", "mask_mm", "ct_mm"], axis=1).assign(vessel=vessel, place=place))
    return pd.DataFrame(rows), pd.concat(points, ignore_index=True)


def profile(m, records):
    rows = []
    for vessel in ("vein", "artery"):
        frame, values = [], {"ct": [], "strict": []}
        for c, q in opacified(m, records, vessel):
            s, label = np.asarray(q["s_mm"], float), np.asarray(q["label"])
            start = MA.end_of_trunk(s, label)
            if start is None:
                continue
            at = MA.along(s, label, {"mask": q["mask_front_mm"], "ct": q["ct_front_mm"], "strict": q["strict_front_mm"]}, start)
            frame.append({"cohort": c.cohort, "participant": c.participant})
            for source in values:
                values[source].append([at.get(("mask", x), np.nan) - at.get((source, x), np.nan) for x in MA.POSITIONS])
        frame = pd.DataFrame(frame)
        w = RS.participant_weights(frame, N_BOOT)
        for source, name in (("ct", "midpoint threshold"), ("strict", "strict threshold")):
            v = np.array(values[source], float)
            use = [np.isfinite(v[:, j]) for j in range(v.shape[1])]
            seen = np.array([np.median(v[u, j]) for j, u in enumerate(use)])
            draws = np.column_stack([RS.weighted_quantiles(v[u, j], w[:, u], 0.5) for j, u in enumerate(use)])
            lo, hi, factor = together(seen, draws)
            for j, x in enumerate(MA.POSITIONS):
                rows.append({"vessel": vessel, "group": name, "quantity": "mask minus CT, mm, median", "position": x, "n": int(use[j].sum()), "value": seen[j], **interval(draws[:, j]), "band_lo": lo[j], "band_hi": hi[j], "factor": factor})
    return pd.DataFrame(rows)


# --- the training experiment ----------------------------------------------------------------
STATES = ("label absent", "no measurement", "disconnected", "narrowed by more than 50 percent", "narrowed by 50 percent or less")


def outcome(q):
    """One of STATES for one vessel of one examination."""
    if q["state"] in ("absent", "nonmeasurable"):
        return STATES[0]
    if q.get("class26") == "disconnected":
        return STATES[2]
    if q.get("narrowing_pct") is None or not np.isfinite(q["narrowing_pct"]):
        return STATES[1]
    return STATES[3] if q["narrowing_pct"] > 50 else STATES[4]


CONTRASTS = (("vein", "left_vein", "disconnected"), ("vein", "left_artery", "disconnected"), ("others", "left_artery", "disconnected"), ("others", "left_vein", "disconnected"),
             ("half", "left_vein", "disconnected"), ("half", "left_artery", "disconnected"), ("half", "left_vein", "narrowed by more than 50 percent"), ("half", "left_artery", "narrowed by more than 50 percent"),
             ("half", "left_vein", "without a usable measurement"), ("half", "left_artery", "without a usable measurement"),
             ("vein", "left_vein", "without a usable measurement"), ("vein", "left_artery", "without a usable measurement"),
             ("others", "left_artery", "without a usable measurement"), ("others", "left_vein", "without a usable measurement"))


def training(m, trainings):
    """`trainings` holds the diameter records of each training. Every examination counts in every rate."""
    person, rows, risk = dict(zip(zip(m.cohort, m.case), m.participant)), [], {}
    for number, records in enumerate(trainings, 1):
        at = {(r["cohort"], r["case"], r["arm"]): r for r in records if r["cohort"] != "released"}
        cases = sorted({k[:2] for k in at})
        frame = pd.DataFrame([{"cohort": c[0], "case": c[1], "participant": person.get(c, c[1])} for c in cases])
        for arm in [a for a in MA.ARMS if a in {k[2] for k in at}]:
            for vessel in ("left_vein", "left_artery"):
                state = np.array([outcome(at[(*c, arm)][vessel]) for c in cases])
                for s in STATES:
                    rows.append({"training": number, "arm": arm, "vessel": vessel, "quantity": s, **RS.rate(frame, state == s)})
                    risk[number, arm, vessel, s] = (state == s).astype(float)
                risk[number, arm, vessel, "without a usable measurement"] = (state != STATES[4]).astype(float)
                rows.append({"training": number, "arm": arm, "vessel": vessel, "quantity": "without a usable measurement", **RS.rate(frame, state != STATES[4])})
        risk[number, "frame"] = frame
    numbers = range(1, len(trainings) + 1)
    if any(not risk[k, "frame"].equals(risk[1, "frame"]) for k in numbers):
        raise ValueError("the trainings were evaluated in different examinations")
    frame, each = risk[1, "frame"], {}
    for number in numbers:
        for arm, vessel, q in CONTRASTS:
            a, b = risk[number, arm, vessel, q], risk[number, "intact", vessel, q]
            each[number, arm, vessel, q] = a - b
            rows.append({"training": number, "arm": f"{arm} minus intact", "vessel": vessel, "quantity": q, **RS.change(frame, b, a)})
        for q in ("narrowed by more than 50 percent", "without a usable measurement"):
            rows.append({"training": number, "arm": "half minus intact", "vessel": "left_vein minus left_artery", "quantity": q, **RS.change(frame, each[number, "half", "left_artery", q], each[number, "half", "left_vein", q])})
        for arm, near, far in (("vein", "left_vein", "left_artery"), ("others", "left_artery", "left_vein")):
            rows.append({"training": number, "arm": f"{arm} minus intact", "vessel": f"{near} minus {far}", "quantity": "disconnected", **RS.change(frame, each[number, arm, far, "disconnected"], each[number, arm, near, "disconnected"])})
    d = pd.DataFrame(rows)
    over = d[d.arm.str.contains(" minus ")].groupby(["arm", "vessel", "quantity"], sort=False).pct.agg(n="count", pct="mean", lowest="min", highest="max").reset_index()
    return pd.concat([d, over.assign(training="all")], ignore_index=True)


# --- the same CT, annotation and prediction ---------------------------------------------------
def logistic(x, y, w=None, steps=40):
    """Coefficients of a logistic regression by Newton's method, with frequency weights."""
    w, b = np.ones(len(y)) if w is None else w, np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(len(b)), x.T @ (w * (y - p)))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    return b


def standardized(d, exposure, outcome_, covariates, n_boot=N_BOOT):
    """Average predicted risk if every CT had the exposure, and if none had it; difference and ratio."""
    x = np.column_stack([np.ones(len(d)), d[exposure].astype(float), *[d[c].astype(float) for c in covariates]])
    y, one, none = d[outcome_].to_numpy(float), x.copy(), x.copy()
    one[:, 1], none[:, 1] = 1, 0

    def risks(w):
        b = logistic(x, y, w)
        return tuple(float(np.average(1 / (1 + np.exp(-v @ b)), weights=w)) for v in (one, none))
    seen, draws = risks(np.ones(len(d))), np.array([risks(w) for w in weights_of(d, n_boot)])
    table = {"risk with": (100 * seen[0], 100 * draws[:, 0]), "risk without": (100 * seen[1], 100 * draws[:, 1]), "difference, points": (100 * (seen[0] - seen[1]), 100 * (draws[:, 0] - draws[:, 1])),
             "ratio": (seen[0] / seen[1], draws[:, 0] / draws[:, 1])}
    return {k: {"n": len(d), "value": v, **interval(b)} for k, (v, b) in table.items()}


def odds(table):
    """Odds ratio of a two-by-two table with its Woolf interval."""
    a, b, c, d = np.asarray(table, float).ravel()
    ratio, se = a * d / (b * c), np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {"value": ratio, "lo": ratio * np.exp(-1.96 * se), "hi": ratio * np.exp(1.96 * se), "n": int(a + b + c + d)}


def mantel_haenszel(tables):
    """Common odds ratio over strata, with the interval of Robins, Breslow, and Greenland, and the test of Woolf for a difference between strata."""
    t = np.asarray(tables, float).reshape(-1, 4)
    a, b, c, d = t.T
    n = t.sum(axis=1)
    p, q, r, s = (a + d) / n, (b + c) / n, a * d / n, b * c / n
    var = (p * r).sum() / (2 * r.sum() ** 2) + (p * s + q * r).sum() / (2 * r.sum() * s.sum()) + (q * s).sum() / (2 * s.sum() ** 2)
    ratio = r.sum() / s.sum()
    logs, weight = np.log(a * d / (b * c)), 1 / (1 / a + 1 / b + 1 / c + 1 / d)
    chance = float(sps.chi2.sf((weight * (logs - np.average(logs, weights=weight)) ** 2).sum(), len(t) - 1))
    return {"value": ratio, "lo": ratio * np.exp(-1.96 * np.sqrt(var)), "hi": ratio * np.exp(1.96 * np.sqrt(var)), "n": int(n.sum()), "p_between_parts": chance}


def heights(both, base, rng, n_perm):
    """How far the gap of the prediction lies from that of its own annotation along the body, and from that of another CT."""
    level = both[both.annotation_z.notna() & both.prediction_z.notna()].reset_index(drop=True)
    a, b = level.annotation_z.to_numpy(), level.prediction_z.to_numpy()
    seen = float(np.median(np.abs(a - b)))
    swapped = np.array([np.median(np.abs(a - b[rng.permutation(len(b))])) for _ in range(n_perm)])
    text = "difference in height of the two gaps, measured from the end of the aorta, mm: "
    r = MA.rank_correlation(a, b)
    return [{**base, "quantity": f"{text}same CT", "n": len(level), "value": seen},
            {**base, "quantity": f"{text}annotation of another CT", "n": len(level), "value": float(np.median(swapped)), **interval(swapped), "p": float((1 + (swapped <= seen + 1e-9).sum()) / (1 + n_perm))},
            {**base, "quantity": "rank correlation of the two heights", "value": r["rho"], **{k: r[k] for k in ("n", "lo", "hi")}}]


def origin(gaps, boundary, meta, n_perm=10000):
    rows, points = [], []
    rng = np.random.default_rng(RS.SEED)
    text = [k for k, _ in MA.WIDTHS]

    def state(q):
        if q["state"] != "ok":
            return "label absent"
        w = MA.boundary_width(q)
        return "not measurable" if np.isnan(w) else next(k for k, rule in MA.WIDTHS if rule(pd.Series([w]))[0])
    for name in boundary[0]["junctions"]:
        t = pd.DataFrame([{source: state(r["junctions"][name][source]) for source in ("annotation", "prediction")} for r in boundary])
        order = [*text, "not measurable", "label absent"]
        counts = pd.crosstab(t.annotation, t.prediction).reindex(index=order, columns=order, fill_value=0)
        rows += [{"junction": name, "quantity": "from the annotation to the prediction, CTs", "from": a, "to": b, "n": int(counts.loc[a].sum()), "value": int(counts.loc[a, b])} for a in order for b in order]
    for name in gaps[0]["junctions"]:
        flat = []
        for r in gaps:
            q, about = r["junctions"][name], meta[r["case"]]
            if q["state"] != "ok":
                continue
            truth, found = q["annotation"], q["prediction"]
            artery = r["junctions"]["left iliac artery"]
            level = np.mean([artery["annotation"]["trunk_z"][0], artery["annotation"]["branch_z"][1]]) if artery["state"] == "ok" else np.nan
            flat.append({"cohort": "released", "case": r["case"], "participant": r["case"], "test": about["split"] == "test", "annotation": not truth["joined"], "prediction": not found["joined"],
                         "female": {"f": 1.0, "m": 0.0}.get(about["gender"], np.nan), "decade": pd.to_numeric(about["age"], errors="coerce") / 10, "hu": np.nan if None in truth["core_hu"] else float(np.mean(truth["core_hu"])) / 20,
                         "annotation_mm": truth["gap_mm"], "prediction_mm": found["gap_mm"], "apart": float(np.linalg.norm(np.subtract(found["gap_xyz"], truth["gap_xyz"]))) if "gap_xyz" in found and "gap_xyz" in truth else np.nan,
                         **{f"{k}_{axis}": q[k]["gap_xyz"][j] - (level if axis == "z" else 0) if "gap_xyz" in q[k] else np.nan for k in ("annotation", "prediction") for j, axis in enumerate("xyz")}})
        d = pd.DataFrame(flat)
        tables = []
        for group, part in (("training and validation part", d[~d.test]), ("test part", d[d.test]), ("all", d)):
            table = pd.crosstab(part.annotation, part.prediction).reindex(index=[True, False], columns=[True, False], fill_value=0).to_numpy()
            if (table > 0).all():
                rows.append({"junction": name, "group": group, "quantity": "odds ratio of a gap in the prediction", "p": sps.fisher_exact(table)[1], **odds(table)})
                tables += [table] if group != "all" else []
        if len(tables) == 2:
            rows.append({"junction": name, "group": "both parts", "quantity": "common odds ratio of a gap in the prediction", **mantel_haenszel(tables)})
        known = d.dropna(subset=["female", "decade", "hu"]).reset_index(drop=True)
        if known.annotation.sum() >= 20 and known.prediction.sum() >= 20:
            known["hu"], known["decade"] = known.hu - known.hu.mean(), known.decade - known.decade.mean()
            for k, value in standardized(known, "annotation", "prediction", ["hu", "female", "decade", "test"]).items():
                rows.append({"junction": name, "group": "all", "quantity": f"standardized risk of a gap in the prediction by a gap in the annotation: {k}", **value})
        both = d[d.apart.notna()].reset_index(drop=True)
        if len(both) >= 20:
            points += both.assign(junction=name)[["junction", "case", "annotation_mm", "prediction_mm", "apart", "annotation_z", "prediction_z"]].to_dict("records")
            rows.append({"junction": name, "group": "gap in both", "quantity": "rank correlation of the gap sizes", "value": (r := MA.rank_correlation(both.annotation_mm, both.prediction_mm))["rho"], **{k: r[k] for k in ("n", "lo", "hi")}})
            rows += heights(both, {"junction": name, "group": "gap in both"}, rng, n_perm)
            if both.test.sum() >= 10:                  # CTs that TotalSegmentator was not trained on, with draws of their own
                part = both[both.test]
                rows += heights(part, {"junction": name, "group": "gap in both, test part"}, np.random.default_rng([RS.SEED, 1]), n_perm)
                rows.append({"junction": name, "group": "gap in both, test part", "quantity": "rank correlation of the gap sizes", "value": (r := MA.rank_correlation(part.annotation_mm, part.prediction_mm))["rho"], **{k: r[k] for k in ("n", "lo", "hi")}})
    return pd.DataFrame(rows), pd.DataFrame(points)


# --- the junctions of the whole body --------------------------------------------------------
def states_of(records, classes, voxels=MA.MIN_VOXELS, end=MA.END_MM):
    """One row per CT and one column per junction: 1 open, 0 joined, missing where it cannot be judged."""
    names = list(records[0]["junctions"])
    out = np.full((len(records), len(names)), np.nan)
    for i, r in enumerate(records):
        for j, name in enumerate(names):
            q = r["junctions"][name]
            if "linked" not in q or min(q["n"]) < voxels:
                continue
            joined = q["linked"] if name != MA.LEFT else classes[(r.get("cohort", "released"), r["case"])] != "disconnected"
            out[i, j] = 0 if joined else np.nan if q["end_mm"] < end else 1
    return out, names


def junctions(annotations, predictions, classes, n_boot=N_BOOT):
    rng, rows = np.random.default_rng(RS.SEED), []
    people = {id(r): pd.DataFrame([{"cohort": x.get("cohort", "released"), "participant": x.get("participant", x["case"])} for x in r]) for r in (annotations, predictions)}
    for voxels, end in ((100, 10), (50, 10), (200, 10), (500, 10), (100, 5), (100, 20)):
        (a, names), (b, _) = states_of(annotations, classes, voxels, end), states_of(predictions, classes, voxels, end)
        use = (np.isfinite(a).sum(axis=0) >= MA.MIN_CASES) & (np.isfinite(b).sum(axis=0) >= MA.MIN_CASES)
        pa, pb = np.nanmean(a[:, use], axis=0), np.nanmean(b[:, use], axis=0)
        base = {"voxels": voxels, "end_mm": end, "n": int(use.sum())}
        rows.append({**base, "quantity": "rank correlation over the junctions", "value": float(sps.spearmanr(pa, pb).statistic)})
        if (voxels, end) != (100, 10):
            continue
        share = lambda w, v: (w @ np.nan_to_num(v)) / np.maximum(w @ np.isfinite(v).astype(float), 1)   # noqa: E731
        da, db = share(weights_of(people[id(annotations)], n_boot), a[:, use]), share(weights_of(people[id(predictions)], n_boot), b[:, use])
        rows.append({**base, "quantity": "rank correlation, participants resampled", "value": rows[-1]["value"], **interval([sps.spearmanr(x, y).statistic for x, y in zip(da, db)])})
        part = np.array([MA.region(n) for n, u in zip(names, use) if u])
        members, draws = [np.flatnonzero(part == g) for g in dict.fromkeys(part)], []
        for x, y in zip(da, db):
            k = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
            draws.append(sps.spearmanr(x[k], y[k]).statistic)
        rows.append({**base, "quantity": "rank correlation, participants and parts of the body resampled", "value": rows[-1]["value"], **interval(draws)})
        for n, x, y, i, j in zip([n for n, u in zip(names, use) if u], pa, pb, range(len(pa)), range(len(pb))):
            rows.append({**base, "quantity": "open, percent", "junction": n, "source": "annotations", "value": 100 * x, **interval(100 * da[:, i])})
            rows.append({**base, "quantity": "open, percent", "junction": n, "source": "predictions", "value": 100 * y, **interval(100 * db[:, j])})
    return pd.DataFrame(rows)


# --- rates over the cohorts -----------------------------------------------------------------
def spline(x, knots):
    """Restricted cubic spline: linear beyond the outer knots."""
    k, out = np.asarray(knots, float), [x]
    cube = lambda v: np.maximum(v, 0) ** 3   # noqa: E731
    for t in k[:-2]:
        out.append((cube(x - t) - cube(x - k[-2]) * (k[-1] - t) / (k[-1] - k[-2]) + cube(x - k[-1]) * (k[-2] - t) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(out)


def repeats(m, n_boot=N_BOOT):
    """How often two examinations of one participant are both joined or both not joined, with equal weight for each participant, and Scott's pi."""
    rows, people = [], m[m.groupby("participant").case.transform("size") > 1]
    for grid in AN.GRIDS:
        each = [(d.cohort.iloc[0], *(lambda x: (len(x), np.mean([a == b for i, a in enumerate(x) for b in x[i + 1:]]), x.mean()))(d[f"{grid}_disc"].to_numpy(bool))) for _, d in people.groupby("participant")]
        d = pd.DataFrame(each, columns=["cohort", "size", "same", "open"]).assign(participant=range(len(each)))
        w = weights_of(d, n_boot)
        seen, draws, share = d.same.mean(), w @ d.same.to_numpy() / w.sum(axis=1), d.open.mean()
        chance = share ** 2 + (1 - share) ** 2
        base = {"grid": grid, "n": int((d["size"] * (d["size"] - 1) // 2).sum()), "participants": len(d), "examinations": int(d["size"].sum())}
        rows.append({**base, "quantity": "pairs of examinations of one participant with the same status, percent", "value": 100 * seen, **interval(100 * draws)})
        rows.append({**base, "quantity": "pairs of examinations of one participant: Scott's pi", "value": (seen - chance) / (1 - chance)})
    return rows


def cohort(everything, m, others, n_boot=N_BOOT):
    rows = repeats(m, n_boot)
    w = weights_of(m, n_boot)
    codes = {c: m.cohort.eq(c).to_numpy(float) for c in AN.COHORTS}
    size = 1 / m.groupby("participant").case.transform("size").to_numpy(float)
    for grid in AN.GRIDS:
        y = m[f"{grid}_disc"].to_numpy(float)
        rates = {"each examination": (y.mean(), w @ y / w.sum(axis=1)), "each participant": (np.average(y, weights=size), w @ (y * size) / (w @ size)),
                 "each cohort": (np.mean([np.average(y, weights=c) for c in codes.values()]), np.mean([w @ (y * c) / (w @ c) for c in codes.values()], axis=0))}
        rows += [{"grid": grid, "quantity": f"disconnected, percent, equal weight for {k}", "n": len(m), "value": 100 * v, **interval(100 * b)} for k, (v, b) in rates.items()]
        lost, total = len(everything) - len(m), len(everything)
        rows += [{"grid": grid, "quantity": f"disconnected, percent, if the examinations without a label were {k}", "n": total, "events": int(y.sum()) + e, "value": 100 * (y.sum() + e) / total} for k, e in (("all joined", 0), ("all disconnected", lost))]
    change = m[KEY + ["participant"]].assign(change=pd.to_numeric(m.inference_bridging_gap_mm) - pd.to_numeric(m.native_bridging_gap_mm))
    r = RS.paired_median(change, "change")
    rows.append({"quantity": "gap on the inference grid minus gap on the native grid, mm, 0 where joined: median", "value": r["median"], **{k: r[k] for k in ("n", "lo", "hi", "p", "q1", "q3")}})
    rows.append({"quantity": "gap on the inference grid minus gap on the native grid, mm, 0 where joined: mean", "n": len(m), "value": change.change.mean(), **interval(w @ change.change.to_numpy() / w.sum(axis=1))})
    rows += [{"quantity": f"gap {k} on the inference grid, percent", "n": len(m), "events": int(v.sum()), "value": 100 * v.mean(), **interval(100 * (w @ v.to_numpy(float)) / w.sum(axis=1))}
             for k, v in (("larger", change.change > 1e-6), ("smaller", change.change < -1e-6), ("the same", change.change.abs() <= 1e-6))]
    known = m[m.vein_core_hu.notna()].reset_index(drop=True)
    x, wk = known.vein_core_hu.to_numpy(float), weights_of(known, 1000)
    knots, y = np.quantile(x, (0.05, 0.35, 0.65, 0.95)), known.native_disc.to_numpy(float)
    dummies = np.column_stack([known.cohort.eq(c).to_numpy(float) for c in AN.COHORTS[1:]])
    design = lambda v: np.column_stack([np.ones(len(v)), spline((v - 100) / 50, (knots - 100) / 50), dummies])   # noqa: E731
    full, linear = design(x), np.delete(design(x), (2, 3), axis=1)
    b, bl = logistic(full, y), logistic(linear, y)
    ll = lambda d, c: float((y * (d @ c) - np.logaddexp(0, d @ c)).sum())   # noqa: E731
    rows.append({"quantity": "attenuation: test of a curved relation", "n": len(known), "p": float(sps.chi2.sf(2 * (ll(full, b) - ll(linear, bl)), 2))})
    grid_ = np.arange(40, 221, 10)
    at = [design(np.full(len(x), v, float)) for v in grid_]
    curve = lambda c, weight: np.array([np.average(1 / (1 + np.exp(-d @ c)), weights=weight) for d in at])   # noqa: E731
    draws = np.array([curve(logistic(full, y, v), v) for v in wk])
    seen = curve(b, np.ones(len(x)))
    rows += [{"quantity": "attenuation: standardized share disconnected, percent", "position": int(v), "n": len(known), "value": 100 * seen[j], **interval(100 * draws[:, j])} for j, v in enumerate(grid_)]
    for name, records in others.items():
        new = {(r["cohort"], r["case"]): r for r in records}
        for grid, field in (("native", "input_grid"), ("inference", "inference")):
            kind = pd.Series([(new.get(k, {}).get(field) or {}).get("class26") for k in zip(m.cohort, m.case)])
            ok = (kind.notna() & kind.ne("nonmeasurable")).to_numpy()
            table = pd.crosstab(m[f"{grid}_class26"][ok], kind[ok]).reindex(index=list(CLASSES), columns=list(CLASSES), fill_value=0)
            rows += [{"grid": grid, "network": name, "quantity": "from TotalSegmentator to the other network, examinations", "from": CLASSES[a], "to": CLASSES[c], "n": int(ok.sum()), "value": int(table.loc[a, c])} for a in CLASSES for c in CLASSES]
            r = RS.change(m[ok].reset_index(drop=True), m[f"{grid}_disc"][ok].to_numpy(), kind[ok].eq("disconnected").to_numpy())
            rows.append({"grid": grid, "network": name, "quantity": "disconnected, other network minus TotalSegmentator, points", "value": r["pct"], **{k: r[k] for k in ("n", "lo", "hi", "p", "gained", "lost")}})
    return pd.DataFrame(rows)


# --- rules for neighbors, contact, and offsets ----------------------------------------------
RULES = ("6", "18", "26")
NEEDS = {"6": "joined by faces", "18": "joined by edges, not by faces", "26": "joined by corners only"}


def strictest(q):
    """The strictest rule under which the two labels are still joined."""
    return next((NEEDS[k] for k in RULES if q[f"class{k}"] != "disconnected"), "disconnected")


def masks(m, records):
    at, rows = {(r["cohort"], r["case"]): r for r in MA.checked(records, "masks")}, []
    for grid in AN.GRIDS:
        for k in ("26", "6"):
            if [at[c][grid]["left_vein"][f"class{k}"] for c in zip(m.cohort, m.case)] != m[f"{grid}_class{k}"].tolist():
                raise ValueError(f"{grid}: the classes of the paper are not reproduced with {k} neighbors")
    for vessel in ("left_vein", "right_vein", "left_artery"):
        for grid in AN.GRIDS:
            d = m[KEY + ["participant"]].copy()
            q = [at[c][grid][vessel] for c in zip(m.cohort, m.case)]
            d = d[[x["state"] == "ok" for x in q]].reset_index(drop=True)
            q = [x for x in q if x["state"] == "ok"]
            need = np.array([strictest(x) for x in q])
            for text in (*NEEDS.values(), "disconnected"):
                rows.append({"vessel": vessel, "grid": grid, "quantity": text, **RS.rate(d, need == text)})
            for k in RULES:
                rows.append({"vessel": vessel, "grid": grid, "quantity": f"disconnected, {k} neighbors", **RS.rate(d, np.array([x[f"class{k}"] == "disconnected" for x in q]))})
            for name, key in (("contact of the trunk with both branches, mm2", "contact_mm2"), ("contact of the branch with the rest, mm2", "contact_branch_mm2")):
                d["value"] = [x[key] for x in q]
                rows.append({"vessel": vessel, "grid": grid, "quantity": name, **RS.median(d, "value")})
                rows.append({"vessel": vessel, "grid": grid, "quantity": f"{name}, where joined", **RS.median(d[need != "disconnected"].reset_index(drop=True), "value")})
    return pd.DataFrame(rows)


def offsets(records, n_boot=N_BOOT):
    """The share of the 16 starts with separate labels, per examination. A start that leaves no voxel of a label is counted apart, and both ways as limits."""
    records, rows, points = MA.checked(records, "offsets"), [], []
    base = pd.DataFrame([{k: r[k] for k in ("cohort", "case", "participant")} for r in records])
    before = np.array([r["baseline_class26"] == "disconnected" for r in records], float)
    for target in sorted({s["target_spacing_mm"] for s in records[0]["samples"]}):
        part = [[s for s in r["samples"] if s["target_spacing_mm"] == target] for r in records]
        lost = np.array([np.mean([s["lost"] for s in p]) for p in part])
        for rule in ("26", "18", "6"):
            start = np.array([r[f"baseline_class{rule}"] == "disconnected" for r in records], float)
            for text, value in (("", np.nan), (", lost labels as joined", 0.0), (", lost labels as disconnected", 1.0)):
                share = np.array([np.nanmean([value if s["lost"] else s[f"class{rule}"] == "disconnected" for s in p]) if not (np.isnan(value) and all(s["lost"] for s in p)) else np.nan for p in part])
                ok = np.isfinite(share)
                r = RS.change(base[ok].reset_index(drop=True), start[ok], share[ok])
                rows.append({"target_mm": target, "rule": rule, "quantity": f"disconnected, mean over the starts{text}", "n": int(ok.sum()), "value": r["after"], "before": r["before"], "change": r["pct"], "change_lo": r["lo"], "change_hi": r["hi"], "p": r["p"]})
        rows.append({"target_mm": target, "quantity": "starts that leave no voxel of a label, percent", "n": len(records), "value": 100 * lost.mean()})
        joined = np.array([np.mean([not s["lost"] and s["class26"] != "disconnected" for s in p]) for p in part])
        length = np.array([np.nan if r.get("empty_mm") is None else r["empty_mm"] for r in records], float)
        ok = (before == 1) & np.isfinite(length)
        expected = np.maximum(0, 1 - length / target)
        d = base[ok].assign(seen=100 * joined[ok], expected=100 * expected[ok], length=length[ok]).reset_index(drop=True)
        d["difference"] = d.seen - d.expected
        w = weights_of(d, n_boot)
        for text, column in (("share of the starts that joins separate labels, percent, seen", "seen"), ("share of the starts that joins separate labels, percent, expected from the length of the gap", "expected"), ("seen minus expected, points", "difference")):
            v = d[column].to_numpy(float)
            rows.append({"target_mm": target, "quantity": text, "n": len(d), "value": v.mean(), **interval(w @ v / w.sum(axis=1))})
        for low, high in ((0, 0.01), (0.01, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 1e9)):
            use = d.length.between(low, high, inclusive="left" if low else "both").to_numpy() if low else (d.length <= high).to_numpy()
            if use.sum() >= 5:
                v = d[use].reset_index(drop=True)
                vw = weights_of(v, n_boot)
                rows.append({"target_mm": target, "quantity": "seen", "from": low, "to": high, "n": len(v), "value": v.seen.mean(), **interval(vw @ v.seen.to_numpy() / vw.sum(axis=1)), "expected": v.expected.mean()})
        rows.append({"target_mm": target, "quantity": "separate labels that never lie above one another", "n": int((before == 1).sum()), "value": int(((before == 1) & ~np.isfinite(length)).sum())})
        rows.append({"target_mm": target, "quantity": "joined labels: share of the starts that separates them, percent", "n": int((before == 0).sum()), "value": 100 * float(1 - (joined + lost)[before == 0].mean())})
        points += d.assign(target_mm=target).to_dict("records")
    return pd.DataFrame(rows), pd.DataFrame(points)


def cuts(records):
    """Volume that a cut removed, in mm3 and in percent of the label, and the area over which the labels touched before."""
    rows, train = [], [r for r in records if r["role"] == "training"]
    for name in train[0]["cut_size"]:
        d = pd.DataFrame([r["cut_size"][name] for r in train])
        d["percent of the label"] = 100 * d.removed_mm3 / d.label_mm3
        for column in d.columns:
            q1, middle, q3 = d[column].quantile([0.25, 0.5, 0.75])
            rows.append({"label": name, "quantity": column, "n": len(d), "median": middle, "q1": q1, "q3": q3, "nothing_removed": int(d.removed_mm3.eq(0).sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", required=True, choices=("width", "profile", "training", "origin", "junctions", "cohort", "masks", "offsets", "cuts"))
    parser.add_argument("--trainings", nargs="+")
    for name in ("examinations", "out", "lumen", "gap-origin", "boundary", "meta", "structures", "annotation-classes", "v3", "vista", "grids", "offsets", "cuts"):
        parser.add_argument(f"--{name}")
    args = parser.parse_args(argv)
    everything, m = AN.load(args.examinations)
    records = lambda path, what: MA.checked(MA.rows_of(path), what)   # noqa: E731
    points = None
    if args.topic == "width":
        table, points = width(m, records(args.lumen, "lumen"))
    elif args.topic == "profile":
        table = profile(m, records(args.lumen, "lumen"))
    elif args.topic == "training":
        table = training(m, [MA.rows_of(p) for p in args.trainings])
    elif args.topic == "origin":
        meta = pd.read_csv(args.meta, sep=";", encoding="utf-8-sig").set_index("image_id")[["split", "gender", "age"]].to_dict("index")
        table, points = origin(records(args.gap_origin, "gap origin"), records(args.boundary, "boundary"), meta)
    elif args.topic == "junctions":
        folder = pathlib.Path(args.structures)
        classes = {("released", r["case"]): r["class26"] for r in MA.rows_of(args.annotation_classes)} | dict(zip(zip(m.cohort, m.case), m.inference_class26))
        table = junctions([r for r in records(folder / "annotations.jsonl", "annotations")], [r for p in sorted(folder.glob("predictions_*.jsonl")) for r in records(p, "predictions")], classes)
    elif args.topic == "cohort":
        table = cohort(everything, m, {"TotalSegmentator, version 3": records(args.v3, "v3"), "VISTA3D": records(args.vista, "vista")})
    elif args.topic == "masks":
        table = masks(m, MA.rows_of(args.grids))
    elif args.topic == "offsets":
        table, points = offsets(MA.rows_of(args.offsets))
    else:
        table = cuts(MA.rows_of(args.cuts))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"paired_{args.topic}.csv", index=False, float_format="%.10g")
    if points is not None:
        points.to_csv(out / f"paired_{args.topic}_points.csv", index=False, float_format="%.6g")
    print(f"{args.topic}: {len(table)} rows")


if __name__ == "__main__":
    main()
