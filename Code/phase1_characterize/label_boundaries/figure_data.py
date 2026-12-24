#!/usr/bin/env python3
"""The numbers behind every chart, one table per panel.

    data = Data(places)                          # the content of places.json
    data.panel("4c")                             # what is drawn, and what the source data file holds

A panel is computed from the record of each examination where single examinations are drawn, and read from the result
tables where proportions are drawn. `check` compares both, so that a figure cannot disagree with the text.
"""
from __future__ import annotations

import functools
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyse as AN  # noqa: E402
import ct_lumen as CL  # noqa: E402
import mechanism_analyses as MA  # noqa: E402
import paired_analyses as PA  # noqa: E402
import boundary_statistics as RS  # noqa: E402
import source_data as SD  # noqa: E402
import structure_junctions as SJ  # noqa: E402
import supporting as SU  # noqa: E402

KEY = ["cohort", "case"]
VESSELS = ("Left iliac vein", "Right iliac vein", "Left brachiocephalic vein", "Left common iliac artery")
NETWORKS = (("total", "TotalSegmentator"), ("intact", "Joined labels"), ("vein", "Vein cut"), ("others", "Artery cut"), ("half", "Mixed labels"))
EXPERIMENT_NAME = {"total": "TotalSegmentator"}
KINDS = (("joined by the export", "Joined by the export"), ("connected on both grids, by edges or corners only", "Edges or corners only"), ("connected on both grids, through faces", "Through faces"))
WIDTHS = ("Not joined", "Under 50%", "50 to under 80%", "80% or more")
CONTACTS = ("joined by faces", "joined by edges, not by faces", "joined by corners only", "disconnected")
PLACES = ("narrowest point of the mask", "along the vessel, beyond the junction")
CHANGES = {"disconnected": "Not joined", "without a usable measurement": "No path, no diameter, or above 50%"}
OUTCOMES = ("Label absent", "No path", "No distal diameter", "Narrowing above 50%", "Narrowing of 50% or less")
JUNCTION_NAMES = {"inferior_vena_cava": "Inferior vena cava", "iliac_vena_left": "left iliac vein", "iliac_vena_right": "right iliac vein", "iliac_artery_left": "left common iliac artery",
                  "iliac_artery_right": "right common iliac artery", "superior_vena_cava": "Superior vena cava", "brachiocephalic_vein_left": "left brachiocephalic vein",
                  "brachiocephalic_vein_right": "right brachiocephalic vein", "common_carotid_artery_left": "left common carotid artery", "common_carotid_artery_right": "right common carotid artery",
                  "subclavian_artery_left": "left subclavian artery", "subclavian_artery_right": "right subclavian artery", "atrial_appendage_left": "left atrial appendage"}


def lines(pattern):
    files = sorted(glob.glob(str(pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    return [json.loads(line) for f in files for line in open(f)]


def outcome(d):
    """What the measurement returned, one state for each row; the states exclude each other and none is left out."""
    absent = d.label_absent if "label_absent" in d else np.zeros(len(d), bool)
    return np.select([absent, d.no_path, d.narrowing_pct.isna(), d.narrowing_pct > 50], OUTCOMES[:4], OUTCOMES[4])


def junction_name(pair):
    first, second = (JUNCTION_NAMES.get(p, p.replace("_", " ")) for p in pair)
    return f"{first[0].upper()}{first[1:]} - {second[0].lower()}{second[1:]}"


class Data:
    """`places` names the files: tables (folder), artery and right_vein (folders), ball, lumen, upper, boundary, experiment, experiment_repeat, scores (patterns).
    The table with one row per examination is ex.csv.gz in the folder of the tables, or the file `examinations`. A second folder of tables can be named `cases`."""

    def __init__(self, places):
        self.at = {k: str(v) for k, v in places.items()}
        self.all, self.m = AN.load(self.at.get("examinations", pathlib.Path(self.at["tables"]) / "ex.csv.gz"))

    @functools.lru_cache(maxsize=None)
    def table(self, name):
        found = [f for f in (pathlib.Path(self.at[k]) / f"{name}.csv" for k in ("tables", "cases") if k in self.at) if f.exists()]
        if len(found) != 1:
            raise FileNotFoundError(f"{name}.csv: {len(found)} files")
        return pd.read_csv(found[0], low_memory=False)

    def one(self, name, **where):
        d = self.table(name)
        for k, v in where.items():
            d = d[d[k].eq(v)]
        if len(d) != 1:
            raise KeyError(f"{name} {where}: {len(d)} rows")
        return d.iloc[0]

    @functools.lru_cache(maxsize=None)
    def panel(self, name):
        return getattr(self, f"panel_{name}")()

    # Figure 2
    def panel_2e(self):
        return pd.concat([SD.figure_2d(self.m, g).assign(Grid=g) for g in ("inference", "native")], ignore_index=True)

    def panel_2f(self):
        """The bridging gap of every disconnected examination on each grid."""
        rows = [self.m.loc[self.m[f"{g}_disc"], KEY + [f"{g}_bridging_gap_mm"]].rename(columns={f"{g}_bridging_gap_mm": "gap_mm"}).assign(grid=g) for g in ("inference", "native")]
        return pd.concat(rows, ignore_index=True)[["grid", *KEY, "gap_mm"]]

    def panel_2g(self):
        """By which contact the labels are joined: the strictest rule under which a path still exists, on both grids."""
        d = self.table("paired_masks")
        d = d[d.vessel.isin(["left_vein", "left_artery"]) & d.quantity.isin(CONTACTS)]
        return d.assign(vessel=d.vessel.map({"left_vein": VESSELS[0], "left_artery": VESSELS[3]}))[["vessel", "grid", "quantity", "events", "n", "pct", "lo", "hi"]].rename(columns={"quantity": "joined_by", "events": "examinations"}).reset_index(drop=True)

    def panel_2h(self):
        """The largest ball that can pass from one trunk to the other, in every examination in which they are joined."""
        by_case, out = {(r["cohort"], r["case"]): r for r in lines(self.at["ball"])}, []
        for grid in ("inference", "native"):
            artery = [2 * by_case[k][grid].get("bottleneck_radius_mm", np.nan) for k in zip(self.m.cohort, self.m.case)]
            for vessel, mm in ((VESSELS[0], 2 * pd.to_numeric(self.m[f"{grid}_cl_bottleneck_radius_mm"])), (VESSELS[3], np.array(artery, float))):
                out.append(self.m[KEY].assign(grid=grid, vessel=vessel, ball_mm=np.asarray(mm)))
        return pd.concat(out, ignore_index=True).dropna(subset=["ball_mm"]).reset_index(drop=True)[["grid", "vessel", *KEY, "ball_mm"]]

    # Figure 3
    def panel_3f(self):
        """The curves as they were drawn (written by figure_cases.py)."""
        d = self.table("attenuation_line")
        return d[d.position_mm.abs().le(13)].reset_index(drop=True)

    def panel_3g(self):
        """Attenuation in the gap and 10 mm beside it, on a scale from muscle (0) to the veins (100), where the two differ by at least 40 HU."""
        d = self.m[self.m.distinct & self.m.native_disc & self.m.native_corridor_hu.notna()]
        scale = lambda hu, r: 100 * (hu - r.muscle_hu) / (r.vein_core_hu - r.muscle_hu)      # noqa: E731
        rows = [{"place": "In the gap", "cohort": r.cohort, "case": r.case, "attenuation_pct": scale(r.native_corridor_hu, r)} for r in d.itertuples()]
        rows += [{"place": "10 mm beside it", "cohort": r.cohort, "case": r.case, "attenuation_pct": scale(hu, r)} for r in d.itertuples() if isinstance(r.native_corridor_controls, str) for hu in json.loads(r.native_corridor_controls)]
        return pd.DataFrame(rows)

    # Figure 4
    def panel_4b(self):
        d = self.table("profile")
        d = d[d.source.eq("cohorts") & d.group.eq("all") & d.width.isin(["mask, front to back", "CT, front to back"])]
        return d[["vessel", "width", "position_mm", "n", "median", "q1", "q3"]].reset_index(drop=True)

    def panel_4c(self):
        """Mask minus CT, front to back, in the same examination at the same place along the vessel (midpoint threshold)."""
        by_case = {(r["cohort"], r["case"]): r for r in lines(self.at["lumen"])}
        out = []
        for vessel in ("vein", "artery"):
            frames = []
            for c in self.m[self.m.vein_core_hu >= 100].itertuples():
                q = by_case[c.cohort, c.case][vessel]
                if q["state"] != "measured" or (vessel == "vein" and c.native_disc):
                    continue
                s, label = np.asarray(q["s_mm"], float), np.asarray(q["label"])
                start = MA.end_of_trunk(s, label)
                if start is None:
                    continue
                w = MA.along(s, label, {"mask": q["mask_front_mm"], "ct": q["ct_front_mm"]}, start)
                frames += [{"cohort": c.cohort, "participant": c.participant, "case": c.case, "position_mm": x, "difference_mm": w["mask", x] - w["ct", x]} for x in MA.POSITIONS if ("mask", x) in w and ("ct", x) in w]
            for x, part in pd.DataFrame(frames).groupby("position_mm"):
                r = RS.paired_median(part.reset_index(drop=True), "difference_mm")
                out.append({"vessel": vessel, "position_mm": x, "n": len(part), "median_difference_mm": r["median"], "lo": r["lo"], "hi": r["hi"]})
        band = self.table("paired_profile")
        band = band[band.group.eq("midpoint threshold") & band.quantity.eq("mask minus CT, mm, median")].rename(columns={"position": "position_mm"})
        return pd.DataFrame(out).merge(band[["vessel", "position_mm", "band_lo", "band_hi"]], on=["vessel", "position_mm"], how="left", validate="one_to_one")

    def narrowing(self):
        """Apparent narrowing on the native grid; `no_path` where the trunks are not joined, missing where there is no distal diameter."""
        out = [self.m[KEY].assign(vessel=VESSELS[0], no_path=self.m.native_disc, narrowing_pct=self.m.native_narrowing_pct)]
        for name, key in ((VESSELS[1], "right_vein"), (VESSELS[3], "artery")):          # the rows of the result table
            v = SU.all_measured(SU.measured(self.at[key]), self.m, name)
            v = v[~v.state.isin(["no label", "empty label"]) & v.grid.eq("native")].merge(self.m[KEY], on=KEY)
            out.append(v[KEY].assign(vessel=name, no_path=v.path.ne(True), narrowing_pct=v.narrowing_pct))
        r = [(x, x["native"]["left_brachiocephalic_vein"]) for x in lines(self.at["upper"])]
        out.append(pd.DataFrame([{"cohort": x["cohort"], "case": x["case"], "vessel": VESSELS[2], "no_path": not v["path"], "narrowing_pct": v.get("narrowing_pct")} for x, v in r if v["status"] == "measured"]))
        d = pd.concat(out, ignore_index=True)
        d["narrowing_pct"] = d.narrowing_pct.astype(float)
        return d

    def panel_4d(self):
        d = self.narrowing()
        return d.assign(outcome=outcome(d))[["vessel", *KEY, "outcome", "no_path", "narrowing_pct"]]

    def panel_4e(self):
        """One vein per row: its narrowing on the mask and on the CT (strict and midpoint threshold), each at its own narrowest point."""
        by_case = {(r["cohort"], r["case"]): r["vein"] for r in lines(self.at["lumen"])}
        rows = []
        for c in self.m[(self.m.vein_core_hu >= 100) & ~self.m.native_disc].itertuples():
            strict, mid = (CL.compare(by_case[c.cohort, c.case], "front", k) for k in ("strict", "ct"))
            rows.append({"cohort": c.cohort, "case": c.case, "mask_narrowing_pct": strict.get("mask_narrowing_pct"), "ct_narrowing_pct": strict.get("ct_narrowing_pct"), "ct_narrowing_midpoint_pct": mid.get("ct_narrowing_pct")})
        return pd.DataFrame(rows).dropna(subset=["mask_narrowing_pct", "ct_narrowing_pct"]).reset_index(drop=True)

    def panel_4f(self):
        """Width from front to back on the mask and on the CT (midpoint threshold) at the narrowest point of the mask and beyond the junction, one vein per row."""
        d = self.table("paired_width_points")
        d = d[d.vessel.eq("vein") & d.place.isin(PLACES)].reset_index(drop=True)
        return d.assign(mean_mm=(d.mask_mm + d.ct_mm) / 2, difference_mm=d.mask_mm - d.ct_mm)[["place", *KEY, "mask_mm", "ct_mm", "mean_mm", "difference_mm"]]

    def limits_4f(self, place):
        """Bias and 95% limits of agreement: (value, lower and upper end of its interval) by name."""
        w = self.table("paired_width")
        w = w[w.vessel.eq("vein") & w.group.eq("midpoint threshold") & w.place.eq(place)].set_index("quantity")
        return {k: tuple(w.loc[f"mask minus CT, mm: {k}", ["value", "lo", "hi"]]) for k in ("bias", "lower limit", "upper limit")}

    def panel_4g(self):
        """The share of vessels that are narrowed by more than t percent, for every t, on the mask and on the CT."""
        w, out = self.table("paired_width"), []
        for vessel, name in (("vein", VESSELS[0]), ("artery", VESSELS[3])):
            for source, group, quantity in (("mask", "midpoint threshold", "mask"), ("CT, midpoint threshold", "midpoint threshold", "CT"), ("CT, strict threshold", "strict threshold", "CT")):
                d = w[w.vessel.eq(vessel) & w.group.eq(group) & w.quantity.eq(f"share narrowed by more than t percent, {quantity}")]
                out.append(d.assign(vessel=name, source=source).rename(columns={"position": "narrowing_pct", "value": "share_pct"})[["vessel", "source", "narrowing_pct", "n", "share_pct", "lo", "hi", "band_lo", "band_hi"]])
        out = pd.concat(out, ignore_index=True)
        return out.assign(band_lo=out.band_lo.clip(0), band_hi=out.band_hi.clip(upper=100))          # a band of percentages ends at 0 and 100

    # Figure 5
    def panel_5a(self):
        d = self.table("structures").set_index(["junction", "source"])
        rows = []
        for group, pairs in SJ.PAIRS.items():
            for pair in pairs:
                for source in ("annotations", "predictions"):
                    r = d.loc[(SJ.key(pair), source)]
                    rows.append({"group": group, "junction": junction_name(pair), "labels": source, "not_joined": r.events, "n": r.n, "pct": r.pct, "lo": r.lo, "hi": r.hi})
        return pd.DataFrame(rows)

    def panel_5c(self):
        rows = []
        for name, junction, group in (("Left iliac vein, test split", "IVC to left iliac vein", "test part"), ("Left iliac vein, all", "IVC to left iliac vein", "all"),
                                      ("Right iliac vein, all", "IVC to right iliac vein", "all"), ("Left common iliac artery, all", "Aorta to left common iliac artery", "all")):
            for state, quantity in (("joined", "prediction open where the annotation is joined"), ("not joined", "prediction open where the annotation is open")):
                r = self.one("inheritance", junction=junction, group=group, quantity=quantity)
                rows.append({"vessel": name, "annotation": state, "prediction_not_joined": r.events, "n": r.n, "pct": r.pct, "lo": r.lo, "hi": r.hi})
            no, yes = rows[-2], rows[-1]                          # the odds ratio of the counts that are drawn
            r = PA.odds([yes["prediction_not_joined"], yes["n"] - yes["prediction_not_joined"], no["prediction_not_joined"], no["n"] - no["prediction_not_joined"]])
            rows[-1].update({"odds_ratio": r["value"], "or_lo": r["lo"], "or_hi": r["hi"]})
        return pd.DataFrame(rows)

    def correlation(self, group="all junctions"):
        """Spearman correlation of the open shares of the junctions, annotation against prediction: (value, number of junctions)."""
        r = self.one("structures", junction=group, source="rank correlation of the open shares")
        return r.rho, int(r.n)

    def panel_5e(self):
        """The CTs in which annotation and prediction both join the veins: the width of each."""
        d = self.panel("5d").pivot(index="case", columns="labels", values="width_pct").dropna()
        d = d[(d > 0).all(axis=1)].reset_index().rename(columns={"annotation": "annotation_width_pct", "prediction": "prediction_width_pct"})
        return d.rename_axis(None, axis=1)

    def states_5d(self):
        d = self.panel("5d")
        w = d.width_pct
        return d.assign(state=np.select([w.eq(0), w < 50, w < 80], WIDTHS[:3], WIDTHS[3]))

    def panel_5d(self):
        """Width of the left iliac vein's connection in each released CT, zero where the labels are not joined."""
        rows = [{"case": r["case"], "labels": source, "width_pct": MA.boundary_width(r["junctions"]["left iliac vein"][source])}
                for r in lines(self.at["boundary"]) if r["status"] == "ok" and "left iliac vein" in r["junctions"] for source in ("annotation", "prediction")]
        return pd.DataFrame(rows).dropna().reset_index(drop=True)[["labels", "case", "width_pct"]]

    def panel_5d_changes(self):
        """How many CTs go from each state of the annotation (rows) to each state of the prediction, for the vein and the artery beside it."""
        d = self.table("paired_origin")
        d = d[d.quantity.eq("from the annotation to the prediction, CTs") & d.junction.isin(["left iliac vein", "left iliac artery"])]
        names = dict(zip(("not joined", "joined, below 50 percent", "50 to below 80 percent", "80 percent or more"), WIDTHS))
        return pd.DataFrame({"vessel": d.junction.map({"left iliac vein": VESSELS[0], "left iliac artery": VESSELS[3]}), "annotation": d["from"].map(names), "prediction": d["to"].map(names), "cts": d.value.fillna(0).astype(int)}).dropna().reset_index(drop=True)

    def panel_5f(self):
        """Height of the gap in the annotation and in the prediction, measured from the end of the aorta, where both have one."""
        d = self.table("paired_origin_points")
        d = d[d.junction.eq("left iliac vein") & d.annotation_z.notna() & d.prediction_z.notna()]
        return d.rename(columns={"annotation_z": "annotation_height_mm", "prediction_z": "prediction_height_mm"})[["case", "annotation_height_mm", "prediction_height_mm"]].reset_index(drop=True)

    def distances_5f(self):
        """The distance in height between the predicted gap and the annotated gap of the same CT, and of every other CT."""
        d = self.panel("5f")
        far = np.abs(d.prediction_height_mm.to_numpy()[:, None] - d.annotation_height_mm.to_numpy()[None])
        same = np.eye(len(d), dtype=bool)
        return far[same], far[~same]

    def panel_5g(self):
        """The mean class scores inside the gap of every examination that the scores leave disconnected, on the inference grid."""
        both = {tuple(k) for k in self.m[KEY].to_numpy()}
        rows = [r for r in lines(self.at["scores"]) if r["class26"] == "disconnected" and (r["cohort"], r["case"]) in both]
        return pd.DataFrame([{"cohort": r["cohort"], "case": r["case"], "background_score": r["gap"]["background"], "vein_score": r["gap"]["vein"], "other_score": r["gap"]["other"]} for r in rows])

    # Figure 6
    def reference_artery(self):
        """TotalSegmentator at the aorta and the left common iliac artery, in the examinations of the experiment."""
        sample = {(r["cohort"], r["case"]) for r in lines(self.at["experiment"]) if r["cohort"] != "released"}
        d = self.m[np.array([k in sample for k in zip(self.m.cohort, self.m.case)]) & self.m.inference_aorta_iliac_artery_left_linked.notna()].reset_index(drop=True)
        return d, ~d.inference_aorta_iliac_artery_left_linked.astype(bool)

    def panel_6c(self):
        rows = []
        for training, name in ((1, "experiment"), (2, "experiment_repeat")):
            for vessel, junction in (("Left iliac vein", MA.LEFT), ("Left common iliac artery", "aorta to iliac_artery_left")):
                for arm, label in NETWORKS:
                    if arm == "total" and training == 2:
                        continue
                    if arm == "total" and vessel == VESSELS[3]:          # the same examinations, from the measurements of the main run
                        r = pd.Series(RS.rate(*self.reference_artery()))
                    else:
                        r = self.one(name, group="examinations of the cohorts", junction=junction, arm=EXPERIMENT_NAME.get(arm, arm), quantity="open")
                    rows.append({"network": label, "training": training if arm != "total" else 0, "vessel": vessel, "not_joined": r.events, "n": r.n, "pct": r.pct, "lo": r.lo, "hi": r.hi})
        return pd.DataFrame(rows)

    def panel_6c_changes(self):
        """Each network minus the network with joined labels, in the same 300 examinations, in percentage points."""
        d = self.table("paired_training")
        arms = {"vein minus intact": "Vein cut", "others minus intact": "Artery cut", "half minus intact": "Mixed labels"}
        d = d[d.arm.isin(arms) & d.training.ne("all") & d.vessel.isin(["left_vein", "left_artery"]) & d.quantity.isin(CHANGES)]
        return pd.DataFrame({"outcome": d.quantity.map(CHANGES), "network": d.arm.map(arms), "training": d.training.astype(int), "vessel": d.vessel.map({"left_vein": VESSELS[0], "left_artery": VESSELS[3]}),
                             "n": d.n, "change_points": d.pct, "lo": d.lo, "hi": d.hi, "gained": d.gained, "lost": d.lost}).reset_index(drop=True)

    def panel_6a(self):
        """In how many of the training CTs the labels were cut."""
        d = self.table("experiment_design").set_index("item").n
        n, half = int(d["training cases"]), int(d["cases with cut veins in the fourth arm"])
        return pd.DataFrame([{"network": label, "training_cts": n, "veins_cut": v, "arteries_cut": a}
                             for (_, label), v, a in zip(NETWORKS[1:], (0, n, 0, half), (0, 0, n, n - half))])

    def panel_6f(self):
        """In the held-out CTs: how many training labels had a gap, and how many predictions have one, for five junctions, four networks and two trainings."""
        d = self.table("training_shares")
        d = d[d.group.eq("held-out CTs") & d.quantity.eq("open")]
        return pd.DataFrame({"junction": [junction_name(j.split(" to ")) for j in d.junction], "network": d.arm.map(dict(NETWORKS)), "training": d.training.astype(int), "training_labels_with_a_gap": d.labels_events.astype(int),
                             "training_labels": d.labels_n.astype(int), "training_labels_pct": d.labels_pct, "predictions_with_a_gap": d.events.astype(int), "predictions": d.n.astype(int), "predictions_pct": d.pct,
                             "lo": d.lo, "hi": d.hi}).reset_index(drop=True)

    def panel_6g(self):
        """The narrowing from front to back of the vessels that were also measured on the CT, on the CT and on the mask of every network."""
        d = self.table("same_vessels_points")
        return d.assign(vessel=d.vessel.map({"left_vein": VESSELS[0], "left_artery": VESSELS[3]}), source=d.source.replace(dict(NETWORKS)))[["vessel", "source", "training", *KEY, "no_path", "narrowing_pct"]].reset_index(drop=True)

    def panel_dice(self):
        """In the held-out CTs: the Dice score of the label that was cut, and the share of CTs in which its junction is joined."""
        rows = []
        for training, name in ((1, "experiment"), (2, "experiment_repeat")):
            for arm, label in NETWORKS[1:]:
                for vessel, part, junction in ((VESSELS[0], "inferior_vena_cava", MA.LEFT), (VESSELS[3], "aorta", "aorta to iliac_artery_left")):
                    where = {"group": "held-out CTs", "arm": arm}
                    a, b = self.one(name, **where, junction=part, quantity="Dice"), self.one(name, **where, junction=junction, quantity="open")
                    rows.append({"network": label, "training": training, "vessel": vessel, "label": part, "dice_n": a.n, "dice_median": a["median"], "dice_q1": a.q1, "dice_q3": a.q3,
                                 "joined": b.n - b.events, "n": b.n, "joined_share": 1 - b.pct / 100, "lo": 1 - b.hi / 100, "hi": 1 - b.lo / 100})
        return pd.DataFrame(rows)

    def panel_6e(self):
        d = self.panel("6d")
        return d[d.narrowing_pct.notna()].reset_index(drop=True)

    def panel_6d(self):
        rows = []
        for training, key in ((1, "experiment"), (2, "experiment_repeat")):
            for r in lines(self.at[key]):
                if r["cohort"] == "released" or r["arm"] not in dict(NETWORKS) or (training == 2 and r["arm"] == "total"):
                    continue
                for vessel, k in (("Left iliac vein", "left_vein"), ("Left common iliac artery", "left_artery")):
                    v = r[k]
                    rows.append({"label_absent": v["state"] in ("absent", "nonmeasurable"), "network": dict(NETWORKS)[r["arm"]], "training": training if r["arm"] != "total" else 0, "vessel": vessel, "cohort": r["cohort"], "case": r["case"], "no_path": v["state"] == "no path", "narrowing_pct": v.get("narrowing_pct")})
        d = pd.DataFrame(rows)
        d["narrowing_pct"] = d.narrowing_pct.astype(float)
        d["outcome"] = outcome(d)
        return d[["network", "training", "vessel", *KEY, "outcome", "no_path", "narrowing_pct"]]

    # Figure 7
    def panel_7c(self):
        return SD.figure_5c(self.m)

    def panel_7d(self):
        return SD.figure_5d(self.m)

    def panel_7f(self):
        return SD.figure_4b(self.table("sampling"))

    def panel_7g(self):
        """Gaps that are joined when every plane is taken at 5 mm: the share of the 16 starts that joins them, and what the length of the gap lets expect."""
        d = self.table("paired_offsets_points")
        return d[d.target_mm.eq(5)].rename(columns={"length": "gap_length_mm", "seen": "joined_pct", "expected": "expected_pct"})[[*KEY, "gap_length_mm", "joined_pct", "expected_pct"]].reset_index(drop=True)

    def panel_7h(self):
        groups = dict(AN.GROUPS)
        return pd.concat([self.m.loc[groups[k](self.m) & self.m.native_narrowing_pct.notna(), KEY + ["native_narrowing_pct"]].rename(columns={"native_narrowing_pct": "narrowing_pct"}).assign(connection=name) for k, name in KINDS], ignore_index=True)[["connection", *KEY, "narrowing_pct"]]


def check(data):
    """Every number that is drawn from single examinations must equal the result table that the text cites."""
    done = []

    def same(what, got, want, digits=6):
        if round(float(got), digits) != round(float(want), digits):
            raise ValueError(f"{what}: the figure has {got}, the table {want}")
        done.append(what)
    f = data.panel("2f")
    for grid, d in f.groupby("grid"):
        r = data.one("gap_sizes", grid=grid, subset="All", column="bridging_gap_mm")
        same(f"2f {grid} n", len(d), r.n)
        same(f"2f {grid} median", d.gap_mm.median(), r["median"], 4)
    d = data.panel("2g")
    for grid in ("inference", "native"):
        q = d[d.vessel.eq(VESSELS[0]) & d.grid.eq(grid)].set_index("joined_by").examinations
        same(f"2g {grid} disconnected", q["disconnected"], data.m[f"{grid}_class26"].eq("disconnected").sum())
        same(f"2g {grid} not joined by faces", q.sum() - q[CONTACTS[0]], data.m[f"{grid}_class6"].eq("disconnected").sum())
    for (grid, vessel), part in data.panel("2h").groupby(["grid", "vessel"]):
        where = {"topic": "passage", "group": f"{grid}, {'vein' if vessel == VESSELS[0] else 'artery'}"}
        same(f"2h {grid} {vessel} median", part.ball_mm.median(), data.one("review", **where, quantity="largest ball, mm")["median"], 4)
        r = data.one("review", **where, quantity="a ball of 5 mm passes")
        same(f"2h {grid} {vessel} passes", part.ball_mm.ge(5).sum(), r.events)
        same(f"2h {grid} {vessel} n", len(part), r.n)
    d = data.panel("3g")
    r = data.table("corridor_ct")
    r = r[r.grid.eq("native") & r.content.eq("vein-like")].set_index("site")
    same("3g gaps", d.place.eq("In the gap").sum(), r.loc["gap", "n"])
    same("3g beside", d.place.ne("In the gap").sum(), r.loc["10 mm beside the gap (negative control)", "n"])
    c = data.panel("4c")
    p = data.table("paired_profile")
    p = p[p.group.eq("midpoint threshold") & p.quantity.eq("mask minus CT, mm, median")].set_index(["vessel", "position"])
    for r in c.itertuples():
        same(f"4c {r.vessel} {r.position_mm} median", r.median_difference_mm, p.loc[(r.vessel, r.position_mm), "value"], 4)
        same(f"4c {r.vessel} {r.position_mm} pairs", r.n, p.loc[(r.vessel, r.position_mm), "n"])
    for vessel, x in (("vein", 0), ("artery", 0), ("vein", -20)):
        k = data.table("profile")
        k = k[k.source.eq("cohorts") & k.vessel.eq(vessel) & k.group.eq("all") & k.position_mm.eq(x)]
        r = c[c.vessel.eq(vessel) & c.position_mm.eq(x)].iloc[0]
        if r.n > k[k.width.isin(["mask, front to back", "CT, front to back"])].n.min():
            raise ValueError("more pairs than measured vessels")
        done.append(f"4c {vessel} {x} n")
    c = data.panel("4d")
    for vessel, d in c.groupby("vessel"):
        where = {"vessel": "left iliac artery" if vessel == VESSELS[3] else vessel.lower(), "grid": "native", "group": "All"}
        a, b = ((data.one("other_confluences", vessel="left_brachiocephalic_vein", source="native", quantity=q) if vessel == VESSELS[2] else data.one("controls", **where, quantity=q)) for q in ("no path", "narrowing_pct"))
        same(f"4d {vessel} no path", d.no_path.sum(), a.events)
        same(f"4d {vessel} n", len(d), a.n)
        same(f"4d {vessel} measured", d.narrowing_pct.notna().sum(), b.n)
        same(f"4d {vessel} median", d.narrowing_pct.median(), b["median"], 4)
    d = data.panel("4e")
    for state, part in (("severe on the CT where severe on the mask", d[d.mask_narrowing_pct > 50]), ("severe on the CT where not severe on the mask", d[d.mask_narrowing_pct <= 50])):
        for name, column in (("strict", "ct_narrowing_pct"), ("midpoint", "ct_narrowing_midpoint_pct")):
            r = data.one("review", topic="discrimination", group=f"{name} threshold", quantity=state)
            same(f"4e {name} {state}", (part[column] > 50).sum(), r.events)
            same(f"4e {name} {state} n", len(part), r.n)
    d, g = data.panel("4e"), data.panel("4g")
    for source, column in (("mask", "mask_narrowing_pct"), ("CT, strict threshold", "ct_narrowing_pct"), ("CT, midpoint threshold", "ct_narrowing_midpoint_pct")):
        r = g[g.vessel.eq(VESSELS[0]) & g.source.eq(source) & g.narrowing_pct.eq(50)].iloc[0]
        same(f"4g {source} at 50%", r.share_pct, 100 * (d[column] > 50).mean(), 4)
    for place in PLACES:
        same(f"4f {place} bias", data.panel("4f").groupby("place").difference_mm.mean()[place], data.limits_4f(place)["bias"][0], 4)
    d = data.panel("5d_changes")
    q = d[d.vessel.eq(VESSELS[0])].set_index(["annotation", "prediction"]).cts
    w = data.states_5d().pivot(index="case", columns="labels", values="state").dropna()
    for a in WIDTHS:
        for b in WIDTHS:
            same(f"5d {a} to {b}", q.get((a, b), 0), (w.annotation.eq(a) & w.prediction.eq(b)).sum())
    near, far = data.distances_5f()
    for name, v, quantity in (("same CT", near, "same CT"), ("another CT", far, "annotation of another CT")):
        r = data.one("paired_origin", junction="left iliac vein", group="gap in both", quantity=f"difference in height of the two gaps, measured from the end of the aorta, mm: {quantity}")
        if name == "same CT":
            same("5f same CT", np.median(v), r.value, 3)
        elif not r.lo <= np.median(v) <= r.hi:
            raise ValueError("5f: the distances to other CTs do not agree with the table")
    d = data.panel("5g")
    for key in ("background", "vein"):
        r = data.one("scores", group="disconnected", quantity=f"mean {key} score in the gap, percent")
        same(f"5g {key} median", 100 * d[f"{key}_score"].median(), r["median"], 3)
        same("5g n", len(d), r.n)
    whole, counted = data.panel("6d"), {CHANGES["disconnected"]: OUTCOMES[1:2], CHANGES["without a usable measurement"]: OUTCOMES[:4]}
    for r in data.panel("6c_changes").itertuples():
        a, b = (100 * whole[whole.network.eq(k) & whole.training.eq(r.training) & whole.vessel.eq(r.vessel)].outcome.isin(counted[r.outcome]).mean() for k in (r.network, "Joined labels"))
        same(f"6c {r.outcome} {r.network} {r.training} {r.vessel}", r.change_points, a - b, 4)
    d = data.panel("6g")
    where = data.table("same_vessels")
    for r in where[where.width.eq("front to back")].itertuples():
        q = d[d.vessel.eq({"left_vein": VESSELS[0], "left_artery": VESSELS[3]}[r.vessel]) & d.source.eq(dict(NETWORKS).get(r.source, r.source)) & d.training.eq(r.training)]
        same(f"6g {r.vessel} {r.source} {r.training} no path", q.no_path.sum(), r.no_path)
        if r.measured:
            same(f"6g {r.vessel} {r.source} {r.training} median", q.narrowing_pct.median(), r.median, 4)
    d = data.panel("5d")
    for source, part in d.groupby("labels"):
        for name, rule in MA.WIDTHS:
            r = data.one("label_ends", junction="left iliac vein", group="all", source=source, quantity=name)
            same(f"5d {source} {name}", rule(part.width_pct).sum(), r.events)
            same(f"5d {source} n", len(part), r.n)
    d = data.panel("5e")
    for source in ("annotation", "prediction"):
        r = data.one("label_ends", junction="left iliac vein", group="joined in both", source=source, quantity="width at the boundary")
        same(f"5e {source} n", len(d), r.n)
        same(f"5e {source} median", d[f"{source}_width_pct"].median(), r["median"], 4)
    d = data.panel("6d")
    arms = {label: arm for arm, label in NETWORKS}
    for (network, training, vessel), whole in d.groupby(["network", "training", "vessel"]):
        part = whole[whole.outcome.ne(OUTCOMES[0])]
        name = "experiment_diameters_repeat" if training == 2 else "experiment_diameters"
        where = {"group": "examinations of the cohorts", "vessel": "left_vein" if vessel == VESSELS[0] else "left_artery", "arm": arms[network]}
        r = data.one(name, **where, quantity="no path")
        same(f"6d {network} {training} {vessel} no path", part.no_path.sum(), r.events)
        same(f"6d {network} {training} {vessel} n", len(part), r.n)
        r = data.one(name, **where, quantity="no path or narrowing above 50%")
        same(f"6d {network} {training} {vessel} failures", whole.outcome.isin([OUTCOMES[1], OUTCOMES[3]]).sum(), r.events)
        if part.narrowing_pct.notna().sum() >= 10:
            r = data.one(name, **where, quantity="narrowing, %")
            same(f"6d {network} {training} {vessel} median", part.narrowing_pct.median(), r["median"], 4)
    d = data.panel("7h")
    for key, name in KINDS:
        r = data.one("failure_groups", group=key, quantity="native_narrowing_pct")
        same(f"7h {name} n", (d.connection == name).sum(), r.n)
        same(f"7h {name} median", d[d.connection == name].narrowing_pct.median(), r["median"], 4)
    d = data.panel("7f")
    for interval, name in (("2.5", "2.5"), ("3", "3.0"), ("5", "5.0")):
        t = data.table("decimation")
        t = t[t.bound.eq("lower") & t.interval_mm.isin([interval, name])]
        same(f"7f {interval}", d[d["Slice interval, mm"].eq(interval) & d.Neighbors.str.contains("26")]["Disconnected, %"].iloc[0], t.pct.iloc[0], 4)
    return done
