#!/usr/bin/env python3
"""What the training experiment says about the share of cut labels, about the CT, and about contrast.

    python experiment_further.py fronts --examinations EX --lumen LUMEN.jsonl --predictions A.predictions.tar [more] --training 1 --out FRONTS.jsonl [--workers 3]
    python experiment_further.py tables --examinations EX --lumen LUMEN.jsonl --cuts cuts.jsonl --results experiment.csv experiment_repeat.csv
                                        --diameters TRAINING1.jsonl TRAINING2.jsonl --fronts FRONTS.jsonl [more] --out DIR

`fronts` measures the front-to-back width of the vein and of the artery on the labels of each network, along the path on those labels
and with the code that measures it on the CT (ct_lumen.py). It takes the examinations in which that code found the vessel on the CT.
`tables` writes:

training_shares.csv   five junctions in four networks and two trainings: the share of the training labels with a gap, and the share of the
                      predictions with a gap, in the held-out CTs and in the examinations of the cohorts
same_vessels.csv      the vessels that were measured on the CT and were segmented by the networks: the narrowing on the CT and on every mask
gap_and_veins.csv     the attenuation in the gaps of Fig. 3g beside that of the two veins at their ends
gap_contrast.csv      gaps by the difference in attenuation between vein and muscle, for TotalSegmentator by length, and for the networks
                      by adequate opacification
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import pathlib
import sys
import tarfile
import traceback

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ct_lumen as CL  # noqa: E402
import label_experiment as LE  # noqa: E402
import mechanism_analyses as MA  # noqa: E402

AN, RS, KEY, EM2 = MA.AN, MA.RS, MA.KEY, CL.EM2
JUNCTIONS = (MA.LEFT, "inferior_vena_cava to iliac_vena_right", "aorta to iliac_artery_left", "aorta to iliac_artery_right", "esophagus to stomach")
SOURCE = {"intact": "released", "vein": "vein", "others": "others", "half": "half"}          # the labels that each network learned from, in the log of the cuts
VESSELS = {"left_vein": "vein", "left_artery": "artery"}
CONTRAST = (("below muscle", -np.inf, 0), ("0 to below 20 HU above", 0, 20), ("20 to below 40 HU above", 20, 40), ("40 to below 60 HU above", 40, 60), ("60 HU or more above", 60, np.inf))
LENGTHS = (("any gap", 0, np.inf), ("gap up to 10 mm", 0, 10), ("gap above 10 to 20 mm", 10, 20), ("gap above 20 mm", 20, np.inf))


def lines(patterns):
    files = [f for p in patterns for f in sorted(glob.glob(str(p)))]
    if not files:
        raise FileNotFoundError(patterns)
    return [json.loads(line) for f in files for line in open(f)]


# --- the width of the vessel from front to back on the labels of a network ------------------
def front(volume, affine, names):
    """Path, labels along it, and the front-to-back width of one vessel (trunk, branch, other branch) on the inference grid."""
    affine = LE._shared("second_reference").square(affine)
    codes, spacing = [LE.INDEX[n] for n in names], EM2.GC.spacing_from_affine(affine)
    if not (volume == codes[0]).any() or not (volume == codes[1]).any():
        return {"state": "nonmeasurable"}
    box = EM2.bbox(np.isin(volume, codes), spacing, 25.0)
    vol, aff = volume[box], EM2.crop_affine(affine, box)
    masks = tuple(vol == c for c in codes)
    union, renamed = masks[0] | masks[1] | masks[2], dict(zip(EM2.VEINS, codes))
    _, path = EM2.centerline(union, *EM2.GC.dominant_components(masks[0], masks[1]), vol, renamed, aff, spacing)
    if path is None:
        return {"state": "no path"}
    kept, inside, across = EM2.diameter_profile(path, union, vol, renamed, aff), union.astype(np.float32), []
    for plane, direction in CL.planes(np.asarray(kept["xyz"], float)):
        w = CL.widths(CL.ndi.map_coordinates(inside, EM2.index_of(plane.reshape(-1, 3), aff).T, order=1, mode="constant", cval=0.0).reshape(plane.shape[:2]) >= 0.5, direction)
        across.append(None if w is None or w[3] is None else round(w[3], 2))
    return {"state": "measured", "s_mm": kept["s_mm"], "label": kept["label"], "mask_front_mm": across}


def narrowing(record):
    """The front-to-back narrowing of a mask in percent, by the rule of the comparison with the CT; None if it cannot be measured."""
    if record["state"] != "measured":
        return None
    return CL.compare({**record, "ct_front_mm": [None] * len(record["s_mm"])}, "front").get("mask_narrowing_pct")


def task(item):
    (cohort, case, arm), data, training = item
    record = {"cohort": cohort, "case": case, "arm": arm, "training": training}
    try:
        with np.load(io.BytesIO(data)) as content:
            volume, affine = content["volume"], content["affine"]
        for vessel, names in LE.VESSELS.items():
            q = front(volume, affine, names)
            record[vessel] = {"state": q["state"], "narrowing_pct": narrowing(q)}
        record["status"] = "ok"
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def on_the_ct(m, records):
    """The front-to-back narrowing on the CT and on the mask of TotalSegmentator, one row per vessel: only those with both."""
    by_case, rows = {(r["cohort"], r["case"]): r for r in records}, []
    for vessel, key in VESSELS.items():
        for c in m[m.vein_core_hu >= AN.ADEQUATE_HU].itertuples():
            q = by_case[c.cohort, c.case][key]
            if q["state"] != "measured" or (key == "vein" and c.native_disc):
                continue
            strict, middle = (CL.compare(q, "front", k) for k in ("strict", "ct"))
            rows.append({"cohort": c.cohort, "case": c.case, "participant": c.participant, "vessel": vessel, "strict": strict.get("ct_narrowing_pct"), "midpoint": middle.get("ct_narrowing_pct"), "total": strict.get("mask_narrowing_pct")})
    return pd.DataFrame(rows).dropna(subset=["strict", "midpoint", "total"]).reset_index(drop=True)


def fronts(args):
    from concurrent.futures import ProcessPoolExecutor
    wanted = set(zip(*(d := on_the_ct(AN.load(args.examinations)[1], lines([args.lumen])))[KEY].T.to_numpy()))
    print(len(d), "vessels on the CT in", len(wanted), "examinations")

    def items():
        for path in args.predictions:
            with tarfile.open(path) as tar:
                for member in tar:
                    cohort, case, arm = member.name[:-4].split("/")
                    if (cohort, case) in wanted:
                        yield (cohort, case, arm), tar.extractfile(member).read(), args.training
    n = failed = 0
    with open(args.out + ".partial", "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(task, items()):
            n, failed = n + 1, failed + (record["status"] != "ok")
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {n} predictions, {failed} failed")
    return 0 if not failed else 1


# --- the three tables -----------------------------------------------------------------------
def label_shares(cuts):
    """How many training CTs of each network have labels with a gap at each junction, of those that hold both labels: (junction, network) -> (events, n)."""
    train, out = [r for r in cuts if r["role"] == "training"], {}
    for arm, key in SOURCE.items():
        for name in JUNCTIONS:
            state = [r[key]["class26"] == "disconnected" if name == MA.LEFT else not r[key][name]["linked"] for r in train if r[key][name].get("linked") is not None]
            out[name, arm] = int(sum(state)), len(state)
    return out


def shares(cuts, results):
    """`results` holds the table of each training (mechanism_analyses.experiment)."""
    labels, rows = label_shares(cuts), []
    for training, table in enumerate(results, 1):
        d = table[table.quantity.eq("open") & table.arm.isin(SOURCE) & table.junction.isin(JUNCTIONS)]
        for r in d.itertuples():
            events, n = labels[r.junction, r.arm]
            rows.append({"group": r.group, "quantity": "open", "training": training, "junction": r.junction, "arm": r.arm, "labels_events": events, "labels_n": n, "labels_pct": 100 * events / n,
                         **{k: getattr(r, k) for k in ("events", "n", "pct", "lo", "hi")}})
    d = pd.DataFrame(rows)
    if len(d) != len(results) * 2 * len(SOURCE) * len(JUNCTIONS):
        raise ValueError(f"{len(d)} results, not one per junction, network, training, and group of CTs")
    for group, part in d.groupby("group", sort=False):
        for share, same in part.groupby(part.labels_pct.round(6)):
            rows.append({"group": group, "quantity": "open, all results with this share of the labels", "labels_pct": share, "results": len(same), "pct": same.pct.mean(), "lowest": same.pct.min(), "highest": same.pct.max()})
        rows.append({"group": group, "quantity": "rank correlation of the two shares", "results": len(part), "rho": float(sps.spearmanr(part.labels_pct, part.pct).statistic)})
    return pd.DataFrame(rows)


def same_vessels(truth, diameters, front_records):
    """Every mask against the CT in the same vessels. `diameters` holds the records of each training (area-equivalent), `front_records` those of `fronts`."""
    bad = [r for r in [*front_records, *(r for part in diameters for r in part)] if r["status"] != "ok"]
    if bad:
        raise ValueError(f"{len(bad)} predictions failed")
    seen = {(r["cohort"], r["case"], r["arm"], r["training"]): r for r in front_records}
    area = {(r["cohort"], r["case"], r["arm"], 0 if r["arm"] == "total" else k): r for k, part in enumerate(diameters, 1) for r in part}
    trainings, rows, points = range(1, len(diameters) + 1), [], []
    for vessel, d in truth.groupby("vessel", sort=False):
        d = d[[(c, k, "intact", 1) in seen for c, k in zip(d.cohort, d.case)]].reset_index(drop=True)
        base = d[KEY + ["participant"]]

        def add(source, training, width, state, value):
            value = pd.Series(value, dtype=float)
            none = np.array([s == "no path" for s in state])
            known = base.assign(value=value, strict=value - d.strict, midpoint=value - d.midpoint)[value.notna()].reset_index(drop=True)       # noqa: B023
            row = {"vessel": vessel, "source": source, "training": training, "width": width, "n": len(d), "no_path": int(none.sum()), "above_50": int((value > 50).sum()), "neither": int((~none & value.isna()).sum())}       # noqa: B023
            r = RS.median(known, "value")
            row |= {"measured": len(known), **{k: r.get(k, np.nan) for k in ("median", "q1", "q3", "lo", "hi")}}
            for threshold in ("strict", "midpoint") if not source.startswith("CT") else ():
                r = RS.paired_median(known, threshold) if len(known) >= 10 else {}
                row |= {f"minus_{threshold}": r.get("median", np.nan), f"minus_{threshold}_lo": r.get("lo", np.nan), f"minus_{threshold}_hi": r.get("hi", np.nan)}
            rows.append(row)
            if width == "front to back":
                points.extend({"vessel": vessel, "cohort": c, "case": k, "source": source, "training": training, "no_path": bool(s), "narrowing_pct": v} for c, k, s, v in zip(d.cohort, d.case, none, value))      # noqa: B023
        there = ["measured"] * len(d)
        for source, column in (("CT, strict threshold", "strict"), ("CT, midpoint threshold", "midpoint"), ("total", "total")):
            add(source, 0, "front to back", there, d[column])
        for arm in ("total", *SOURCE):
            for training in (0,) if arm == "total" else trainings:
                q = [area[c, k, arm, training][vessel] for c, k in zip(d.cohort, d.case)]
                add(arm, training, "equal area", [x["state"] for x in q], [x.get("narrowing_pct") for x in q])
                if arm != "total":
                    q = [seen[c, k, arm, training][vessel] for c, k in zip(d.cohort, d.case)]
                    add(arm, training, "front to back", [x["state"] for x in q], [x["narrowing_pct"] for x in q])
    return pd.DataFrame(rows), pd.DataFrame(points)


def contrast(m, diameters):
    rows = []
    above = m.vein_core_hu - m.muscle_hu
    for name, low, high in CONTRAST:
        part = m[(above >= low) & (above < high)].reset_index(drop=True)
        for grid in AN.GRIDS:
            gap = part[f"{grid}_bridging_gap_mm"]
            rows += [{"source": "TotalSegmentator", "grid": grid, "group": name, "quantity": text, **RS.rate(part, (gap > a) & (gap <= b))} for text, a, b in LENGTHS]
    about = m.set_index(KEY)
    for training, records in enumerate(diameters, 1):
        for arm in SOURCE:
            d = pd.DataFrame([{**{k: r[k] for k in KEY}, "open": r["left_vein"]["state"] == "no path"} for r in records if r["arm"] == arm and r["cohort"] != "released" and r["left_vein"]["state"] in ("path", "no path")])
            d = d.join(about[["participant", "adequate"]], on=KEY).dropna(subset=["adequate"])          # without a left iliac label of TotalSegmentator, the attenuation is not known
            good = d.adequate.astype(bool)
            for name, part in (("adequately opacified", d[good]), ("not adequately opacified", d[~good])):
                part = part.reset_index(drop=True)
                rows.append({"source": arm, "training": training, "grid": "inference", "group": name, "quantity": "any gap", **RS.rate(part, part.open)})
    return pd.DataFrame(rows)


def gap_and_veins(m):
    """Attenuation in the gaps that could be judged (Fig. 3g), beside that of the two veins at their ends. The scale of the figure ends at the darker one."""
    d = m[m.distinct.astype(bool) & m.native_disc.astype(bool) & m.native_corridor_hu.notna()]
    veins = d[["ivc_core_hu", "lciv_core_hu"]]
    values = {"gap, HU": d.native_corridor_hu, "darker vein, HU": veins.min(axis=1), "brighter vein, HU": veins.max(axis=1),
              "gap minus the darker vein, HU": d.native_corridor_hu - veins.min(axis=1), "gap minus the brighter vein, HU": d.native_corridor_hu - veins.max(axis=1)}
    return pd.DataFrame([{"quantity": k, "n": int(v.notna().sum()), "median": v.median(), "q1": v.quantile(0.25), "q3": v.quantile(0.75)} for k, v in values.items()])


def tables(args):
    m, out = AN.load(args.examinations)[1], pathlib.Path(args.out)
    diameters = [lines([p]) for p in args.diameters]
    found = {"training_shares": shares(lines([args.cuts]), [pd.read_csv(p) for p in args.results]), "gap_contrast": contrast(m, diameters), "gap_and_veins": gap_and_veins(m)}
    found["same_vessels"], found["same_vessels_points"] = same_vessels(on_the_ct(m, lines([args.lumen])), diameters, lines(args.fronts))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in found.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
        print("wrote", name, len(table))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("fronts", "tables"))
    for name in ("examinations", "lumen", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("predictions", "results", "diameters", "fronts"):
        parser.add_argument(f"--{name}", nargs="+")
    parser.add_argument("--cuts")
    parser.add_argument("--training", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    return {"fronts": fronts, "tables": tables}[args.what](args)


if __name__ == "__main__":
    raise SystemExit(main())
