"""Tests of the tables on the origin of the gaps, with synthetic records only."""
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mechanism_analyses", HERE / "mechanism_analyses.py")
MA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MA)


def pick(table, **which):
    for k, v in which.items():
        table = table[table[k] == v]
    assert len(table) == 1
    return table.iloc[0]


def joint(linked, gap=5.0, n=500, end=100.0, between=1.0):
    return {"n": [n, n], "linked": linked, **({} if linked else {"gap_mm": gap, "end_mm": end, "between": between})}


JUNCTIONS = ("heart to aorta", "stomach to duodenum", "brain to spinal_cord", "small_bowel to colon", "inferior_vena_cava to iliac_vena_right",
             "aorta to iliac_artery_left", "aorta to iliac_artery_right", "iliac_artery_left to iliac_artery_right")


def structure_records(shares, n, cohort):
    return [{"cohort": cohort, "case": f"c{i}", "status": "ok", "junctions": {k: joint(i >= round(s * n)) for k, s in shares.items()}} for i in range(n)]


def test_open_shares_and_their_rank_correlation():
    shares = dict(zip(JUNCTIONS, [k / 10 for k in range(8)]))
    table = MA.structures(structure_records(shares, 100, "released"), structure_records({k: v / 2 for k, v in shares.items()}, 200, "AMOS"), {})
    row = pick(table, junction=JUNCTIONS[4], source="annotations")
    assert (row.events, row.n, row.pct, row.median_gap_mm) == (40, 100, 40, 5)
    assert pick(table, junction=JUNCTIONS[4], source="predictions").pct == 20
    whole = pick(table, junction="all junctions")
    assert whole.rho == pytest.approx(1) and whole.n == 8 and whole.groups == 5 and whole.mean_difference == pytest.approx(17.5)
    middle = pick(table, junction="median junction", source="annotations")
    assert (middle.pct, middle.lowest, middle.highest, middle.below_10) == (35, 0, 70, 1)


def test_junctions_of_one_part_of_the_body_are_drawn_together():
    """Two tight clusters, inside which nothing is related: single junctions pretend to be independent, whole parts do not."""
    rng = np.random.default_rng(3)
    a = np.concatenate([rng.normal(0, 1, 10), rng.normal(50, 1, 10)])
    b = np.concatenate([rng.normal(0, 1, 10), rng.normal(50, 1, 10)])
    alone, together = MA.rank_correlation(a, b), MA.rank_correlation(a, b, ["x"] * 10 + ["y"] * 10)
    assert alone["rho"] == together["rho"] and together["groups"] == 2
    assert together["lo"] < 0.3 < alone["lo"]          # half of the draws hold one part only
    with pytest.raises(ValueError):
        MA.region("a4 to b4")


def test_overlap_and_connection_with_the_annotation_of_the_same_ct():
    records = [{"case": f"s{i}", "status": "ok", "annotation": side(False), "inference": side(i % 2 == 0) if i < 90 else {"class26": "nonmeasurable", "junctions": {}},
                "dice": {"inferior_vena_cava": 0.95 if i < 60 else 0.8, "iliac_vena_left": 0.93}} for i in range(100)]
    table = MA.overlap_own(records)
    every = pick(table, group="all")
    high = pick(table, group="Dice of both labels at least 0.9")
    assert (every.events, every.n) == (45, 90) and (high.events, high.n) == (30, 60)
    assert pick(table, group="Dice of a label below 0.9").n == 30 and pick(table, group="disconnected", quantity="Dice, left")["median"] == 0.93


def test_narrowing_of_another_setting_counts_no_path_and_absent_labels_apart():
    def vessel(k):  # noqa: E306
        return {"class26": "nonmeasurable"} if k == 0 else {"class26": "disconnected", "path": False} if k < 4 else {"class26": "direct", "path": True, "narrowing_pct": 80.0 if k < 9 else 10.0}
    records = [{"variant": "v", "cohort": "AMOS", "case": f"a{i}", "status": "ok", "vein": vessel(i % 10), "artery": {"status": "empty label"}} for i in range(40)]
    records[1]["artery"] = {"class26": "direct", "path": True, "narrowing_pct": 5.0}
    table = MA.variant_narrowing(records)
    vein = lambda q: pick(table, vessel="vein", quantity=q)  # noqa: E731
    assert (vein("no path").events, vein("no path").n) == (12, 36) and (vein("narrowing above 50 percent").events, vein("narrowing above 50 percent").n) == (20, 24)
    assert vein("no path or narrowing above 50 percent").events == 32 and pick(table, vessel="artery", quantity="no path").n == 1


def test_another_run_is_compared_with_the_main_run_in_the_same_examinations():
    import pandas as pd
    def vessel(k):  # noqa: E306
        return {"class26": "nonmeasurable"} if k == 0 else {"class26": "disconnected", "path": False} if k < 4 else {"class26": "direct", "path": True, "narrowing_pct": 40.0 if k < 9 else 60.0, "reference_d_mm": 15.0, "minimum_d_mm": 9.0 if k < 9 else 6.0, "lowest_to_label_change_mm": 1.0 if k < 7 else 9.0}
    records = [{"variant": "v", "cohort": "AMOS", "case": f"a{i}", "status": "ok", "vein": vessel(i % 10), "artery": {"status": "empty label"}} for i in range(40)]
    # main run: the examinations ending in 9 have no labels, those in 3 and 4 no path, and all others a narrowing of 90%
    main = pd.DataFrame([{"cohort": "AMOS", "case": f"a{i}", "present": i % 10 != 9, "path": i % 10 not in (3, 4), "narrowing": float("nan") if i % 10 in (3, 4, 9) else 90.0, "distal": 15.0, "smallest": 1.5} for i in range(40)])
    table = MA.variant_narrowing(records, main=main.sample(frac=1, random_state=1))
    vein = lambda q: pick(table, vessel="vein", quantity=q)  # noqa: E731
    assert (vein("no path or narrowing above 50 percent, main run").events, vein("no path or narrowing above 50 percent, main run").n) == (32, 32)
    failed = vein("no path or narrowing above 50 percent, this run minus main run")
    assert (failed.before, failed.after, failed.gained, failed.lost) == (100, 37.5, 0, 20)      # 1 to 3 have no path, 4 to 8 a narrowing of 40%
    assert vein("narrowing, both with a result, main run").n == 16 and vein("narrowing, both with a result, main run")["median"] == 90
    assert [vein(f"{name} diameter (mm), both with a result, {run} run")["median"] for name in ("smallest", "distal") for run in ("main", "this")] == [1.5, 9, 15, 15]
    assert vein("narrowing, this run minus main run")["median"] == -50 and vein("narrowing, this run minus main run").p < 0.001
    assert vein("narrowing above 50 percent, both with a result, this run minus main run").lost == 16
    assert (vein("narrowest point within 3 mm of a label boundary").events, vein("narrowest point within 3 mm of a label boundary").n) == (12, 24)
    assert "main" not in " ".join(MA.variant_narrowing(records).quantity)


def test_what_is_not_judged_and_the_class_of_the_left_iliac_vein():
    record = {"cohort": "AMOS", "case": "x", "junctions": {MA.LEFT: joint(False), "a to b": joint(False, end=3.0), "c to d": joint(True, n=99)}}
    assert MA.judged(record, MA.LEFT, {("AMOS", "x"): "right_iliac_mediated"})[0] is False
    assert MA.judged(record, MA.LEFT, {("AMOS", "x"): "disconnected"})[:2] == (True, 5.0)
    assert MA.judged(record, "a to b", {})[0] is None and MA.judged(record, "c to d", {})[0] is None


def side(open_, gap=6.0):
    j = {"linked": not open_, "gap_mm": gap, "second_touches_border": False}
    return {"class26": "disconnected" if open_ else "direct", "bridging_gap_mm": gap, "junctions": {k: dict(j) for k in MA.ILIAC if k != "ivc_lciv"}}


def test_the_prediction_follows_its_annotation():
    records, split = [], {}
    for i in range(200):
        annotation = i % 2 == 0
        predicted = annotation if i % 10 else not annotation
        records.append({"case": f"s{i}", "status": "ok", "annotation": side(annotation, 3 + i % 7), "inference": side(predicted, 3 + i % 7)})
        split[f"s{i}"] = "test" if i < 40 else "train"
    table = MA.inheritance(records, split)
    get = lambda q, g="all": pick(table, junction="IVC to left iliac vein", group=g, quantity=q)  # noqa: E731
    assert (get("annotation open").events, get("prediction open where the annotation is open").events, get("prediction open where the annotation is joined").events) == (100, 80, 0)
    assert get("difference between the two").difference == pytest.approx(80) and get("difference between the two").p < 1e-6
    assert get("rank correlation of the gap sizes").rho == pytest.approx(1) and get("annotation open", "test part").n == 40


def test_a_label_that_reaches_the_edge_is_not_judged():
    s = side(True)
    s["junctions"]["ivc_rciv"]["second_touches_border"] = True
    assert MA.is_open(s, "ivc_rciv") is None and MA.is_open(s, "ivc_lciv") is True
    assert MA.is_open({"class26": "nonmeasurable"}, "ivc_lciv") is None


def test_the_experiment_counts_each_arm_against_the_intact_one():
    def arm(open_vein, open_artery):
        out = {MA.LEFT: joint(not open_vein), "aorta to iliac_artery_left": joint(not open_artery), "class26": "disconnected" if open_vein else "direct",
               "dice": {"aorta": 0.9}}
        return out
    records = [{"cohort": "released", "case": f"s{i}", "participant": f"s{i}", "status": "ok", "intact": arm(i < 4, i < 2), "vein": arm(i < 38, i < 2),
                "others": arm(i < 4, i < 30), "half": arm(i < 20, i < 15)} for i in range(40)]
    table = MA.experiment(records)
    vein = pick(table, junction=MA.LEFT, arm="vein", quantity="open, minus intact")
    assert (vein.gained, vein.lost, vein.pct) == (34, 0, 85) and vein.p < 1e-6
    assert pick(table, junction=MA.LEFT, arm="others", quantity="open, minus intact").pct == 0
    assert pick(table, junction="aorta to iliac_artery_left", arm="others", quantity="open").pct == 75
    assert pick(table, junction="aorta", arm="half", quantity="Dice")["median"] == pytest.approx(0.9)
    assert "TotalSegmentator" not in set(table.arm)
    cohort = [{**r, "cohort": "AMOS"} for r in records]
    known = pd.DataFrame({"cohort": "AMOS", "case": [f"s{i}" for i in range(39)], "inference_class26": ["disconnected"] * 26 + ["direct"] * 13})
    own = pick(MA.experiment(cohort, known), arm="TotalSegmentator", quantity="open")
    assert (own.events, own.n) == (26, 39)          # the case that is missing from the table of examinations is left out


def test_flare_reports_only_what_its_short_scans_allow():
    def side(cls, size=None, narrowing=None):
        return {"class26": cls, "path": size is not None, "minimum_d_mm": size, "narrowing_pct": narrowing}
    pairs = [(side("direct", 4.0), side("direct", 7.0))] * 3 + [(side("direct", 5.0, 60.0), side("direct", 5.5, 55.0))] + [(side("direct", 3.0), side("disconnected"))] * 2 \
        + [(side("disconnected"), side("direct", 9.0)), (side("direct", 2.0), side("nonmeasurable")), (side("nonmeasurable"), side("nonmeasurable"))]
    records = [{"cohort": "FLARE22", "case": f"f{k}", "status": "ok", "predicted": p, "reference": r, "reference_ends_lower_mm": 0.0 if k else -5.0} for k, (p, r) in enumerate(pairs)]
    table = MA.flare(records)
    count = lambda q: int(pick(table, quantity=q, source="count").events)  # noqa: E731
    assert [count(q) for q in ("vena cava and left iliac vein predicted", "connectivity measurable with both vena cava labels", "smallest diameter measurable with both",
                               "narrowing measurable with both")] == [8, 7, 4, 1]
    assert [int(pick(table, quantity="disconnected", source=s).events) for s in ("predicted", "reference")] == [1, 2]
    change = pick(table, quantity="disconnected, reference minus predicted")
    assert (change.gained, change.lost) == (2, 1)
    assert pick(table, quantity="smallest diameter at the junction, mm", source="reference")["median"] == 7.0
    assert pick(table, quantity="change of the smallest diameter, mm")["median"] == 3.0


def test_the_repeat_of_the_experiment_must_cover_the_same_examinations(tmp_path):
    def arm(open_vein):
        return {MA.LEFT: joint(not open_vein), "class26": "disconnected" if open_vein else "direct", "dice": {"aorta": 0.9}}
    def run(folder, cut, cases):  # noqa: E306
        (tmp_path / folder).mkdir()
        with open(tmp_path / folder / "a.jsonl", "w") as f:
            for k in cases:
                f.write(json.dumps({"cohort": "released" if k < 5 else "AMOS", "case": f"s{k}", "participant": f"s{k}", "status": "ok", "intact": arm(k % 7 == 0),
                                    "vein": arm(k < cut), "others": arm(k % 7 == 0), "half": arm(k % 2 == 0)}) + "\n")
        return str(tmp_path / folder)
    first, second, other = run("first", 40, range(45)), run("second", 30, range(45)), run("other", 30, range(1, 46))
    (tmp_path / "cases.json").write_text(json.dumps({"held_out": sorted(f"s{k}" for k in range(5)), "train": ["t1", "t2"], "half_vein": ["t1"]}))
    (tmp_path / "cuts.jsonl").write_text(json.dumps({"role": "training", "released": {"esophagus to stomach": {"linked": False}}}) + "\n")
    call = ["--experiment", first, "--cases", str(tmp_path / "cases.json"), "--cuts", str(tmp_path / "cuts.jsonl"), "--epochs", "250", "--out", str(tmp_path)]
    MA.main([*call, "--experiment-repeat", second])
    opened = {name: pick(pd.read_csv(tmp_path / f"{name}.csv"), group="examinations of the cohorts", junction=MA.LEFT, arm="vein", quantity="open").events
              for name in ("experiment", "experiment_repeat")}
    assert opened == {"experiment": 35, "experiment_repeat": 25}
    with pytest.raises(ValueError, match="other CTs"):
        MA.main([*call, "--experiment-repeat", other])


def test_the_lumen_table_counts_a_mask_that_is_narrow_where_the_ct_is_not():
    s = list(range(0, 101))
    label = [1] * 40 + [2] * 61
    def vessel(site):  # noqa: E306
        mask = [float(site) if 38 <= k <= 42 else 12.0 for k in s]
        return {"state": "measured", "s_mm": s, "label": label, "mask_area_mm": mask, "mask_inner_mm": mask, "ct_area_mm": [12.5] * 101, "ct_inner_mm": [11.0] * 101,
                "mask_local_mm": mask, "ct_local_mm": [None if k == int(site) else 11.0 for k in s], "strict_local_mm": [10.0] * 101,
                "mask_front_mm": mask, "ct_front_mm": [12.0] * 101, "strict_front_mm": [10.0] * 101}
    m = pd.DataFrame({"cohort": "AMOS", "case": [f"a{i}" for i in range(30)], "participant": [f"a{i}" for i in range(30)], "vein_core_hu": [150.0] * 20 + [50.0] * 10,
                      "native_class26": ["direct"] * 11 + ["right_iliac_mediated"] * 8 + ["disconnected"] + ["direct"] * 10}).assign(native_disc=lambda x: x.native_class26.eq("disconnected"))
    records = [{"cohort": "AMOS", "case": f"a{i}", "status": "ok", "vein": vessel(4), "artery": vessel(11.9) if i else {"state": "no path"}} for i in range(30)]
    table = MA.lumen(m, records)
    get = lambda v, q: pick(table, vessel=v, width="diameter of equal area", quantity=q)  # noqa: E731
    # one examination is disconnected in the main analysis: it has no result for the vein here either
    assert get("vein", "measured on the mask").n == 19 and get("artery", "measured on the mask").n == 19
    assert pick(table, vessel="vein", width="", quantity="state: no path").events == 1
    assert [get("vein", f"meaningful error of the mask against the CT{k}").n for k in ("", ", directly connected", ", right-iliac-mediated")] == [19, 11, 8]
    assert get("vein", "meaningful error of the mask against the CT").pct == 100
    assert get("vein", "narrowing on the mask")["median"] == pytest.approx(100 * 8 / 12)
    assert get("vein", "narrowing on the CT, same point")["median"] == 0
    # the share of each cohort in the comparison: the narrowest point on the CT is known in all 19 veins of the one cohort here
    assert (get("vein", "examinations of AMOS among those with a narrowest point on the CT").events, get("vein", "examinations of AMOS among those with a narrowest point on the CT").n) == (19, 19)
    assert get("vein", "above 50 percent on the mask, 50 percent or less on the CT").pct == 100
    assert get("vein", "CT minus mask, farther along")["median"] == pytest.approx(0.5)
    local = pick(table, vessel="vein", width="largest circle at the path", quantity="no result on the CT at the narrowest point")
    assert (local.events, local.n) == (0, 19)          # one plane without a lumen: its neighbors within 1 mm give the width


def test_failed_or_repeated_records_stop_the_tables():
    with pytest.raises(ValueError):
        MA.checked([{"case": "a", "status": "failed"}], "x")
    with pytest.raises(ValueError):
        MA.checked([{"case": "a", "status": "ok"}] * 2, "x")
    assert np.isnan(MA.judged({"case": "a", "junctions": {"a to b": {"n": [0, 5]}}}, "a to b", {})[1])


def test_the_diameters_of_the_experiment_count_no_path_and_narrowing_per_network():
    def vessel(kind, narrowing=None):
        return {"state": kind} | ({"narrowing_pct": narrowing, "minimum_d_mm": (100 - narrowing) / 10, "reference_d_mm": 10.0,
                                   "minimum_to_label_change_mm": 3.0 if narrowing > 50 else 3.5} if narrowing is not None else {})
    def line(k, arm, vein, artery=("path", 5.0)):  # noqa: E306
        return {"cohort": "AMOS", "case": f"a{k}", "arm": arm, "status": "ok", "left_vein": vessel(*vein), "left_artery": vessel(*artery)}
    records = []
    for k in range(40):
        records.append(line(k, "intact", ("no path",) if k < 4 else ("path", 60.0) if k < 10 else ("path", 20.0)))
        records.append(line(k, "vein", ("no path",) if k < 30 else ("path", 80.0)))
        records.append(line(k, "others", ("nonmeasurable",) if k == 0 else ("path", 20.0), ("no path",)))
    records += [line(k, "total", ("path", 70.0)) for k in range(39)]           # TotalSegmentator may lack an examination
    table = MA.experiment_diameters(records)
    get = lambda arm, q, v="left_vein": pick(table, group="examinations of the cohorts", vessel=v, arm=arm, quantity=q)  # noqa: E731
    bad = "no path or narrowing above 50%"
    assert (get("intact", "no path").events, get("intact", bad).events, get("intact", bad).n) == (4, 10, 40)
    assert (get("intact", "narrowing above 50%, where measured").events, get("intact", "narrowing above 50%, where measured").n) == (6, 36)
    assert get("vein", bad).pct == 100 and get("vein", "narrowing, %")["median"] == 80 and get("total", bad).n == 39
    change = get("vein", bad + ", minus intact")
    assert (change.gained, change.lost, change.pct) == (30, 0, 75) and change.p < 1e-6
    assert get("vein", "narrowing, minus intact")["median"] == 60 and get("vein", "narrowing, minus intact").n == 10
    small = get("vein", "smallest diameter, minus intact")
    assert small["median"] == -6 and small.n == 10
    near = "narrowest point within 3 mm of a change of label"
    assert get("intact", "smallest diameter, mm")["median"] == 8 and get("vein", "smallest diameter, mm")["median"] == 2 and get("vein", "distal diameter, mm")["median"] == 10
    assert (get("intact", near).events, get("intact", near).n) == (6, 36) and get("vein", near).pct == 100
    assert get("others", "both labels present").events == 39 and get("others", bad + ", minus intact").n == 39
    assert get("others", bad, "left_artery").pct == 100 and get("intact", bad, "left_artery").pct == 0
    with pytest.raises(ValueError, match="did not see every examination"):
        MA.experiment_diameters([r for r in records if (r["case"], r["arm"]) != ("a3", "vein")])
    with pytest.raises(ValueError, match="twice"):
        MA.experiment_diameters(records + records[:1])
    with pytest.raises(ValueError, match="1 failed"):
        MA.experiment_diameters([{**records[0], "status": "failed"}] + records[1:])
    one = pd.DataFrame({"cohort": "AMOS", "case": [f"a{k}" for k in range(40)], "participant": [f"p{k // 2}" for k in range(40)]})
    paired = pick(MA.experiment_diameters(records, one), vessel="left_vein", arm="vein", quantity=bad + ", minus intact")
    assert paired.pct == 75 and paired.p > change.p                             # two examinations of one participant count as one


def _ct(case, annotation_open, prediction_open, repeated, hu=160.0):
    """One record of gap_origin.py with one junction; the gap of the prediction is empty in the annotation or labeled there."""
    def part(is_open):
        out = {"joined": not is_open, "gap_mm": 6.0 * is_open, "voxels": [100, 100], "trunk_z": [100.0, 200.0], "branch_z": [10.0, 95.0], "core_hu": [160.0, 150.0], "core_sd": [5.0, 5.0]}
        if is_open:
            out.update(gap={"n": 10, "vessel": 0, "unlabeled": 10}, gap_xyz=[0.0, 0.0, 97.0], hu={"gap": hu, "beside": [60.0, 60.0, -90.0, None]})
        return out
    q = {"state": "ok", "annotation": part(annotation_open), "prediction": part(prediction_open)}
    if prediction_open and not repeated:
        q["prediction"]["gap"] = {"n": 10, "vessel": 10, "unlabeled": 0}
    return {"case": case, "status": "ok", "muscle_hu": 60.0, "junctions": {"left iliac vein": q}}


def test_the_origin_of_the_gaps_is_read_from_both_label_maps():
    records, meta, rng = [], {}, np.random.default_rng(3)
    for k in range(120):
        annotation = k % 2 == 0
        prediction = rng.random() < (0.8 if annotation else 0.3)
        records.append(_ct(f"s{k:04d}", annotation, prediction, repeated=annotation))
        meta[f"s{k:04d}"] = {"split": "test" if k < 20 else "train", "gender": "fm"[k % 3 == 0], "age": str(40 + k % 37)}
        records[-1]["junctions"]["left iliac vein"]["annotation"]["core_hu"][0] += float(k % 11)
    t = MA.origin(records, meta)
    q = lambda name, group="all": t[(t.quantity == name) & (t.group == group)].iloc[0]  # noqa: E731
    both = sum(r["junctions"]["left iliac vein"]["annotation"]["joined"] is False and r["junctions"]["left iliac vein"]["prediction"]["joined"] is False for r in records)
    repeated = q("gap of the prediction, annotation open: at least half without a label in the annotation")
    assert (repeated.events, repeated.n) == (both, both)
    alone = q("gap of the prediction, annotation joined: at least half vessel in the annotation")
    assert alone.events == alone.n == sum(not r["junctions"]["left iliac vein"]["prediction"]["joined"] for r in records) - both
    vein = q("gap of the annotation is vein-like")
    assert (vein.events, vein.n) == (60, 60) and q("10 mm beside the gap of the annotation is vein-like").events == 0
    assert q("open", "test part").n == 20 and q("distance between the centers of the two gaps, mm")["median"] == 0
    odds = q("odds ratio, gap in the annotation")
    assert odds.or_lo > 1 and odds.n == 120
    assert q("area under the curve, all four").pct >= q("area under the curve, attenuation, sex, and age").pct


def test_the_content_of_a_gap_uses_the_range_of_both_trunks():
    assert [MA.content_of(hu, (150.0, 120.0), (5.0, 6.0)) for hu in (99.0, 100.0, 170.0, 171.0, -21.0)] == ["darker", "vein-like", "vein-like", "brighter", "fat"]


def test_examinations_of_one_participant_are_resampled_together():
    def record(k):  # noqa: E306
        return {"variant": "v", "cohort": "AMOS", "case": f"a{k}", "status": "ok", "vein": {"class26": "direct", "path": k % 40 >= 20, "narrowing_pct": 80.0 if k % 40 >= 20 else None},
                "artery": {"status": "empty label"}}
    records = [record(k) for k in range(40)]
    alone = pick(MA.variant_narrowing(records), vessel="vein", quantity="no path")
    grouped = pick(MA.variant_narrowing(records, {("AMOS", f"a{k}"): f"p{k // 10}" for k in range(40)}), vessel="vein", quantity="no path")
    assert (alone.events, alone.n) == (grouped.events, grouped.n) == (20, 40)
    assert grouped.hi - grouped.lo > 1.5 * (alone.hi - alone.lo)
