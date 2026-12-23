"""The tables of the class scores in the gap and of the diameter with a reference vena cava label."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

FOLDER = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("network_analyses", FOLDER / "network_analyses.py")
NA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NA)


def part(n, background, vein):
    return {"n": n, "background": background, "vein": vein, "other": 1 - background - vein, "won_by_background": 1.0, "won_by_other": 0.0,
            "background_at_least_90": float(background >= 0.9), "merged_vein": 0.0}


def record(case, state="disconnected", merged=False, bottleneck=0.02, background=0.95):
    r = {"cohort": "AMOS", "case": case, "class26": state, "merged_joined": merged or state != "disconnected", "merged_added": 0.0, "bottleneck": bottleneck,
         "bridging_gap_mm": 1.5 if state == "disconnected" else 0.0, "voxels_that_differ": 0, "status": "ok",
         "threshold": {t: {"joined": bottleneck >= float(t), "added": 0.1} for t in NA.THRESHOLDS}}
    if state == "disconnected":
        r["gap"], r["beside"] = part(4, background, 1 - background), [part(1, 1.0, 0.0), {"n": 0}, part(3, 0.6, 0.4)]
    else:
        r["contact"] = part(9, 0.1, 0.9)
    return r


def frame(states):
    n = len(states)
    return pd.DataFrame({"cohort": "AMOS", "case": [f"c{i}" for i in range(n)], "participant": [f"p{i}" for i in range(n)], "inference_class26": states,
                         "vein_core_hu": 120.0, "ivc_core_hu": 120.0, "lciv_core_hu": 118.0, "ivc_core_sd": 5.0, "lciv_core_sd": 5.0,
                         "inference_corridor_hu": [119.0, 40.0, 119.0, np.nan][:n], "distinct": True})


def test_the_shifted_controls_are_weighted_by_their_voxels():
    row = NA.flat(record("c0"))
    assert row["beside_background"] == pytest.approx((1 * 1.0 + 3 * 0.6) / 4)
    assert row["gap_background"] == pytest.approx(0.95)
    assert np.isnan(row["contact_vein"])


def test_scores_count_the_disconnected_examinations():
    states = ["disconnected", "disconnected", "disconnected", "direct"]
    rows = [record("c0"), record("c1", merged=True, bottleneck=0.45, background=0.55), record("c2", bottleneck=0.004), record("c3", "direct", bottleneck=1.0)]
    t = NA.scores(frame(states), pd.DataFrame([NA.flat(r) for r in rows])).set_index(["quantity", "group"])
    assert tuple(t.loc[("joined when the vein scores are added", "disconnected"), ["events", "n"]]) == (1, 3)
    assert tuple(t.loc[("joined at a vein score of at least 0.3", "disconnected"), ["events", "n"]]) == (1, 3)
    assert tuple(t.loc[("best route has a vein score below 0.01", "disconnected"), ["events", "n"]]) == (1, 3)
    assert tuple(t.loc[("background score of at least 0.9 in most of the gap", "disconnected"), ["events", "n"]]) == (2, 3)
    assert t.loc[("joined when the vein scores are added", "gap has the attenuation of the vein"), "n"] == 2
    assert t.loc[("mean vein score at the contact, percent", "directly connected"), "median"] == pytest.approx(90)


def test_a_measurable_examination_without_scores_is_refused():
    with pytest.raises(ValueError, match="have no scores"):
        NA.scores(frame(["disconnected", "direct"]), pd.DataFrame([NA.flat(record("c0"))]))


def test_the_reference_label_is_compared_within_examinations():
    def source(narrowing):
        return {"class26": "disconnected", "path": False} if narrowing is None else {"class26": "direct", "path": True, "narrowing_pct": narrowing, "minimum_d_mm": 10 - narrowing / 10,
                                                                                    "reference_d_mm": 10.0, "lowest_to_label_change_mm": 0.0}
    rows = [{"cohort": "AMOS", "case": f"a{i}", "status": "ok", "predicted": source(p), "reference": source(r), "both": source(r)}
            for i, (p, r) in enumerate([(None, 60), (80, 60), (90, 40), (None, None), (70, None)])]
    t = NA.reference_measurement(rows).set_index(["quantity", "source"])
    assert tuple(t.loc[("no path", "predicted"), ["events", "n"]]) == (2, 5)
    assert tuple(t.loc[("no path", "reference"), ["events", "n"]]) == (2, 5)
    assert tuple(t.loc[("narrowing above 50 percent", "reference"), ["events", "n"]]) == (2, 3)
    assert t.loc[("change of narrowing, same examinations", "reference minus predicted"), "median"] == pytest.approx(-35)
    assert t.loc[("change of narrowing, same examinations", "reference minus predicted"), "n"] == 2
    flagged = t.loc[("flagged with the predicted label, narrowing of 50 percent or less with this label", "reference"), ["events", "n"]]
    assert tuple(flagged) == (1, 2)          # 80 to 60 and 90 to 40; the third flagged mask has no result with the reference label


def test_junctions_of_the_annotations_use_the_rule_of_the_cohorts():
    def case(k, state, linked, border=False, second=9):
        artery = {"n_first": 50, "n_second": second, **({"linked": linked, "gap_mm": 0.0, "second_touches_border": border} if second else {})}
        empty = {"n_first": 50, "n_second": 0}
        return {"cohort": "released", "case": f"s{k}", "status": "ok", "class26": state,
                "junctions": {name: artery if name == "aorta_iliac_artery_left" else empty for name in NA.AN.JUNCTIONS if name == "aorta_iliac_artery_left" or k}}
    rows = [case(1, "disconnected", True), case(2, "direct", False), case(3, "disconnected", True), case(4, "disconnected", False, border=True),
            case(5, "nonmeasurable", False), case(6, "direct", True, second=0)]
    names = {"aorta_iliac_artery_left": "Aorta to left common iliac artery"}
    keep, NA.AN.JUNCTIONS = NA.AN.JUNCTIONS, names
    try:
        t = NA.annotation_junctions(rows).set_index("junction")
    finally:
        NA.AN.JUNCTIONS = keep
    assert t.loc["IVC to left iliac vein", ["events", "n"]].tolist() == [3, 5]
    assert t.loc["Aorta to left common iliac artery", ["events", "n"]].tolist() == [2, 4]        # not the one at the edge, not the empty one
    d = t.loc["IVC to left iliac vein minus Aorta to left common iliac artery"]
    assert (d.n, d.gained, d.lost) == (3, 2, 1)
    with pytest.raises(ValueError, match="failed cases"):
        NA.annotation_junctions([{**rows[0], "status": "failed"}])
