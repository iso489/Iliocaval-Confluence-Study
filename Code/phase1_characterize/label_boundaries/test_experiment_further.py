"""Known-answer tests for the further tables of the training experiment (synthetic data only)."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("experiment_further", HERE / "experiment_further.py")
EF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EF)
I, VEINS = EF.LE.INDEX, EF.LE.VESSELS["left_vein"]
AFFINE = np.diag([1.5, 1.5, 1.5, 1.0])


def tube(pinch=None):
    """A straight vena cava on a straight left iliac vein, 12 mm from front to back. `pinch` is its height in voxels at the boundary."""
    v = np.zeros((40, 40, 90), np.uint8)
    v[12:24, 16:24, 45:88] = I["inferior_vena_cava"]
    v[12:24, 16:24, 2:45] = I["iliac_vena_left"]
    v[2:5, 2:5, 2:5] = I["iliac_vena_right"]                     # apart from the others
    if pinch is not None:
        v[:, :16 + (8 - pinch) // 2, 42:48] = 0
        v[:, 24 - (8 - pinch) // 2:, 42:48] = 0
    return v


def test_the_front_to_back_narrowing_of_a_mask_with_a_known_pinch():
    assert EF.narrowing(EF.front(tube(), AFFINE, VEINS)) == pytest.approx(0, abs=5)
    assert EF.narrowing(EF.front(tube(pinch=2), AFFINE, VEINS)) == pytest.approx(75, abs=8)          # 3 of 12 mm are left
    assert EF.front(tube(pinch=0), AFFINE, VEINS) == {"state": "no path"} and EF.narrowing({"state": "no path"}) is None
    assert EF.front(np.where(tube() == I["iliac_vena_left"], 0, tube()), AFFINE, VEINS) == {"state": "nonmeasurable"}


def log_of_cuts():
    joined, apart, absent = {"linked": True}, {"linked": False}, {"linked": None}
    def labels(vein, artery, gut):
        return {EF.MA.LEFT: vein, EF.JUNCTIONS[1]: vein, EF.JUNCTIONS[2]: artery, EF.JUNCTIONS[3]: artery, EF.JUNCTIONS[4]: gut, "class26": "direct" if vein["linked"] else "disconnected"}
    rows = [{"role": "training", "released": labels(joined, joined, absent if k == 0 else apart if k == 1 else joined), "vein": labels(apart, joined, joined), "others": labels(joined, apart, apart),
             "half": labels(apart, joined, joined) if k < 2 else labels(joined, apart, apart)} for k in range(4)]
    return rows + [{"role": "held out", "released": labels(apart, apart, apart)}]


def results(slope=1.0):
    share = EF.label_shares(log_of_cuts())
    rows = [{"group": g, "junction": j, "arm": a, "quantity": "open", "events": 1, "n": 10, "pct": slope * 100 * share[j, a][0] / share[j, a][1], "lo": 0, "hi": 100} for g in ("held-out CTs", "examinations of the cohorts") for (j, a) in share]
    return pd.DataFrame(rows + [{"group": "held-out CTs", "junction": EF.MA.LEFT, "arm": "TotalSegmentator", "quantity": "open", "pct": 50.0}, {"group": "held-out CTs", "junction": "aorta", "arm": "intact", "quantity": "Dice", "median": 1.0}])


def test_the_share_of_cut_labels_is_counted_over_the_training_cts_only():
    share = EF.label_shares(log_of_cuts())
    assert share[EF.MA.LEFT, "intact"] == (0, 4) and share[EF.MA.LEFT, "vein"] == (4, 4) and share[EF.MA.LEFT, "half"] == (2, 4)
    assert share[EF.JUNCTIONS[2], "others"] == (4, 4) and share[EF.JUNCTIONS[2], "half"] == (2, 4)
    assert share[EF.JUNCTIONS[4], "intact"] == (1, 3)                                # a CT without one of the labels is left out


def test_the_table_of_shares():
    d = EF.shares(log_of_cuts(), [results(), results(0.5)])
    assert d.quantity.eq("open").sum() == 80
    half = d[d.quantity.str.contains("all results") & d.group.eq("held-out CTs") & d.labels_pct.eq(50)].iloc[0]
    assert (half.results, half.pct, half.lowest, half.highest) == (10, 37.5, 25, 50)          # five junctions, two trainings
    assert d[d.quantity.str.startswith("rank")].rho.between(0.9, 1).all()
    with pytest.raises(ValueError):
        EF.shares(log_of_cuts(), [results().iloc[1:], results()])


def people(n=12):
    return pd.DataFrame({"cohort": "AMOS", "case": [f"c{k:02d}" for k in range(n)], "participant": [f"p{k:02d}" for k in range(n)]})


def test_the_same_vessels_are_compared_with_the_ct():
    truth = people().assign(vessel="left_vein", strict=30.0, midpoint=20.0, total=80.0)
    truth = pd.concat([truth, truth.assign(case="not in the experiment")])
    there = lambda arm: {"state": "no path"} if arm == "vein" else {"state": "measured", "narrowing_pct": {"intact": 35.0, "others": 31.0, "half": 70.0}[arm]}      # noqa: E731
    fronts = [{"cohort": "AMOS", "case": c, "arm": a, "training": 1, "status": "ok", "left_vein": {"narrowing_pct": None, **there(a)}} for c in people().case for a in EF.SOURCE]
    area = [{**r, "left_vein": {k: v for k, v in r["left_vein"].items() if v is not None}} for r in fronts]
    area += [{"cohort": "AMOS", "case": c, "arm": "total", "status": "ok", "left_vein": {"state": "path", "narrowing_pct": 60.0}} for c in people().case]
    d, points = EF.same_vessels(truth, [area], fronts)
    row = lambda source, width: d[d.source.eq(source) & d.width.eq(width)].iloc[0]      # noqa: E731
    assert row("half", "front to back").n == 12 and row("half", "front to back").above_50 == 12 and row("half", "front to back").minus_strict == pytest.approx(40) and row("half", "front to back").minus_midpoint == pytest.approx(50)
    assert row("vein", "front to back").no_path == 12 and row("vein", "front to back").measured == 0 and row("intact", "front to back").minus_strict == pytest.approx(5)
    assert row("total", "front to back")["median"] == 80 and row("total", "equal area")["median"] == 60 and row("CT, strict threshold", "front to back")["median"] == 30
    assert len(points) == 12 * 7 and points[points.source.eq("vein")].no_path.all()
    fronts[0]["status"] = "failed"
    with pytest.raises(ValueError):
        EF.same_vessels(truth, [area], fronts)


def test_gaps_are_counted_by_contrast_and_length():
    m = people(20).assign(muscle_hu=50.0, vein_core_hu=[40.0] * 10 + [130.0] * 10, adequate=[False] * 10 + [True] * 10)
    for grid in ("native", "inference"):
        m[f"{grid}_bridging_gap_mm"] = [30.0] * 4 + [5.0] * 3 + [0.0] * 3 + [5.0] * 2 + [0.0] * 8
    records = [{"cohort": "AMOS", "case": c, "arm": a, "left_vein": {"state": "no path" if k < 5 else "path" if k < 19 else "nonmeasurable"}} for k, c in enumerate(m.case) for a in EF.SOURCE]
    records += [{"cohort": "AMOS", "case": "no attenuation known", "arm": a, "left_vein": {"state": "no path"}} for a in EF.SOURCE]                # belongs to neither group
    d = EF.contrast(m, [records]).set_index(["source", "grid", "group", "quantity"])
    at = lambda *k: tuple(d.loc[k, ["events", "n"]])                                     # noqa: E731
    assert at("TotalSegmentator", "native", "below muscle", "any gap") == (7, 10) and at("TotalSegmentator", "native", "below muscle", "gap above 20 mm") == (4, 10)
    assert at("TotalSegmentator", "inference", "60 HU or more above", "gap up to 10 mm") == (2, 10) and at("TotalSegmentator", "inference", "60 HU or more above", "gap above 20 mm") == (0, 10)
    assert at("intact", "inference", "not adequately opacified", "any gap") == (5, 10) and at("intact", "inference", "adequately opacified", "any gap") == (0, 9)


def test_the_gap_is_compared_with_the_darker_and_with_the_brighter_vein():
    m = people(4).assign(ivc_core_hu=[120.0, 100.0, 140.0, 90.0], lciv_core_hu=[110.0, 130.0, 120.0, 90.0], muscle_hu=50.0, native_corridor_hu=[121.0, 128.0, np.nan, 91.0], distinct=[True, True, True, False], native_disc=True)
    m["vein_core_hu"] = m[["ivc_core_hu", "lciv_core_hu"]].min(axis=1)
    d = EF.gap_and_veins(m).set_index("quantity")
    assert d.loc["gap, HU"].n == 2 and d.loc["gap, HU"]["median"] == pytest.approx(124.5)                                                         # the third has no value, and the fourth is not distinct
    assert d.loc["gap minus the darker vein, HU"]["median"] == pytest.approx((11 + 28) / 2) and d.loc["gap minus the brighter vein, HU"]["median"] == pytest.approx((1 - 2) / 2)
