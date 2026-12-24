"""Paired analyses and phantoms: identical inputs give no difference, known inputs give the known answer."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_analyses as PA  # noqa: E402
import phantom_measures as PM  # noqa: E402

sys.path.remove(str(HERE))


def _people(n, repeats=1):
    return pd.DataFrame({"cohort": "AMOS", "participant": [f"p{k // repeats}" for k in range(n)], "case": [f"c{k}" for k in range(n)]})


def test_identical_widths_agree_without_bias():
    d = _people(60).assign(a=np.linspace(5, 15, 60))
    r = PA.agreement(d.assign(b=d.a), "a", "b", 200)
    assert all(abs(v["value"]) < 1e-9 and abs(v["lo"]) < 1e-9 and abs(v["hi"]) < 1e-9 for v in r.values())


def test_limits_of_agreement_match_the_formula_and_widen_with_repeats():
    rng = np.random.default_rng(1)
    d = _people(400).assign(b=rng.uniform(5, 15, 400))
    d["a"] = d.b + 2 + rng.normal(0, 1.5, 400)
    r = PA.agreement(d, "a", "b", 500)
    x = d.a - d.b
    assert np.isclose(r["bias"]["value"], x.mean()) and np.isclose(r["upper limit"]["value"], x.mean() + 1.96 * x.std())
    assert r["bias"]["lo"] < 2 < r["bias"]["hi"] and r["upper limit"]["hi"] - r["upper limit"]["lo"] > r["bias"]["hi"] - r["bias"]["lo"]
    twice = pd.concat([d.head(200)] * 2, ignore_index=True)          # the same people measured twice hold no more information
    one = PA.agreement(d.head(200).reset_index(drop=True), "a", "b", 500)["bias"]
    assert np.isclose(PA.agreement(twice, "a", "b", 500)["bias"]["hi"] - one["value"], one["hi"] - one["value"], rtol=0.05)


def test_the_band_covers_every_position_at_once():
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(200):
        x = rng.normal(0, 1, (80, 8))
        draws = np.array([x[rng.integers(0, 80, 80)].mean(axis=0) for _ in range(300)])
        lo, hi, factor = PA.together(x.mean(axis=0), draws)
        hits += bool(((lo <= 0) & (hi >= 0)).all())
        assert factor > 1.96
    assert 180 <= hits <= 199


def test_outcomes_are_exclusive_and_complete():
    q = [{"state": "nonmeasurable"}, {"state": "no path", "class26": "disconnected"}, {"state": "path", "class26": "direct", "narrowing_pct": None}, {"state": "path", "class26": "direct", "narrowing_pct": 50.1}, {"state": "path", "class26": "direct", "narrowing_pct": 50.0}]
    assert [PA.outcome(x) for x in q] == [PA.STATES[k] for k in (0, 2, 1, 3, 4)]


def _trained(state_of):
    out = []
    for k in range(40):
        for arm in ("intact", "vein", "others", "half"):
            out.append({"cohort": "AMOS", "case": f"c{k}", "arm": arm, "status": "ok", **{v: state_of(k, arm, v) for v in ("left_vein", "left_artery")}})
    return out


GOOD, OPEN = {"state": "path", "class26": "direct", "narrowing_pct": 10.0}, {"state": "no path", "class26": "disconnected"}


def test_equal_networks_have_no_difference_and_a_cut_has_the_right_one():
    m = _people(40)
    same = PA.training(m, [_trained(lambda k, a, v: OPEN if k % 4 == 0 else GOOD)] * 2)
    assert (same[same.arm.str.contains("minus")].pct == 0).all()
    cut = PA.training(m, [_trained(lambda k, a, v: OPEN if a == "vein" and v == "left_vein" else GOOD)])
    at = cut.set_index(["training", "arm", "vessel", "quantity"]).pct
    assert at[1, "vein minus intact", "left_vein", "disconnected"] == 100 and at[1, "vein minus intact", "left_artery", "disconnected"] == 0
    assert at[1, "vein minus intact", "left_vein minus left_artery", "disconnected"] == 100
    total = cut[cut.quantity.isin(PA.STATES) & ~cut.arm.str.contains("minus")].groupby(["arm", "vessel"]).events.sum()
    assert (total == 40).all()


def _exposed(rng, n):
    d = _people(n).assign(gap=rng.integers(0, 2, n), hu=rng.normal(0, 1, n))
    d["open"] = rng.random(n) < 1 / (1 + np.exp(-(-1 + 2 * d.gap + 0.5 * d.hu)))
    return d


def test_logistic_and_standardized_risk_against_a_reference():
    import statsmodels.api as sm
    d = _exposed(np.random.default_rng(3), 1500)
    x = np.column_stack([np.ones(len(d)), d.gap, d.hu])
    fit = sm.Logit(d.open.astype(float), x).fit(disp=0)
    assert np.allclose(PA.logistic(x, d.open.to_numpy(float)), fit.params, atol=1e-6)
    r = PA.standardized(d, "gap", "open", ["hu"], 100)
    want = [100 * fit.predict(np.column_stack([x[:, 0], np.full(len(d), g), d.hu])).mean() for g in (1.0, 0.0)]
    assert np.allclose([r["risk with"]["value"], r["risk without"]["value"]], want, atol=1e-6)
    assert np.isclose(r["difference, points"]["value"], want[0] - want[1]) and np.isclose(r["ratio"]["value"], want[0] / want[1])


def test_the_interval_of_the_standardized_difference_covers_the_truth():
    rng, z = np.random.default_rng(4), np.random.default_rng(5).normal(0, 1, 400000)
    truth = 100 * float(np.mean(1 / (1 + np.exp(-(1 + 0.5 * z)))) - np.mean(1 / (1 + np.exp(-(-1 + 0.5 * z)))))
    hits = 0
    for _ in range(100):
        r = PA.standardized(_exposed(rng, 300), "gap", "open", ["hu"], 200)["difference, points"]
        hits += r["lo"] <= truth <= r["hi"]
    assert 88 <= hits <= 99


def test_odds_ratios_against_a_reference():
    from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
    tables = [np.array([[30, 10], [12, 40]]), np.array([[9, 6], [7, 20]])]
    one, ref = PA.odds(tables[0]), Table2x2(tables[0])
    assert np.allclose([one["value"], one["lo"], one["hi"]], [ref.oddsratio, *ref.oddsratio_confint()], rtol=1e-4)
    both, ref = PA.mantel_haenszel(tables), StratifiedTable(tables)
    assert np.allclose([both["value"], both["lo"], both["hi"]], [ref.oddsratio_pooled, *ref.oddsratio_pooled_confint()], rtol=1e-4)


def test_the_spline_is_linear_outside_the_knots():
    x = np.array([-5.0, -4, -3, 20, 21, 22])
    s = PA.spline(x, (0, 3, 7, 10))
    assert np.allclose(np.diff(s[:3], 2, axis=0), 0) and np.allclose(np.diff(s[3:], 2, axis=0), 0) and np.allclose(s[:3, 1:], 0)


def test_the_strictest_rule():
    q = lambda *c: dict(zip(("class6", "class18", "class26"), c))   # noqa: E731
    d, j = "disconnected", "direct"
    assert [PA.strictest(q(*c)) for c in ((j, j, j), (d, j, j), (d, d, j), (d, d, d))] == ["joined by faces", "joined by edges, not by faces", "joined by corners only", "disconnected"]


def test_offsets_that_follow_the_length_of_the_gap_show_no_difference():
    records = []
    for k in range(64):
        length = (k % 4) * 1.25 / 2 if k % 2 else None
        start = "disconnected" if k % 2 else "direct"
        samples = [{"target_spacing_mm": 2.5, "start": i / 16, "lost": False, **{f"class{r}": "disconnected" if k % 2 and i / 16 * 2.5 < length else "direct" for r in (26, 18, 6)}} for i in range(16)]
        records.append({"cohort": "AMOS", "case": f"c{k}", "participant": f"p{k}", "status": "ok", **{f"baseline_class{r}": start for r in (26, 18, 6)}, "empty_mm": length, "samples": samples})
    t, points = PA.offsets(records, 200)
    assert np.isclose(t[t.quantity == "seen minus expected, points"].value.iloc[0], 0) and len(points) == 32
    r = t[(t.quantity == "disconnected, mean over the starts") & (t["rule"] == "26")].iloc[0]
    assert r.before == 50 and r.value < 50 and np.isclose(r.change, r.value - 50)


def test_a_phantom_returns_its_own_geometry():
    base = dict(width_mm=14, ratio=1.0, narrowing_pct=50, gap_mm=0, tilt=20, turn=30, roll=0, plane_mm=0.7, slice_mm=1.0, x=0.1, y=-0.2, z=0.3)
    r = PM.one((0, PM.Scene(**base)))
    assert not r["disconnected"] and abs(r["smallest_mm"] - 7) < 0.6 and abs(r["ball_mm"] - 7) < 0.9 and abs(r["measured_narrowing_pct"] - 50) < 5
    r = PM.one((0, PM.Scene(**{**base, "narrowing_pct": 0, "gap_mm": 6})))
    assert r["disconnected"] and r["ball_mm"] == 0 and abs(r["measured_gap_mm"] - 6) < 1.5
    r = PM.one((0, PM.Scene(**{**base, "narrowing_pct": 0, "ratio": 1.6})))
    assert abs(r["smallest_mm"] - 14) < 0.5 and abs(r["ball_mm"] - 14 / np.sqrt(1.6)) < 0.9


def test_the_design_covers_every_range():
    d = PM.scenes(90)
    for k, (low, high) in PM.RANGES.items():
        v = d[k][d.gap_mm > 0] if k == "gap_mm" else d[k][d.gap_mm == 0] if k == "narrowing_pct" else d[k]
        assert v.min() < low + 0.1 * (high - low) and v.max() > high - 0.1 * (high - low)
    assert (d.gap_mm > 0).sum() == 30 and abs(sps.spearmanr(d.width_mm, d.tilt)[0]) < 0.25


@pytest.mark.parametrize("n", (3,))
def test_a_table_of_strata_needs_both_parts(n):
    r = PA.mantel_haenszel([np.array([[20, 10], [10, 20]])] * n)
    assert np.isclose(r["value"], 4) and np.isclose(r["p_between_parts"], 1)


def test_the_size_of_a_cut_is_taken_over_the_training_cases():
    size = lambda removed, label: {"inferior_vena_cava": {"removed_mm3": removed, "label_mm3": label, "contact_mm2": 5.0}}     # noqa: E731
    records = [{"role": "training", "cut_size": size(10.0, 1000.0)}, {"role": "training", "cut_size": size(30.0, 1000.0)}, {"role": "training", "cut_size": size(0.0, 100.0)},
               {"role": "held out", "cut_size": size(900.0, 1000.0)}]
    d = PA.cuts(records).set_index("quantity")
    assert d.n.eq(3).all() and d["median"]["removed_mm3"] == 10.0 and d["median"]["percent of the label"] == 1.0 and d.nothing_removed.eq(1).all()


def test_repeated_examinations_count_each_participant_once():
    d = pd.DataFrame({"cohort": "autoPET", "participant": ["a"] * 3 + ["b"] * 2 + ["c"] * 2 + ["d"], "case": range(8)})
    d["native_disc"] = [True, True, False, True, True, False, False, True]                 # a: one of three pairs agrees, b and c: all, d: no pair
    d["inference_disc"] = True
    r = pd.DataFrame(PA.repeats(d, 200)).set_index(["grid", "quantity"])
    same, pi = "pairs of examinations of one participant with the same status, percent", "pairs of examinations of one participant: Scott's pi"
    row = r.loc[("native", same)]
    assert (row.n, row.participants, row.examinations) == (5, 3, 7) and np.isclose(row.value, 100 * (1 / 3 + 1 + 1) / 3) and row.lo < row.value < row.hi + 1e-9
    share = (2 / 3 + 1 + 0) / 3
    assert np.isclose(r.loc[("native", pi)].value, ((7 / 9) - share ** 2 - (1 - share) ** 2) / (1 - share ** 2 - (1 - share) ** 2))
    assert r.loc[("inference", same)].value == 100


def test_the_height_of_a_gap_is_compared_with_its_own_annotation():
    z = np.linspace(-20, 20, 30)
    d = pd.DataFrame({"annotation_z": z, "prediction_z": z + 1.0})
    r = {k["quantity"].split(": ")[-1]: k for k in PA.heights(d, {"group": "x"}, np.random.default_rng(1), 500)}
    assert np.isclose(r["same CT"]["value"], 1) and r["annotation of another CT"]["value"] > 5 and r["annotation of another CT"]["p"] == pytest.approx(1 / 501)
    assert r["rank correlation of the two heights"]["value"] == pytest.approx(1) and r["same CT"]["n"] == 30
    mixed = d.assign(prediction_z=np.random.default_rng(2).permutation(z))
    r = {k["quantity"].split(": ")[-1]: k for k in PA.heights(mixed, {"group": "x"}, np.random.default_rng(1), 500)}
    assert r["annotation of another CT"]["p"] > 0.05
