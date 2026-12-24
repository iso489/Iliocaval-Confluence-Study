"""Known answers for the statistics."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "boundary_statistics", HERE / "boundary_statistics.py")
RS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RS)


def frame(n, repeat=1):
    return pd.DataFrame({"cohort": np.repeat(["A", "B"], [n // 2, n - n // 2]), "participant": [f"p{k // repeat}" for k in range(n)]})


def test_weighted_quantile_equals_numpy_on_the_repeated_sample():
    rng = np.random.default_rng(1)
    v = np.round(rng.normal(size=40), 1)
    w = rng.integers(0, 4, (30, 40))
    for q in (0.25, 0.5, 0.9):
        assert RS.weighted_quantiles(v, w, q) == pytest.approx([np.quantile(np.repeat(v, row), q) for row in w])


def test_the_weights_keep_each_cohort_and_each_participant_together():
    d = frame(60, repeat=3)
    w = RS.participant_weights(d, 200)
    assert (w[:, :30].sum(axis=1) == 30).all() and (w[:, 30:].sum(axis=1) == 30).all()
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 0] == w[:, 2]).all() and w[:, 0].std() > 0


def test_single_visit_mcnemar_is_the_textbook_statistic():
    before = np.array([1] * 12 + [0] * 5 + [1] * 20 + [0] * 30)
    after = np.array([0] * 12 + [1] * 5 + [1] * 20 + [0] * 30)
    assert RS.clustered_mcnemar(np.arange(67), before, after) == pytest.approx(sps.chi2.sf((12 - 5) ** 2 / 17, 1))


def test_clustered_ranksum_is_near_wilcoxon_without_clusters_and_wider_with_them():
    rng = np.random.default_rng(3)
    v, g = rng.normal(size=300), np.arange(300) % 2 == 0
    v = v + 0.3 * g
    plain = RS.clustered_ranksum(v, g, np.arange(300))
    assert plain == pytest.approx(sps.mannwhitneyu(v[g], v[~g]).pvalue, rel=0.25)
    groups = np.repeat(np.arange(60), 5)
    side = np.repeat(np.arange(60) % 2 == 0, 5)
    x = np.repeat(rng.normal(size=60), 5) + 0.01 * rng.normal(size=300)
    assert RS.clustered_ranksum(x, side, groups) > sps.mannwhitneyu(x[side], x[~side]).pvalue


def test_rate_difference_removes_a_cohort_effect():
    cohort = np.repeat(["A", "B"], [400, 400])
    group = np.r_[np.arange(400) < 80, np.arange(400) < 320]          # the group is common in B
    value = np.r_[np.arange(400) % 10 < 8, np.arange(400) % 10 < 2]   # 80% in A, 20% in B, whatever the group
    d = pd.DataFrame({"cohort": cohort, "participant": np.arange(800)})
    out = RS.rate_difference(d, value, group, 500)
    assert out["difference"] == pytest.approx(0, abs=1e-9) and out["lo"] < 0 < out["hi"]
    assert abs(out["pct_in"] - out["pct_out"]) > 30 and out["odds_ratio"] == pytest.approx(1)


def test_holm():
    assert RS.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert RS.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def two_cohorts(n=40):
    """Two cohorts; every second participant has two examinations."""
    rows = [{"cohort": c, "participant": f"{c}{i}"} for c in ("AMOS", "autoPET") for i in range(n) for _ in range(1 + i % 2)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_rate_of_none_or_all_has_an_exact_interval_over_participants(value):
    d = two_cohorts()
    r = RS.rate(d, np.full(len(d), value), n_boot=200, wilson=False)
    bound = 100 * (1 - 0.025 ** (1 / d.participant.nunique()))          # closed form of the exact interval at zero events
    assert (r["lo"], r["hi"]) == pytest.approx((0, bound) if value == 0 else (100 - bound, 100))
    assert r["n"] == len(d) and r["pct"] == 100 * value


def test_the_exact_interval_is_not_used_when_outcomes_differ():
    d = two_cohorts()
    v = np.zeros(len(d)); v[0] = 1
    assert RS.rate(d, v, n_boot=200, wilson=False)["method"] == "cohort_stratified_participant_percentile"


def test_a_change_without_any_discordant_examination_has_no_interval():
    d = two_cohorts()
    same = np.arange(len(d)) % 2
    r = RS.change(d, same, same, n_boot=200)
    assert r["pct"] == 0 and np.isnan(r["lo"]) and np.isnan(r["hi"]) and np.isnan(r["p"])


def test_the_paired_median_is_symmetric_and_finds_a_shift():
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"cohort": "A", "participant": [f"p{i // 2}" for i in range(200)], "x": rng.normal(0, 1, 200)})
    null, shifted, mirrored = (RS.paired_median(d.assign(x=v), "x", n_boot=200) for v in (d.x, d.x + 0.6, -(d.x + 0.6)))
    assert null["p"] > 0.05 and shifted["p"] < 1e-4 and shifted["lo"] > 0
    assert mirrored["p"] == pytest.approx(shifted["p"]) and mirrored["median"] == pytest.approx(-shifted["median"])


def test_the_paired_median_equals_the_signed_rank_test_without_clusters_and_drops_zeros():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(4)
    x = np.r_[rng.normal(0.2, 1, 300), np.zeros(20)]
    d = pd.DataFrame({"cohort": "A", "participant": [f"p{i}" for i in range(320)], "x": x})
    reference = wilcoxon(x[x != 0], method="approx", correction=False).pvalue
    assert RS.paired_median(d, "x", n_boot=50)["p"] == pytest.approx(reference, rel=0.02)


def _paired_and_grouped():
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"cohort": np.repeat(["A", "B"], 150), "participant": [f"p{k // 2}" for k in range(300)], "x": rng.normal(0.2, 1, 300)})
    before = rng.random(300) < 0.4
    return d.assign(before=before, after=before ^ (rng.random(300) < 0.2), group=rng.random(300) < 0.5)


def test_the_statistic_of_every_test_gives_its_p_value_and_the_sign_of_the_change():
    d = _paired_and_grouped()
    paired = RS.change(d, d.before, d.after, 50, statistic=True)
    rank = RS.paired_median(d, "x", 50, statistic=True)
    groups = RS.median_difference(d, "x", "group", 50, statistic=True)
    model = RS.rate_difference(d, d.before, d.group, 50, statistic=True)
    assert [r["test"] for r in (paired, rank, groups, model)] == ["chi2", "z", "t", "z"]
    assert paired["df"] == 1 and paired["p"] == pytest.approx(sps.chi2.sf(paired["statistic"], 1))
    assert groups["df"] == d.participant.nunique() - 1 and groups["p"] == pytest.approx(2 * sps.t.sf(abs(groups["statistic"]), groups["df"]))
    for r in (rank, model):
        assert np.isnan(r["df"]) and r["p"] == pytest.approx(2 * sps.norm.sf(abs(r["statistic"])))
    assert rank["statistic"] > 0 > RS.paired_median(d.assign(x=-d.x), "x", 50, statistic=True)["statistic"]
    assert np.sign(groups["statistic"]) == -np.sign(RS.median_difference(d.assign(group=~d.group), "x", "group", 50, statistic=True)["statistic"])
    assert np.sign(model["statistic"]) == np.sign(np.log(model["odds_ratio"]))


def test_without_asking_for_the_statistic_the_results_keep_their_columns():
    d = _paired_and_grouped()
    for r, s in ((RS.change(d, d.before, d.after, 50), RS.change(d, d.before, d.after, 50, statistic=True)), (RS.paired_median(d, "x", 50), RS.paired_median(d, "x", 50, statistic=True)),
                 (RS.median_difference(d, "x", "group", 50), RS.median_difference(d, "x", "group", 50, statistic=True)), (RS.rate_difference(d, d.before, d.group, 50), RS.rate_difference(d, d.before, d.group, 50, statistic=True))):
        assert set(s) - set(r) == {"test", "statistic", "df"} and all(r[k] == s[k] for k in r)


def test_one_examination_per_participant_gives_the_plain_mcnemar_statistic():
    before = np.r_[np.zeros(12), np.ones(5), np.zeros(50)]
    after = np.r_[np.ones(12), np.zeros(5), np.zeros(50)]
    d = pd.DataFrame({"cohort": "A", "participant": np.arange(67)})
    assert RS.change(d, before, after, 50, statistic=True)["statistic"] == pytest.approx((12 - 5) ** 2 / 17)
