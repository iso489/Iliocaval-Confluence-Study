"""Intervals and tests.

Proportions and paired changes: percentile intervals from 10,000 cohort-stratified resamples of
participants, each participant bringing all their examinations; a single cohort with one examination per
participant has a Wilson interval (the functions of connectivity_statistics.py). When all outcomes are
0% or 100%, resampling has no width, and the exact binomial interval over the participants is used.
Tests: the clustered McNemar test of Durkalski et al. (2003), also with fractional outcomes; a rank-sum
comparison with participant-clustered standard errors; Holm's adjustment over the main comparisons.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import connectivity_statistics as FS  # noqa: E402

SEED, N_BOOT = FS.SEED, FS.N_BOOT


def rate(frame, value, n_boot=N_BOOT, wilson=True):
    """Percent with its 95% interval. `value` is boolean or fractional, one per row of `frame`."""
    value = np.asarray(value, float)
    r = FS.proportion_intervals(frame, value, n_boot, wilson, SEED)
    out = {"events": float(value.sum()), "n": r["n"], "pct": 100 * r["proportion"],
           "lo": 100 * r["ci_lo"], "hi": 100 * r["ci_hi"], "method": r["ci_method"]}
    if len(value) and r["ci_method"].endswith("percentile") and (value == value[0]).all() and value[0] in (0, 1):
        bound = 100 * (1 - 0.025 ** (1 / r["participants"]))            # resampling identical outcomes has no width
        out.update(zip(("lo", "hi"), (0.0, bound) if value[0] == 0 else (100 - bound, 100.0)), method="exact_participants")
    return out


def tested(result, name, statistic, df, p, keep):
    """The P value and, if asked for, the statistic it comes from: chi2, t (with degrees of freedom), or z."""
    return {**result, "p": p, **({"test": name, "statistic": float(statistic), "df": df} if keep else {})}


def change(frame, before, after, n_boot=N_BOOT, statistic=False):
    """Paired change after minus before in percentage points, with the clustered McNemar P value."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    out = rate(frame, after - before, n_boot, wilson=False)
    if (after == before).all():
        out.update(lo=float("nan"), hi=float("nan"), method="not_estimable")
    out.update(before=100 * before.mean(), after=100 * after.mean(), gained=int((after > before).sum()),
               lost=int((after < before).sum()))
    return tested(out, "chi2", *mcnemar_test(frame.participant, before, after), statistic)


def clustered_mcnemar(participants, before, after):
    return mcnemar_test(participants, before, after)[-1]


def mcnemar_test(participants, before, after):
    """Chi-squared statistic of the clustered McNemar test, its degrees of freedom, and the P value."""
    d = pd.Series(np.asarray(after, float) - np.asarray(before, float)).groupby(np.asarray(participants)).mean()
    total = float((d ** 2).sum())
    value = float(d.sum() ** 2 / total) if total else float("nan")
    return value, 1, float(sps.chi2.sf(value, 1))


def weighted_quantiles(values, weights, q):
    """Quantiles of a sample in which value k occurs weights[:, k] times, one row per resample (type 7)."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], np.cumsum(weights[:, order], axis=1)
    n = w[:, -1]
    position = q * (n - 1)
    low, high = np.floor(position), np.ceil(position)
    pick = lambda target: v[np.array([np.searchsorted(row, t, side="right") for row, t in zip(w, target)])]  # noqa: E731
    a, b = pick(low), pick(high)
    return a + (b - a) * (position - low)


def participant_weights(frame, n_boot, seed=SEED):
    """Resampling counts per row: participants drawn with replacement within each cohort."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(frame)), np.int32)
    for _, index in frame.groupby("cohort", sort=True).indices.items():
        codes, names = pd.factorize(frame.participant.to_numpy()[index])
        k = len(names)
        counts = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)])
        out[:, index] = counts[:, codes]
    return out


def median(frame, column, n_boot=2000, q=0.5):
    d = frame[frame[column].notna()].reset_index(drop=True)
    v = d[column].to_numpy(float)
    if len(v) < 10:
        return {"n": len(v), "median": float(np.median(v)) if len(v) else np.nan}
    boot = weighted_quantiles(v, participant_weights(d, n_boot), q)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": len(v), "median": float(np.quantile(v, q)), "q1": float(np.quantile(v, 0.25)),
            "q3": float(np.quantile(v, 0.75)), "lo": float(lo), "hi": float(hi)}


def paired_median(frame, column, n_boot=2000, statistic=False):
    """Median of a paired difference with a participant-clustered signed-rank P value (zeros dropped)."""
    out = median(frame, column, n_boot)
    d = frame[frame[column].notna() & frame[column].ne(0)]
    signed = np.sign(d[column].to_numpy(float)) * sps.rankdata(d[column].abs())
    total = pd.Series(signed).groupby(d.participant.to_numpy()).sum()
    spread = float((total ** 2).sum())
    z = float(total.sum() / spread ** .5) if spread else float("nan")
    return tested(out, "z", z, float("nan"), float(2 * sps.norm.sf(abs(z))), statistic)


def median_difference(frame, column, group, n_boot=2000, statistic=False):
    """Median in the group minus median outside it, resampled together, and a clustered rank-sum P value."""
    d = frame[frame[column].notna()].reset_index(drop=True)
    g = d[group].to_numpy(bool)
    v = d[column].to_numpy(float)
    w = participant_weights(d, n_boot)
    boot = weighted_quantiles(v[g], w[:, g], 0.5) - weighted_quantiles(v[~g], w[:, ~g], 0.5)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    out = {"n_in": int(g.sum()), "n_out": int((~g).sum()), "median_in": float(np.median(v[g])),
           "median_out": float(np.median(v[~g])), "difference": float(np.median(v[g]) - np.median(v[~g])),
           "lo": float(lo), "hi": float(hi)}
    return tested(out, "t", *ranksum_test(v, g, d.participant), statistic)


def clustered_ranksum(values, group, participants):
    return ranksum_test(values, group, participants)[-1]


def ranksum_test(values, group, participants):
    """Regression of the midranks on group with a participant-clustered sandwich (CR1) standard error: t, its degrees of freedom, and P."""
    y = sps.rankdata(values)
    x = np.column_stack([np.ones(len(y)), np.asarray(group, float)])
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    score = pd.DataFrame(x * (y - x @ beta)[:, None]).groupby(np.asarray(participants)).sum().to_numpy()
    k, n = len(score), len(y)
    cover = bread @ (score.T @ score) @ bread * k / (k - 1) * (n - 1) / (n - 2)
    t = float(beta[1] / np.sqrt(cover[1, 1]))
    return t, k - 1, float(2 * sps.t.sf(abs(t), k - 1))


def rate_difference(frame, value, group, n_boot=N_BOOT, statistic=False):
    """Rate in the group minus the rate outside it, in points, standardized over cohorts.

    Each cohort's difference is weighted by its number of examinations, so case mix between cohorts does
    not enter. The P value is that of a cohort-adjusted logistic model with participant-clustered errors.
    """
    import statsmodels.api as sm
    d = frame.reset_index(drop=True)
    v, g = np.asarray(value, float), np.asarray(group, bool)
    w = participant_weights(d, n_boot)
    total, point = np.zeros(n_boot), 0.0
    for _, index in d.groupby("cohort", sort=True).indices.items():
        share, a, b = len(index) / len(d), index[g[index]], index[~g[index]]
        with np.errstate(invalid="ignore"):
            total += share * (w[:, a] @ v[a] / w[:, a].sum(axis=1) - w[:, b] @ v[b] / w[:, b].sum(axis=1))
        point += share * (v[a].mean() - v[b].mean())
    x = pd.concat([pd.get_dummies(d.cohort, dtype=float), pd.Series(g.astype(float), name="group")], axis=1)
    fit = sm.GLM(v, x, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.participant)[0]})
    empty = np.isnan(total)  # a resample in which one cohort has nobody on one side has no difference
    lo, hi = np.quantile(total[~empty], [0.025, 0.975]) if empty.mean() <= 0.01 else (np.nan, np.nan)  # else no interval
    odds = np.exp([fit.params["group"], *fit.conf_int().loc["group"]])
    out = {"n_in": int(g.sum()), "n_out": int((~g).sum()), "pct_in": 100 * v[g].mean(), "pct_out": 100 * v[~g].mean(),
           "difference": 100 * point, "lo": 100 * lo, "hi": 100 * hi, "odds_ratio": float(odds[0]),
           "or_lo": float(odds[1]), "or_hi": float(odds[2])}
    return tested(out, "z", fit.tvalues["group"], float("nan"), float(fit.pvalues["group"]), statistic)


def holm(p_values):
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out.tolist()
