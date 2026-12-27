"""Averages across trials and flies, and paired tests."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

NAN = float("nan")


def nanmean(a, axis=None):
    """np.nanmean without the warning for an all-NaN slice (which stays NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def mean_sem(rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise mean, SEM (sample SD / sqrt n) and n of a 2-D array, ignoring NaN."""
    a = np.atleast_2d(np.asarray(rows, dtype=float))
    n = np.isfinite(a).sum(axis=0).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(a, axis=0)
        sem = np.nanstd(a, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    sem[~np.isfinite(sem)] = NAN
    return mean, sem, n


def unit_means(rows, fly, trial, unit: str = "fly") -> tuple[np.ndarray, list]:
    """Average rows hierarchically: the rows of one trial first, then (unit = 'fly') the trials of
    one fly. Returns one row per unit and the unit names. NaN is ignored at each level."""
    frame = pd.DataFrame(np.atleast_2d(np.asarray(rows, dtype=float)))
    frame.insert(0, "_trial", list(trial))
    frame.insert(0, "_fly", list(fly))
    per_trial = frame.groupby(["_fly", "_trial"], sort=True).mean()
    if unit == "trial":
        return per_trial.to_numpy(), [t for _, t in per_trial.index]
    per_fly = per_trial.groupby(level="_fly", sort=True).mean()
    return per_fly.to_numpy(), list(per_fly.index)


def paired(a, b, min_pairs: int = 5) -> dict:
    """Paired comparison of a and b (same units, pairs with a missing value dropped):
    means, the difference b - a with SEM, 95 % CI and Cohen's dz, a paired t test, a Wilcoxon
    signed-rank test (exact up to 25 pairs) and a Shapiro-Wilk test of the differences.
    Tests are left empty below `min_pairs`."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, n = a[ok], b[ok], int(ok.sum())
    d = b - a
    sem = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else NAN
    out = {"n": n, "mean_a": float(a.mean()) if n else NAN, "sem_a": sem(a), "mean_b": float(b.mean()) if n else NAN,
           "sem_b": sem(b), "mean_diff": float(d.mean()) if n else NAN, "sem_diff": sem(d), "ci95_low": NAN, "ci95_high": NAN,
           "cohen_dz": NAN, "t_stat": NAN, "t_p": NAN, "wilcoxon_stat": NAN, "wilcoxon_p": NAN, "shapiro_p": NAN}
    if n > 1:
        half = stats.t.ppf(0.975, df=n - 1) * out["sem_diff"]
        out.update(ci95_low=out["mean_diff"] - half, ci95_high=out["mean_diff"] + half)
        if np.std(d, ddof=1) > 0:
            out["cohen_dz"] = float(d.mean() / np.std(d, ddof=1))
    if n >= max(min_pairs, 2) and np.any(d != 0):
        t = stats.ttest_rel(b, a)
        out.update(t_stat=float(t.statistic), t_p=float(t.pvalue))
        try:
            w = stats.wilcoxon(b, a, zero_method="wilcox", alternative="two-sided", method="exact" if n <= 25 else "auto")
            out.update(wilcoxon_stat=float(w.statistic), wilcoxon_p=float(w.pvalue))
        except ValueError:
            pass
        if n >= 3:
            out["shapiro_p"] = float(stats.shapiro(d).pvalue)
    return out


def plural(unit: str) -> str:
    return {"fly": "flies"}.get(unit, unit + "s")


def stars(p) -> str:
    if p is None or not np.isfinite(p):
        return "n.s."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
