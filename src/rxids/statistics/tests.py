"""Paired statistical tests, effect sizes and multiple-comparison corrections."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(~a_ok & b_ok))  # A wrong, B correct
    c = int(np.sum(a_ok & ~b_ok))  # A correct, B wrong
    n = b + c
    p_exact = float(stats.binomtest(min(b, c), n, 0.5).pvalue) if n else 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"b_A_wrong_B_right": b, "c_A_right_B_wrong": c, "chi2_cc": chi2,
            "p_asymptotic": float(stats.chi2.sf(chi2, 1)), "p_exact": p_exact}


def paired_bootstrap(y, p_a, p_b, metric_fn, n_boot=2000, clusters=None, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    if clusters is None:
        clusters = np.arange(len(y))
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uc))]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uc), len(uc))])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(metric_fn(y[idx], p_a[idx]) - metric_fn(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    d0 = metric_fn(y, p_a) - metric_fn(y, p_b)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(d0), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "p_bootstrap": float(min(1.0, p))}


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None]).sum()
    lt = (a[:, None] < b[None]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def wilcoxon_paired(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return {"stat": 0.0, "p": 1.0, "cliffs_delta": 0.0, "n": len(a)}
    r = stats.wilcoxon(a, b, zero_method="wilcox")
    return {"stat": float(r.statistic), "p": float(r.pvalue), "cliffs_delta": cliffs_delta(a, b), "n": len(a)}


def holm(pvals: list[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m, running = len(p), 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * p[i])
        adj[i] = min(1.0, running)
    return adj


def friedman_nemenyi(scores: pd.DataFrame) -> dict:
    """scores: rows = blocks (seeds or datasets), columns = models. Higher is better."""
    stat, p = stats.friedmanchisquare(*[scores[c].values for c in scores.columns])
    ranks = scores.rank(axis=1, ascending=False).mean()
    k, n = scores.shape[1], scores.shape[0]
    q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}  # Demsar 2006, alpha=.05
    cd = q_alpha.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
    return {"friedman_stat": float(stat), "p": float(p), "mean_ranks": ranks.to_dict(), "nemenyi_cd": float(cd)}


def pairwise_wilcoxon_holm(scores: pd.DataFrame, reference: str | None = None) -> pd.DataFrame:
    cols = list(scores.columns)
    pairs = [(reference, c) for c in cols if c != reference] if reference else list(itertools.combinations(cols, 2))
    rows = [{"a": a, "b": b, **wilcoxon_paired(scores[a], scores[b])} for a, b in pairs]
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].tolist())
    return df


def summary(values) -> dict:
    v = np.asarray(values, float)
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    t = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if n > 1 else 0.0, "median": float(np.median(v)),
            "ci95_low": float(v.mean() - t * se) if n > 1 else np.nan, "ci95_high": float(v.mean() + t * se) if n > 1 else np.nan, "n": n}


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2


def delong(y, *scores):
    """Fast DeLong (Sun & Xu 2014): AUCs, their covariance, 95% CIs and the paired two-sided p value for
    the first two scores. y in {0,1}."""
    from scipy.stats import norm
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    m, n = len(pos), len(neg)
    S = np.vstack([np.asarray(s, float) for s in scores])
    k = len(S)
    tx = np.vstack([_midrank(s[pos]) for s in S]); ty = np.vstack([_midrank(s[neg]) for s in S])
    tz = np.vstack([_midrank(np.r_[s[pos], s[neg]]) for s in S])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01) / m + np.cov(v10) / n)
    se = np.sqrt(np.diag(cov))
    out = {"auc": auc, "ci_low": np.clip(auc - 1.959964 * se, 0, 1), "ci_high": np.clip(auc + 1.959964 * se, 0, 1)}
    if k >= 2:
        var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        z = (auc[0] - auc[1]) / np.sqrt(max(var, 1e-300))
        out["p_paired"] = float(2 * norm.sf(abs(z)))
    return out
