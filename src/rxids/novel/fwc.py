"""Faithfulness-Weighted Consensus (FWC).

The rejected manuscript averaged four min-max-normalised attribution vectors with equal weights. FWC
instead (i) converts every method's scores to rank scores, which removes scale effects, and (ii) weights
each method by its *measured* faithfulness on validation alerts:

    g_m   = AUC_del(random) - AUC_del(m)        (deletion gain over the random ranking, kNN-conditional operator)
    w_m   = max(g_m, 0) / sum_j max(g_j, 0)     (methods no better than random get zero weight)
    s_j   = sum_m w_m * r_mj ,  r_mj = rank of feature j under method m, scaled to [0, 1]

If no method beats random, FWC falls back to equal weights and reports it. Weights are estimated on
validation alerts and frozen before the test alerts are explained.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def rank_scores(S: np.ndarray) -> np.ndarray:
    """(n, d) importance -> (n, d) rank scores in [0, 1] (1 = most important)."""
    R = np.apply_along_axis(rankdata, 1, S)
    return (R - 1) / max(S.shape[1] - 1, 1)


def fit_weights(gains: dict[str, float]) -> tuple[dict[str, float], bool]:
    pos = {m: max(g, 0.0) for m, g in gains.items() if m != "random"}
    tot = sum(pos.values())
    if tot <= 0:
        k = len(pos)
        return {m: 1.0 / k for m in pos}, True
    return {m: v / tot for m, v in pos.items()}, False


def consensus(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(w * rank_scores(scores[m]) for m, w in weights.items() if w > 0)


def equal_minmax_consensus(scores: dict[str, np.ndarray], methods) -> np.ndarray:
    """The rejected manuscript's rule (Eq. 19-20): per-sample min-max normalisation, equal weights."""
    out = 0
    for m in methods:
        S = scores[m]
        mn, mx = S.min(1, keepdims=True), S.max(1, keepdims=True)
        out = out + (S - mn) / (mx - mn + 1e-8)
    return out / len(methods)
