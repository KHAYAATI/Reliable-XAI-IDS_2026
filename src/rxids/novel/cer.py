"""Conformal Explanation Routing (CER).

Setting. Each alert i receives a score s_i (predictive uncertainty or the ERP probability) and, on
calibration data, a label z_i in {0,1} saying whether its *fast* explanation would be unreliable
(definition in ``unreliable_labels``). A routing threshold lambda sends alert i to the fast tier when
s_i < lambda and to the full multi-method tier otherwise.

Loss.  L_i(lambda) = 1{s_i < lambda} * z_i  in [0, 1], non-decreasing in lambda.
Risk.  R(lambda) = E[L(lambda)] = P(alert routed to the fast tier AND its fast explanation unreliable).

Calibration (conformal risk control, Angelopoulos et al.). With n exchangeable calibration alerts,
    lambda_hat = max{ lambda in Lambda : (n * Rhat_n(lambda) + 1) / (n + 1) <= alpha }
guarantees E[L_{n+1}(lambda_hat)] <= alpha for a new exchangeable alert, because L is bounded by 1 and
monotone in lambda (the usual statement for non-increasing losses applies to lambda' = -lambda).
Among the admissible thresholds we take the largest, which maximises the share of cheap explanations.
The guarantee is marginal (over calibration draws), not conditional on an alert.
"""
from __future__ import annotations

import numpy as np


def calibrate(scores: np.ndarray, z: np.ndarray, alpha: float) -> dict:
    s, z = np.asarray(scores, float), np.asarray(z, int)
    n = len(s)
    grid = np.r_[-np.inf, np.sort(np.unique(s)), np.inf]
    best = -np.inf
    for lam in grid:
        risk = np.mean((s < lam) & (z == 1))
        if (n * risk + 1) / (n + 1) <= alpha:
            best = lam
    return {"lambda": float(best), "alpha": alpha, "n_cal": n,
            "cal_fast_share": float(np.mean(s < best)), "cal_risk": float(np.mean((s < best) & (z == 1)))}


def evaluate(scores, z, lam) -> dict:
    s, z = np.asarray(scores, float), np.asarray(z, int)
    fast = s < lam
    return {"risk_joint": float(np.mean(fast & (z == 1))), "fast_share": float(fast.mean()),
            "unreliable_given_fast": float(z[fast].mean()) if fast.any() else 0.0,
            "unreliable_routed_full": float((~fast & (z == 1)).sum() / max((z == 1).sum(), 1))}


def repeated_validity(scores, z, alpha, n_rep=500, cal_frac=0.5, seed=0) -> dict:
    """Empirical check of the guarantee: random calibration/test splits of the same alert pool."""
    rng = np.random.default_rng(seed)
    s, z = np.asarray(scores), np.asarray(z)
    risks, fast = [], []
    for _ in range(n_rep):
        p = rng.permutation(len(s))
        c, t = p[: int(cal_frac * len(s))], p[int(cal_frac * len(s)):]
        lam = calibrate(s[c], z[c], alpha)["lambda"]
        e = evaluate(s[t], z[t], lam)
        risks.append(e["risk_joint"]); fast.append(e["fast_share"])
    risks = np.array(risks)
    return {"alpha": alpha, "mean_test_risk": float(risks.mean()), "q95_test_risk": float(np.quantile(risks, 0.95)),
            "mean_fast_share": float(np.mean(fast)), "n_rep": n_rep}


def unreliable_labels(S_fast: np.ndarray, S_full: np.ndarray, gain_full: np.ndarray, k: int = 5, jaccard_min: float = 0.5):
    """z_i = 1 if the fast top-k overlaps the full consensus top-k by less than ``jaccard_min`` (the fast
    explanation would point the analyst elsewhere) OR the full consensus is not more faithful than a
    random ranking for that alert (gain <= 0)."""
    jac = []
    for a, b in zip(S_fast, S_full):
        A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        jac.append(len(A & B) / len(A | B))
    jac = np.array(jac)
    return ((jac < jaccard_min) | (np.asarray(gain_full) <= 0)).astype(int), jac
