"""Detection metrics, threshold selection on validation, attack-family recall and cluster bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def detection_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    m = {
        "n": int(len(y)), "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn), "threshold": float(thr),
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "macro_f1": f1_score(y, yhat, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, yhat, average="weighted", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, yhat) if len(np.unique(y)) > 1 else np.nan,
        "specificity": tn / max(tn + fp, 1), "fpr": fp / max(tn + fp, 1), "fnr": fn / max(fn + tp, 1),
        "mcc": matthews_corrcoef(y, yhat) if len(np.unique(yhat)) > 1 and len(np.unique(y)) > 1 else 0.0,
    }
    if len(np.unique(y)) > 1:
        m["roc_auc"] = roc_auc_score(y, p)
        m["pr_auc"] = average_precision_score(y, p)
    else:
        m["roc_auc"] = m["pr_auc"] = np.nan
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def select_threshold(y_val: np.ndarray, p_val: np.ndarray, rule: str = "f1", fpr_max: float = 0.01) -> float:
    """Chosen on VALIDATION data only. rule: f1 | fixed | fpr (largest recall with FPR <= fpr_max)."""
    if rule == "fixed":
        return 0.5
    grid = np.unique(np.quantile(p_val, np.linspace(0, 1, 501)))
    best, bt = -1, 0.5
    for t in grid:
        yh = p_val >= t
        if rule == "f1":
            s = f1_score(y_val, yh, zero_division=0)
        else:
            fp = np.sum(yh & (y_val == 0)) / max(np.sum(y_val == 0), 1)
            s = recall_score(y_val, yh, zero_division=0) if fp <= fpr_max else -1
        if s > best:
            best, bt = s, float(t)
    return bt


def family_recall(y: np.ndarray, p: np.ndarray, family: np.ndarray, thr: float) -> pd.DataFrame:
    """Per attack-family recall (detection rate) and support. Valid for a binary detector because
    every window of a family is a positive; family precision is NOT defined for a binary detector."""
    rows = []
    for f in pd.unique(family[y == 1]):
        m = (family == f) & (y == 1)
        rows.append({"family": f, "support": int(m.sum()), "recall": float((p[m] >= thr).mean())})
    m0 = y == 0
    rows.append({"family": "Benign (specificity)", "support": int(m0.sum()), "recall": float((p[m0] < thr).mean())})
    return pd.DataFrame(rows).sort_values("support", ascending=False)


def cluster_bootstrap_ci(y, p, thr, metric: str, clusters: np.ndarray | None = None, n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI. Resamples clusters (host/session/day) when given, otherwise rows."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    if clusters is None:
        clusters = np.arange(len(y))
    uc, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uc))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uc), len(uc))
        idx = np.concatenate([members[k] for k in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(detection_metrics(y[idx], p[idx], thr)[metric])
    point = detection_metrics(y, p, thr)[metric]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def fast_bootstrap_ci(y, p, thr, clusters=None, n_boot: int = 500, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CIs of MCC, F1, recall and FPR from per-cluster confusion counts (clusters = rows if
    None). Equivalent to resampling clusters with replacement, but O(n_boot x n_clusters)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int); yh = (np.asarray(p) >= thr).astype(int)
    if clusters is None:
        clusters = np.arange(len(y))
    _, inv = np.unique(clusters, return_inverse=True)
    k = inv.max() + 1
    C = np.stack([np.bincount(inv, weights=(y == a) & (yh == b), minlength=k) for a, b in ((1, 1), (0, 1), (0, 0), (1, 0))], 1)
    def m(c):
        tp, fp, tn, fn = c.T
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"mcc": np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0),
                "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1), "recall": tp / np.maximum(tp + fn, 1),
                "fpr": fp / np.maximum(fp + tn, 1)}
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)])   # n_boot x k
    WC = W @ C
    WC = WC[((WC[:, 0] + WC[:, 3]) > 0) & ((WC[:, 1] + WC[:, 2]) > 0)]   # skip resamples with a single class
    boot = m(WC); point = m(C.sum(0, keepdims=True))
    return {key: (float(point[key][0]), *map(float, np.percentile(boot[key], [100 * alpha / 2, 100 * (1 - alpha / 2)])))
            for key in boot}
