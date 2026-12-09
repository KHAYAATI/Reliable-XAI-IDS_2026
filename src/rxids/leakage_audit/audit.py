"""C1 - Leakage-Audited Cross-Corpus Evaluation (LACCE): automated leakage and shortcut audit.

Every check returns numbers computed on the data; the report never asserts "leakage-free".
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

from ..data.splits import row_hash, five_tuple

ID_PATTERNS = re.compile(r"(ip|addr|port|flow.?id|timestamp|time|_id$|query_id|start|end_milli)", re.I)


def exact_duplicates(X: pd.DataFrame, y: np.ndarray) -> dict:
    h = pd.Series(row_hash(X))
    dup = h.duplicated(keep=False)
    conflict = pd.DataFrame({"h": h, "y": y})[dup].groupby("h")["y"].nunique()
    return {"n_rows": int(len(h)), "dup_rows": int(dup.sum()), "dup_frac": float(dup.mean()),
            "conflicting_label_groups": int((conflict > 1).sum())}


def cross_split_overlap(X: pd.DataFrame, parts: dict) -> dict:
    h = row_hash(X)
    tr = set(h[parts["train"]])
    return {f"{k}_rows_identical_to_train_frac": float(np.mean([v in tr for v in h[idx]])) if len(idx) else 0.0
            for k, idx in parts.items() if k != "train"}


def near_duplicates(Z: np.ndarray, parts: dict, n_sample: int = 5000, seed: int = 0) -> dict:
    """Nearest-train-neighbour distance of test rows vs. train-to-train baseline (standardised space)."""
    rng = np.random.default_rng(seed)
    tr = Z[parts["train"]]
    tr_s = tr[rng.choice(len(tr), min(len(tr), 50000), replace=False)]
    nn = NearestNeighbors(n_neighbors=2).fit(tr_s)
    te = Z[parts["test"]]
    te = te[rng.choice(len(te), min(len(te), n_sample), replace=False)]
    d_te = nn.kneighbors(te, n_neighbors=1)[0][:, 0]
    q = tr_s[rng.choice(len(tr_s), min(len(tr_s), n_sample), replace=False)]
    d_tr = nn.kneighbors(q, n_neighbors=2)[0][:, 1]
    thr = 1e-3
    return {"test_near_dup_frac(d<1e-3)": float(np.mean(d_te < thr)),
            "test_nn_dist_median": float(np.median(d_te)), "train_nn_dist_median": float(np.median(d_tr))}


def group_overlap(meta: pd.DataFrame, parts: dict) -> dict:
    out = {}
    keys = {"host": meta["src_ip"].astype(str).values, "session": five_tuple(meta)}
    if meta["ts"].notna().any():
        keys["day"] = pd.to_datetime(meta["ts"], unit="ms", errors="coerce").dt.date.astype(str).values
    for name, g in keys.items():
        tr = set(g[parts["train"]])
        te = g[parts["test"]]
        out[f"test_rows_sharing_{name}_with_train_frac"] = float(np.mean([v in tr for v in te]))
    return out


def temporal_leakage(meta: pd.DataFrame, parts: dict) -> dict:
    ts = meta["ts"].values
    if np.isnan(ts).all():
        return {"temporal_check": "no timestamps"}
    t_test_min = np.nanmin(ts[parts["test"]])
    return {"train_rows_after_first_test_ts_frac": float(np.nanmean(ts[parts["train"]] > t_test_min))}


def single_feature_shortcuts(X: pd.DataFrame, y: np.ndarray, parts: dict, max_depth: int = 2,
                             auc_flag: float = 0.95) -> pd.DataFrame:
    """For each feature alone: depth-2 tree fitted on train, ROC-AUC on test."""
    rows = []
    tr, te = parts["train"], parts["test"]
    for c in X.columns:
        x = pd.to_numeric(X[c], errors="coerce").fillna(-1).values.reshape(-1, 1)
        if np.unique(x[tr]).size < 2:
            continue
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(x[tr], y[tr])
        try:
            auc = roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1])
        except ValueError:
            auc = np.nan
        rows.append({"feature": c, "test_auc_single_feature": auc,
                     "looks_like_identifier": bool(ID_PATTERNS.search(c)), "flag": bool(auc >= auc_flag)})
    return pd.DataFrame(rows).sort_values("test_auc_single_feature", ascending=False)


def domain_separability(Z: np.ndarray, domain: np.ndarray, seed: int = 0) -> float:
    """ROC-AUC (one-vs-rest macro) of a shallow tree predicting the source dataset from features.
    High values indicate strong dataset-specific signatures (a shift/shortcut risk for merged corpora)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    a, b = train_test_split(np.arange(len(domain)), test_size=0.3, stratify=domain, random_state=seed)
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=seed).fit(Z[a], domain[a])
    p = clf.predict_proba(Z[b])
    if p.shape[1] == 2:
        return float(roc_auc_score(domain[b] == clf.classes_[1], p[:, 1]))
    return float(roc_auc_score(domain[b], p, multi_class="ovr"))


def cross_corpus_overlap(frames: dict[str, pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    hs = {k: set(row_hash(v[cols])) for k, v in frames.items()}
    names = list(hs)
    M = pd.DataFrame(0.0, index=names, columns=names)
    for a in names:
        for b in names:
            M.loc[a, b] = len(hs[a] & hs[b]) / max(1, len(hs[a]))
    return M


def full_audit(meta: pd.DataFrame, X: pd.DataFrame, Z: np.ndarray, parts: dict) -> dict:
    y = meta["label"].values.astype(int)
    rep = {"exact_duplicates": exact_duplicates(X, y), "cross_split_overlap": cross_split_overlap(X, parts),
           "near_duplicates": near_duplicates(Z, parts), "group_overlap": group_overlap(meta, parts),
           "temporal": temporal_leakage(meta, parts),
           "preprocessing": "scaler/imputer/encoder fitted on train indices only (by construction, rxids.data.preprocessing)",
           "resampling": "applied inside training partition only (rxids.training.imbalance)"}
    if meta["dataset"].nunique() > 1:
        rep["domain_separability_auc"] = domain_separability(Z, meta["dataset"].values)
    return rep


def flatten(rep: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in rep.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out
