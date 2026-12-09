"""Leakage-aware split protocols. All splits operate on row indices BEFORE any fitted preprocessing,
resampling or windowing (rules 5-8 of the execution rules)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ..config import get_logger

log = get_logger("rxids.splits")


def _check(name: str, y: np.ndarray, parts: dict[str, np.ndarray], min_attack: int) -> dict:
    rep = {"protocol": name}
    for k, idx in parts.items():
        rep[f"n_{k}"] = int(len(idx))
        rep[f"attack_{k}"] = int(y[idx].sum())
        rep[f"attack_frac_{k}"] = float(y[idx].mean()) if len(idx) else float("nan")
    rep["valid"] = all(rep[f"attack_{k}"] >= min_attack and rep[f"n_{k}"] - rep[f"attack_{k}"] >= min_attack for k in parts)
    if not rep["valid"]:
        log.warning("split %s violates min_attack=%d: %s", name, min_attack, rep)
    return rep


def row_hash(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X.round(6), index=False).values


def random_split(y, val=0.15, test=0.15, seed=0):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=val / (1 - test), stratify=y[tr], random_state=seed)
    return {"train": tr, "val": va, "test": te}


def dedup_random_split(X: pd.DataFrame, y, val=0.15, test=0.15, seed=0):
    """Remove exact duplicate (features, label) rows, then split; finally purge from val/test any feature
    vector that also occurs in train (with any label)."""
    h = row_hash(X)
    key = pd.Series(h).astype(str) + "_" + pd.Series(y).astype(str)
    keep = ~key.duplicated().values
    idx = np.where(keep)[0]
    tr, te = train_test_split(idx, test_size=test, stratify=y[idx], random_state=seed)
    tr, va = train_test_split(tr, test_size=val / (1 - test), stratify=y[tr], random_state=seed)
    train_h = set(h[tr])
    va = va[[x not in train_h for x in h[va]]]
    te = te[[x not in train_h for x in h[te]]]
    return {"train": tr, "val": va, "test": te}


def temporal_split(ts: np.ndarray, val=0.15, test=0.15):
    order = np.argsort(np.nan_to_num(ts, nan=np.inf), kind="stable")
    n = len(order)
    a, b = int(n * (1 - val - test)), int(n * (1 - test))
    return {"train": order[:a], "val": order[a:b], "test": order[b:]}


def group_split(groups: np.ndarray, y, val=0.15, test=0.15, seed=0, tries=50, min_attack=1):
    """Group-disjoint split (host, session or day). Retries seeds until every part holds both classes."""
    idx = np.arange(len(y))
    best = None
    for k in range(tries):
        g1 = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed + k)
        tr, te = next(g1.split(idx, y, groups))
        g2 = GroupShuffleSplit(n_splits=1, test_size=val / (1 - test), random_state=seed + k)
        a, b = next(g2.split(tr, y[tr], groups[tr]))
        parts = {"train": tr[a], "val": tr[b], "test": te}
        ok = all(y[p].sum() >= min_attack and (len(p) - y[p].sum()) >= min_attack for p in parts.values())
        if ok:
            return parts
        best = parts
    log.warning("group split could not place both classes in every part after %d tries", tries)
    return best


def five_tuple(meta: pd.DataFrame) -> np.ndarray:
    cols = ["src_ip", "dst_ip", "src_port", "dst_port", "proto"]
    s = meta[cols].astype(str).agg("|".join, axis=1)
    return s.map(lambda v: hashlib.md5(v.encode()).hexdigest()[:12]).values


def make_split(protocol: str, meta: pd.DataFrame, X: pd.DataFrame, cfg: dict, seed: int = 0):
    y = meta["label"].values.astype(int)
    sc = cfg["splits"]
    val, test, mina = sc["val_fraction"], sc["test_fraction"], sc["min_attack_per_split"]
    if protocol == "random":
        parts = random_split(y, val, test, seed)
    elif protocol == "dedup_random":
        parts = dedup_random_split(X, y, val, test, seed)
    elif protocol == "temporal":
        if meta["ts"].isna().all():
            raise ValueError("temporal split requested but no timestamps")
        parts = {}
        # per-dataset chronological cut so that every corpus contributes to every partition
        for _, g in meta.groupby("dataset"):
            p = temporal_split(g["ts"].values, val, test)
            for k, v in p.items():
                parts.setdefault(k, []).append(g.index.values[v])
        parts = {k: np.concatenate(v) for k, v in parts.items()}
    elif protocol == "host_disjoint":
        parts = group_split(meta["src_ip"].astype(str).values, y, val, test, seed, min_attack=mina)
    elif protocol == "session_disjoint":
        parts = group_split(five_tuple(meta), y, val, test, seed, min_attack=mina)
    elif protocol == "day":
        day = pd.to_datetime(meta["ts"], unit="ms", errors="coerce").dt.date.astype(str).values
        parts = group_split(day, y, val, test, seed, min_attack=mina)
    else:
        raise ValueError(protocol)
    return parts, _check(protocol, y, parts, mina)
