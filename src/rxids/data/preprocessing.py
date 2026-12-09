"""Train-only fitted preprocessing (imputation, log transform, standardisation, categorical one-hot)
and leakage-safe windowing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Preprocessor:
    categorical: list[str] = field(default_factory=list)
    log1p: bool = True
    max_categories: int = 16
    eps: float = 1e-8

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.num_cols = [c for c in X.columns if c not in self.categorical]
        self.cat_cols = [c for c in X.columns if c in self.categorical]
        Xn = X[self.num_cols].astype(float)
        self.median = Xn.median()
        Xn = Xn.fillna(self.median)
        self.log_cols = [c for c in self.num_cols if self.log1p and Xn[c].min() >= 0 and Xn[c].max() > 1000]
        Xn = self._log(Xn)
        self.mu, self.sd = Xn.mean(), Xn.std(ddof=0)
        self.levels = {c: X[c].astype(str).value_counts().index[: self.max_categories].tolist() for c in self.cat_cols}
        self.feature_names = list(self.num_cols) + [f"{c}={v}" for c in self.cat_cols for v in self.levels[c]]
        return self

    def _log(self, Xn):
        Xn = Xn.copy()
        for c in self.log_cols:
            Xn[c] = np.log1p(Xn[c].clip(lower=0))
        return Xn

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xn = self._log(X[self.num_cols].astype(float).fillna(self.median))
        Z = ((Xn - self.mu) / (self.sd + self.eps)).values
        oh = [(np.asarray(X[c].astype(str), dtype=object)[:, None] == np.array(self.levels[c], dtype=object)[None, :]).astype(float)
              for c in self.cat_cols]
        Z = np.hstack([Z] + oh) if oh else Z
        return np.nan_to_num(Z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def build_windows(Z: np.ndarray, meta: pd.DataFrame, T: int, stride: int | None = None,
                  group_col: str = "src_ip", label_rule: str = "any"):
    """Group flows (within ONE partition) by ``group_col``, order by time and cut windows of length T.

    Must be called separately on train / val / test so that no window spans two partitions.
    Groups shorter than T are left-padded by repeating their first flow; the number of padded windows is
    returned so that it can be reported.
    Returns X (m,T,d), y (m,), group (m,), last_idx (m,) positions in ``meta``, n_padded.
    """
    stride = stride or T
    y = meta["label"].values.astype(int)
    if T == 1:
        return Z[:, None, :], y, meta[group_col].astype(str).values if group_col in meta else np.zeros(len(y)), np.arange(len(y)), 0
    g = meta[group_col].astype(str).values if group_col in meta and meta[group_col].notna().any() else np.zeros(len(y)).astype(str)
    ts = meta["ts"].fillna(0).values
    order = np.lexsort((ts, g))
    Xs, ys, gs, last, padded = [], [], [], [], 0
    gsorted = g[order]
    bounds = np.flatnonzero(np.r_[True, gsorted[1:] != gsorted[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        if len(idx) < T:
            idx = np.r_[np.repeat(idx[0], T - len(idx)), idx]
            padded += 1
            starts = [0]
        else:
            starts = range(0, len(idx) - T + 1, stride)
        for s in starts:
            w = idx[s:s + T]
            Xs.append(Z[w])
            lab = y[w]
            ys.append(int(lab.any()) if label_rule == "any" else int(lab[-1]) if label_rule == "last" else int(lab.mean() >= 0.5))
            gs.append(g[w[-1]])
            last.append(w[-1])
    return np.stack(Xs).astype(np.float32), np.array(ys), np.array(gs), np.array(last), padded
