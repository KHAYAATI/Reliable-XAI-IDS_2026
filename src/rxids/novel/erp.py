"""Explanation-Reliability Predictor (ERP).

A small logistic model that predicts, from quantities available at alert time, whether the fast
explanation of an alert is unreliable (label from ``cer.unreliable_labels``). Features:
  entropy        predictive entropy of the ensemble mean
  ens_std        standard deviation of ensemble members' probabilities
  margin         |p - threshold|
  ood_knn        distance to the k-th nearest training window (standardised space), log scale
  att_entropy    entropy of the normalised fast attribution vector (diffuse explanations)
  ig_gap         Integrated-Gradients completeness gap |sum_j IG_j - (f(x) - f(baseline))|
Trained on validation alerts only; evaluated on test alerts.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["entropy", "ens_std", "margin", "ood_knn", "att_entropy", "ig_gap"]


def attribution_entropy(S: np.ndarray) -> np.ndarray:
    P = np.abs(S) / (np.abs(S).sum(1, keepdims=True) + 1e-12)
    return -(P * np.log(P + 1e-12)).sum(1)


class KNNDistance:
    def __init__(self, train_flat: np.ndarray, k: int = 10, max_ref: int = 20000, seed: int = 0):
        rng = np.random.default_rng(seed)
        ref = train_flat[rng.choice(len(train_flat), min(max_ref, len(train_flat)), replace=False)]
        self.nn, self.k = NearestNeighbors(n_neighbors=k).fit(ref), k

    def __call__(self, X_flat):
        return np.log1p(self.nn.kneighbors(X_flat)[0][:, -1])


def build_features(p, ens_std, thr, ood, S_fast, ig_signed, f_x, f_base) -> np.ndarray:
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    gap = np.abs(ig_signed.sum(1) - (f_x - f_base))
    return np.c_[ent, ens_std, np.abs(p - thr), ood, attribution_entropy(S_fast), gap]


def fit(F, z, seed=0):
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)).fit(F, z)
