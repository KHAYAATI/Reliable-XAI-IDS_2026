"""C4 support: calibration (temperature scaling fitted on validation), uncertainty scores,
split-conformal prediction sets and selective prediction (risk-coverage)."""
from __future__ import annotations

import numpy as np

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
import torch


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


class TemperatureScaler:
    """Temperature scaling (Guo et al., 2017) fitted on VALIDATION logits by minimising the negative
    log-likelihood over a bounded log-spaced grid T in [0.05, 20] (robust to degenerate logits)."""

    def fit(self, logits_val: np.ndarray, y_val: np.ndarray, grid: int = 400):
        z = np.asarray(logits_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)
        best, bt = np.inf, 1.0
        for T in np.logspace(np.log10(0.05), np.log10(20), grid):
            p = np.clip(sigmoid(z / T), 1e-7, 1 - 1e-7)
            nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            if np.isfinite(nll) and nll < best:
                best, bt = nll, T
        self.T = float(bt)
        return self

    def transform(self, logits):
        return sigmoid(np.asarray(logits) / self.T)


def ece(y, p, n_bins: int = 15) -> float:
    y, p = np.asarray(y), np.asarray(p)
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def entropy(p) -> np.ndarray:
    p = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def ensemble_stats(prob_matrix: np.ndarray) -> dict:
    """prob_matrix (M, n): members' probabilities. Returns mean, total and epistemic uncertainty."""
    mean = prob_matrix.mean(0)
    total = entropy(mean)
    aleatoric = entropy(prob_matrix).mean(0)
    return {"p": mean, "total": total, "epistemic": total - aleatoric, "std": prob_matrix.std(0)}


def mc_dropout(model, X: np.ndarray, device, passes: int = 20, batch: int = 4096) -> np.ndarray:
    model.train()  # enables dropout; BatchNorm layers are put back to eval
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    out = []
    with torch.no_grad():
        for _ in range(passes):
            out.append(np.concatenate([torch.sigmoid(model(torch.as_tensor(X[i:i + batch], device=device))).cpu().numpy()
                                       for i in range(0, len(X), batch)]))
    model.eval()
    return np.stack(out)


class SplitConformal:
    """Binary split-conformal (LAC score 1 - p_true) calibrated on a held-out calibration split."""

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.05):
        s = 1 - np.where(y_cal == 1, p_cal, 1 - p_cal)
        n = len(s)
        self.q = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
        return self

    def predict_set(self, p: np.ndarray) -> np.ndarray:
        """Returns (n,2) boolean membership for classes {0,1}."""
        # class 0 has score 1-(1-p)=p ; class 1 has score 1-p
        return np.stack([p <= self.q, (1 - p) <= self.q], 1)


def conformal_summary(sets: np.ndarray, y: np.ndarray) -> dict:
    cover = sets[np.arange(len(y)), y.astype(int)]
    size = sets.sum(1)
    return {"coverage": float(cover.mean()), "avg_set_size": float(size.mean()),
            "ambiguous_frac": float((size == 2).mean()), "empty_frac": float((size == 0).mean())}


def risk_coverage(y, p, score, thr: float = 0.5, n_points: int = 50):
    """Selective prediction: keep the most confident (lowest ``score``) fraction; report error rate."""
    order = np.argsort(score)
    err = ((p[order] >= thr).astype(int) != np.asarray(y)[order]).astype(float)
    cov = np.linspace(0.02, 1.0, n_points)
    risk = [err[: max(1, int(c * len(err)))].mean() for c in cov]
    aurc = float(_trapz(risk, cov))
    return cov, np.array(risk), aurc
