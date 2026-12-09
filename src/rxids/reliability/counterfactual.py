"""C3 support: constrained counterfactual explanations and their validation.

A counterfactual is a minimally changed window classified as benign. We report validity, sparsity,
proximity, plausibility (distance to benign training data / isolation-forest score) and a
dependency-violation ratio: how much the counterfactual breaks the linear dependency structure learned
on benign training windows. A high ratio marks a *mathematical* perturbation that would not correspond
to a realisable network-level intervention.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors


class DependencyModel:
    """Per-feature ridge regressions x_j ~ x_{-j} fitted on benign training flows (last time step)."""

    def fit(self, B: np.ndarray, alpha: float = 1.0):
        self.models, d = [], B.shape[1]
        self.res_sd = np.zeros(d)
        for j in range(d):
            Xo = np.delete(B, j, 1)
            m = Ridge(alpha=alpha).fit(Xo, B[:, j])
            self.models.append(m)
            self.res_sd[j] = np.std(B[:, j] - m.predict(Xo)) + 1e-6
        return self

    def violation(self, x: np.ndarray, changed: np.ndarray) -> float:
        """Mean squared standardised residual over changed features (1.0 = typical benign residual)."""
        idx = np.flatnonzero(changed)
        if len(idx) == 0:
            return 0.0
        r = [((x[j] - self.models[j].predict(np.delete(x, j)[None])[0]) / self.res_sd[j]) ** 2 for j in idx]
        return float(np.mean(r))


def gradient_counterfactual(model, x: np.ndarray, device, mutable: np.ndarray, lower: np.ndarray | None = None,
                            steps: int = 300, lr: float = 0.05, l1: float = 0.02, target: float = 0.3):
    """Optimise an additive change on mutable features (same change at every time step of the window)."""
    model.eval()
    xt = torch.as_tensor(x[None], device=device)
    delta = torch.zeros(x.shape[1], device=device, requires_grad=True)
    mask = torch.as_tensor(mutable.astype(np.float32), device=device)
    opt = torch.optim.Adam([delta], lr=lr)
    lo = torch.as_tensor(lower, device=device) if lower is not None else None
    for _ in range(steps):
        xc = xt + (delta * mask)[None, None, :]
        if lo is not None:
            xc = torch.maximum(xc, lo[None, None, :])
        p = torch.sigmoid(model(xc))
        loss = torch.relu(p - target).sum() + l1 * (delta * mask).abs().sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if p.item() < target:
            break
    with torch.no_grad():
        xc = xt + (delta * mask)[None, None, :]
        if lo is not None:
            xc = torch.maximum(xc, lo[None, None, :])
    return xc[0].cpu().numpy(), float(torch.sigmoid(model(xc)).item())


def evaluate_counterfactuals(model, X: np.ndarray, benign_bg: np.ndarray, device, mutable: np.ndarray,
                             thr: float, lower=None, seed: int = 0, tol: float = 1e-3) -> dict:
    last_bg = benign_bg[:, -1]
    dep = DependencyModel().fit(last_bg)
    iso = IsolationForest(random_state=seed).fit(last_bg)
    nn = NearestNeighbors(n_neighbors=1).fit(last_bg)
    ref = np.median(nn.kneighbors(last_bg[: min(500, len(last_bg))], n_neighbors=2)[0][:, 1])
    rows = []
    for x in X:
        xc, p = gradient_counterfactual(model, x, device, mutable, lower)
        changed = np.abs(xc[-1] - x[-1]) > tol
        rows.append({"valid": p < thr, "p_cf": p, "sparsity": int(changed.sum()),
                     "proximity_l1": float(np.abs(xc - x).sum() / x.shape[0]),
                     "plausibility_nn_ratio": float(nn.kneighbors(xc[-1][None])[0][0, 0] / (ref + 1e-9)),
                     "isoforest_score": float(iso.score_samples(xc[-1][None])[0]),
                     "dependency_violation": dep.violation(xc[-1], changed)})
    import pandas as pd

    return pd.DataFrame(rows)
