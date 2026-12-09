"""Unified local attribution interface for window models.

All explainers return an attribution array of shape (n, T, d) (or (n, d) for feature-grouped methods),
and ``to_feature_scores`` aggregates them to one non-negative score per input feature (sum of absolute
values over time, i.e. Eq. 18 of the original manuscript without the 1/T constant).

Configurations (background size, number of perturbations, steps, seed) are returned with every call so
that they can be logged (Part VII sec. 16 of the research plan).
"""
from __future__ import annotations

import time

import numpy as np
import torch


class ProbWrapper(torch.nn.Module):
    """Maps windows to attack probability, shape (B, 1); required by Captum."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.sigmoid(self.model(x)).unsqueeze(-1)


def model_prob_fn(model, device, T: int, d: int, batch: int = 8192):
    model.eval()

    def f(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32).reshape(-1, T, d)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + batch], device=device))).cpu().numpy())
        return np.concatenate(out)

    return f


def to_feature_scores(A: np.ndarray) -> np.ndarray:
    A = np.abs(A)
    return A.sum(1) if A.ndim == 3 else A


def explain_ig(model, X, baseline, device, steps=64):
    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(ProbWrapper(model).to(device))
    xs = torch.as_tensor(X, device=device)
    b = torch.as_tensor(np.broadcast_to(baseline, X.shape).copy(), device=device)
    out = []
    for i in range(0, len(xs), 256):
        out.append(ig.attribute(xs[i:i + 256], b[i:i + 256], target=0, n_steps=steps).detach().cpu().numpy())
    return np.concatenate(out), {"steps": steps, "baseline": "train-background mean"}


def explain_deeplift(model, X, baseline, device):
    from captum.attr import DeepLift

    # cuDNN RNNs cannot run backward in eval mode; DeepLIFT is computed on CPU copies.
    import copy

    m = copy.deepcopy(model).cpu().eval()
    dl = DeepLift(ProbWrapper(m))
    xs = torch.as_tensor(X)
    b = torch.as_tensor(np.broadcast_to(baseline, X.shape).copy())
    out = []
    for i in range(0, len(xs), 256):
        out.append(dl.attribute(xs[i:i + 256], b[i:i + 256], target=0).detach().cpu().numpy())
    return np.concatenate(out), {"baseline": "train-background mean",
                                 "note": "nonlinearities inside nn.LSTM/nn.GRU are traversed with gradients by Captum"}


def explain_shap_grouped(prob_fn, X, background, nsamples=512, seed=0):
    """Kernel SHAP over the d features, each feature grouped across the T time steps (interventional:
    an absent feature takes its values from background windows, averaged over the background)."""
    import shap

    n, T, d = X.shape
    bg = background[: min(len(background), 50)]

    def g_factory(x):
        def g(mask):  # mask (k, d) in {0,1}
            mask = np.asarray(mask)
            comp = np.where(mask[:, None, None, :] > 0.5, x[None, None], bg[None])  # (k, nb, T, d)
            return prob_fn(comp.reshape(-1, T, d)).reshape(len(mask), len(bg)).mean(1)
        return g

    out = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        expl = shap.KernelExplainer(g_factory(X[i]), np.zeros((1, d)))
        out[i] = expl.shap_values(np.ones((1, d)), nsamples=nsamples, silent=True)[0]
    return out, {"nsamples": nsamples, "background_windows": len(bg), "grouping": "feature across time", "seed": seed}


def explain_lime(prob_fn, X, background, num_samples=1000, seed=0):
    """Reference LIME (lime package) on the flattened window; scores aggregated per feature afterwards."""
    from lime.lime_tabular import LimeTabularExplainer

    n, T, d = X.shape
    expl = LimeTabularExplainer(background.reshape(len(background), -1), mode="regression",
                                discretize_continuous=False, random_state=seed)
    f = lambda Z: prob_fn(Z.reshape(-1, T, d))
    out = np.zeros((n, T * d), dtype=np.float32)
    for i in range(n):
        e = expl.explain_instance(X[i].reshape(-1), f, num_features=T * d, num_samples=num_samples)
        for j, w in e.local_exp[next(iter(e.local_exp))]:
            out[i, j] = w
    return out.reshape(n, T, d), {"num_samples": num_samples, "kernel_width": "default 0.75*sqrt(T*d)", "seed": seed}


def explain_random(X, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((len(X), X.shape[2])), {"control": "uniform random ranking"}


def explain_tree_shap(tree_model, X2d):
    import shap

    sv = shap.TreeExplainer(tree_model).shap_values(X2d)
    sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3:
        sv = sv[..., 1]
    return sv, {"algorithm": "TreeSHAP (path-dependent)"}


def global_permutation_importance(prob_fn, X, y, metric, n_repeats=5, seed=0):
    """Global: drop in ``metric`` when feature j is permuted across windows (all time steps jointly)."""
    rng = np.random.default_rng(seed)
    base = metric(y, prob_fn(X))
    d = X.shape[2]
    imp = np.zeros((n_repeats, d))
    for r in range(n_repeats):
        for j in range(d):
            Xp = X.copy()
            Xp[:, :, j] = Xp[rng.permutation(len(X)), :, j]
            imp[r, j] = base - metric(y, prob_fn(Xp))
    return imp.mean(0), imp.std(0)


def run_explainer(method: str, model, X, background, device, cfg, seed=0):
    """Returns per-feature |scores| (n,d), signed per-feature attributions (n,d), config incl. runtime."""
    T, d = X.shape[1], X.shape[2]
    prob_fn = model_prob_fn(model, device, T, d)
    base = background.mean(0, keepdims=True)
    t0 = time.perf_counter()
    if method == "ig":
        A, c = explain_ig(model, X, base, device, cfg.get("ig_steps", 64))
    elif method == "deeplift":
        A, c = explain_deeplift(model, X, base, device)
    elif method == "shap_kernel":
        A, c = explain_shap_grouped(prob_fn, X, background, cfg.get("shap_nsamples", 512), seed)
    elif method == "lime":
        A, c = explain_lime(prob_fn, X, background, cfg.get("lime_num_samples", 1000), seed)
    elif method == "random":
        A, c = explain_random(X, seed)
    else:
        raise ValueError(method)
    rt = time.perf_counter() - t0
    c.update({"method": method, "n_explained": int(len(X)), "runtime_s": rt, "ms_per_sample": 1000 * rt / max(len(X), 1),
              "background_size": int(len(background)), "seed": seed, "device": str(device)})
    signed = A.sum(1) if A.ndim == 3 else A
    return to_feature_scores(A), signed, c
