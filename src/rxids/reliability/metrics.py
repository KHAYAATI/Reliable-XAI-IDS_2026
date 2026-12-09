"""Explanation-reliability metrics.

C2  Cross-Domain Explanation Reliability (CDER): agreement of domain-conditioned global attribution
    rankings with bootstrap CIs, and degradation of faithfulness from source to target domain.
C3  Faithfulness with three replacement operators, distinguishing *mathematical* perturbations
    (mean / marginal resampling) from *dependency-aware* interventions (k-NN conditional replacement
    from benign training windows, which keeps the joint structure of the remaining features).
C4  Per-sample reliability scores that can be correlated with predictive uncertainty.

Agreement between explainers is reported, but it is never used as evidence of faithfulness.
"""
from __future__ import annotations

import numpy as np

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
from scipy.stats import kendalltau, spearmanr
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------- agreement
def kendall(a, b) -> float:
    return float(kendalltau(a, b).statistic)


def spearman(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def topk_jaccard(a, b, k=10) -> float:
    A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(A & B) / len(A | B)


def rbo(a, b, p=0.9) -> float:
    """Rank-biased overlap (Webber et al. 2010), truncated at the list length."""
    ra, rb = list(np.argsort(-a)), list(np.argsort(-b))
    s, A, B = 0.0, set(), set()
    for d in range(1, len(ra) + 1):
        A.add(ra[d - 1]); B.add(rb[d - 1])
        s += (p ** (d - 1)) * len(A & B) / d
    return float((1 - p) * s)


def pairwise_agreement(scores: dict[str, np.ndarray], k=10) -> list[dict]:
    """scores[method] has shape (n, d). Per-sample agreement, averaged, for every method pair."""
    rows, names = [], list(scores)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = scores[a], scores[b]
            tau = [kendall(A[j], B[j]) for j in range(len(A))]
            jac = [topk_jaccard(A[j], B[j], k) for j in range(len(A))]
            rows.append({"method_a": a, "method_b": b, "kendall_mean": np.nanmean(tau), "kendall_sd": np.nanstd(tau),
                         f"top{k}_jaccard_mean": np.mean(jac), "n": len(A)})
    return rows


# ---------------------------------------------------------------- replacement operators
class Replacer:
    """Produces replacement values for a set of removed features of one window."""

    def __init__(self, background: np.ndarray, op: str = "mean", k: int = 10, seed: int = 0):
        self.bg, self.op, self.k = background, op, k
        self.mean = background.mean(0)
        self.rng = np.random.default_rng(seed)
        if op == "knn_conditional":
            self.flat = background.reshape(len(background), -1)

    def __call__(self, x: np.ndarray, removed: np.ndarray) -> np.ndarray:
        out = x.copy()
        if not removed.any():
            return out
        if self.op == "mean":
            out[:, removed] = self.mean[:, removed]
        elif self.op == "marginal":
            out[:, removed] = self.bg[self.rng.integers(len(self.bg))][:, removed]
        elif self.op == "knn_conditional":
            keep = ~removed
            T = x.shape[0]
            if keep.any():
                cols = np.concatenate([np.flatnonzero(keep) + t * x.shape[1] for t in range(T)])
                nn = NearestNeighbors(n_neighbors=min(self.k, len(self.flat))).fit(self.flat[:, cols])
                idx = nn.kneighbors(x.reshape(1, -1)[:, cols], return_distance=False)[0]
                donor = self.bg[self.rng.choice(idx)]
            else:
                donor = self.bg[self.rng.integers(len(self.bg))]
            out[:, removed] = donor[:, removed]
        else:
            raise ValueError(self.op)
        return out


def deletion_insertion(prob_fn, x: np.ndarray, score: np.ndarray, replacer: Replacer, steps: int = 20):
    """Deletion: remove features in decreasing importance; insertion: start from the fully replaced
    window and restore features. Returns fractions, deletion curve, insertion curve and the AUCs."""
    d = x.shape[1]
    order = np.argsort(-score)
    ks = np.unique(np.linspace(0, d, steps + 1).astype(int))
    full = replacer(x, np.ones(d, bool))
    batch_del, batch_ins = [], []
    for k in ks:
        rem = np.zeros(d, bool); rem[order[:k]] = True
        batch_del.append(replacer(x, rem))
        ins = full.copy(); ins[:, order[:k]] = x[:, order[:k]]
        batch_ins.append(ins)
    pd_ = prob_fn(np.stack(batch_del)); pi = prob_fn(np.stack(batch_ins))
    fr = ks / d
    return fr, pd_, pi, float(_trapz(pd_, fr)), float(_trapz(pi, fr))


def faithfulness_table(prob_fn, X, scores: dict[str, np.ndarray], background, ops=("mean", "marginal", "knn_conditional"),
                       steps=20, k=5, seed=0):
    """Per (method, operator): mean deletion AUC (lower=better), insertion AUC (higher=better),
    comprehensiveness and sufficiency at top-k, and the gain over the random-ranking control."""
    rows, curves = [], {}
    for op in ops:
        rep = Replacer(background, op, seed=seed)
        for m, S in scores.items():
            D, I, comp, suff, cd, ci = [], [], [], [], [], []
            for j in range(len(X)):
                fr, pdl, pin, ad, ai = deletion_insertion(prob_fn, X[j], S[j], rep, steps)
                D.append(ad); I.append(ai); cd.append(pdl); ci.append(pin)
                p0 = pdl[0]
                top = np.zeros(X.shape[2], bool); top[np.argsort(-S[j])[:k]] = True
                comp.append(p0 - prob_fn(rep(X[j], top)[None])[0])
                suff.append(p0 - prob_fn(rep(X[j], ~top)[None])[0])
            rows.append({"method": m, "operator": op, "deletion_auc": np.mean(D), "insertion_auc": np.mean(I),
                         f"comprehensiveness@{k}": np.mean(comp), f"sufficiency@{k}": np.mean(suff),
                         "deletion_auc_per_sample": np.array(D), "n": len(X)})
            curves[(m, op)] = (fr, np.mean(cd, 0), np.mean(ci, 0))
    import pandas as pd

    df = pd.DataFrame(rows)
    for op in ops:
        r = df[(df.method == "random") & (df.operator == op)]
        if len(r):
            df.loc[df.operator == op, "deletion_gain_vs_random"] = float(r.deletion_auc.iloc[0]) - df.loc[df.operator == op, "deletion_auc"]
    return df, curves


def infidelity(prob_fn, X, S_signed, sigma=0.1, n_pert=32, seed=0) -> np.ndarray:
    """Infidelity (Yeh et al., NeurIPS 2019): E_I[(I . a - (f(x) - f(x - I)))^2] with I ~ N(0, sigma^2)
    applied per feature (the same perturbation at every time step) and ``a`` the SIGNED per-feature
    attribution (sum over time). Lower is better."""
    rng = np.random.default_rng(seed)
    out = []
    for x, a in zip(X, S_signed):
        I = rng.normal(0, sigma, (n_pert, x.shape[1])).astype(np.float32)
        f0 = prob_fn(x[None])[0]
        fp = prob_fn(x[None] - I[:, None, :])
        out.append(np.mean((I @ a - (f0 - fp)) ** 2))
    return np.array(out)


def stability_under_noise(explain_fn, X, sigma=0.05, seed=0):
    """Kendall tau between the feature ranking of x and of x + N(0, sigma^2) for one explainer."""
    rng = np.random.default_rng(seed)
    S0 = explain_fn(X)
    S1 = explain_fn((X + rng.normal(0, sigma, X.shape)).astype(np.float32))
    return np.array([kendall(a, b) for a, b in zip(S0, S1)]), np.array([topk_jaccard(a, b) for a, b in zip(S0, S1)])


# ---------------------------------------------------------------- C2: cross-domain explanation reliability
def global_ranking(S: np.ndarray) -> np.ndarray:
    Sn = S / (S.sum(1, keepdims=True) + 1e-12)
    return Sn.mean(0)


def cder(S_source: np.ndarray, S_target: np.ndarray, n_boot: int = 1000, seed: int = 0, k: int = 10) -> dict:
    """Cross-domain explanation consistency between domain-conditioned global rankings with bootstrap CI."""
    rng = np.random.default_rng(seed)
    gs, gt = global_ranking(S_source), global_ranking(S_target)
    taus = []
    for _ in range(n_boot):
        a = global_ranking(S_source[rng.integers(0, len(S_source), len(S_source))])
        b = global_ranking(S_target[rng.integers(0, len(S_target), len(S_target))])
        taus.append(kendall(a, b))
    # within-domain reference: split-half agreement of the source ranking (upper bound for consistency)
    half = []
    for _ in range(200):
        p = rng.permutation(len(S_source))
        half.append(kendall(global_ranking(S_source[p[: len(p) // 2]]), global_ranking(S_source[p[len(p) // 2:]])))
    return {"kendall": kendall(gs, gt), "kendall_ci_low": float(np.percentile(taus, 2.5)),
            "kendall_ci_high": float(np.percentile(taus, 97.5)), f"top{k}_jaccard": topk_jaccard(gs, gt, k),
            "within_source_splithalf_kendall": float(np.mean(half))}
