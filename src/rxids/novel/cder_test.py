"""Permutation test for cross-domain explanation consistency (CDER).

Statistic: tau_obs = Kendall tau between the mean L1-normalised attribution profiles of alerts from
domain A and from domain B. Under H0 (explanations are exchangeable between domains), pooling the
alerts and re-assigning domain labels at random leaves the distribution of tau unchanged. The one-sided
p-value  p = (1 + #{tau_perm <= tau_obs}) / (1 + B)  tests whether the domains' explanations are LESS
consistent than sampling variability alone would produce.
"""
from __future__ import annotations

import numpy as np

from ..reliability.metrics import global_ranking, kendall


def permutation_test(S_a: np.ndarray, S_b: np.ndarray, B: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    obs = kendall(global_ranking(S_a), global_ranking(S_b))
    pool = np.r_[S_a, S_b]
    na = len(S_a)
    null = []
    for _ in range(B):
        p = rng.permutation(len(pool))
        null.append(kendall(global_ranking(pool[p[:na]]), global_ranking(pool[p[na:]])))
    null = np.array(null)
    return {"tau_obs": float(obs), "tau_null_mean": float(null.mean()), "tau_null_q05": float(np.quantile(null, 0.05)),
            "p_value": float((1 + (null <= obs).sum()) / (1 + B)), "B": B}
