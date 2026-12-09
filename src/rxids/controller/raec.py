"""C5 - Risk-Adaptive Explanation Controller (RAEC).

Stage 1 detects; stage 2 decides, per flagged window, which explanation tier to compute:
  * none  - window not flagged;
  * fast  - a single gradient explainer (IG), for confident, low-uncertainty alerts;
  * full  - multi-method consensus (IG, DeepLIFT, SHAP, LIME), for uncertain or high-risk alerts.
Policy thresholds are chosen on the VALIDATION split. Evaluation reports the cost saved and how much
analyst-relevant information is lost (agreement between the fast ranking and the full consensus,
and the fraction of uncertain alerts that still receive the full tier).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..reliability.metrics import kendall, topk_jaccard


@dataclass
class RAECPolicy:
    thr_alert: float
    unc_cut: float          # uncertainty above this -> full tier
    risk_cut: float = 1.01  # probability above this -> full tier (e.g. critical asset rules); >1 disables

    def tier(self, p: np.ndarray, u: np.ndarray) -> np.ndarray:
        t = np.full(len(p), "none", dtype=object)
        flagged = p >= self.thr_alert
        t[flagged] = "fast"
        t[flagged & ((u >= self.unc_cut) | (p >= self.risk_cut))] = "full"
        return t


def fit_policy(p_val, u_val, thr_alert, full_fraction: float = 0.2) -> RAECPolicy:
    """Send roughly ``full_fraction`` of validation alerts (the most uncertain) to the full tier."""
    flagged = p_val >= thr_alert
    cut = float(np.quantile(u_val[flagged], 1 - full_fraction)) if flagged.any() else np.inf
    return RAECPolicy(thr_alert=thr_alert, unc_cut=cut)


def evaluate_policy(tiers, ms_fast: float, ms_full: float, S_fast=None, S_full=None, unreliable=None, k=10) -> dict:
    tiers = np.asarray(tiers)
    n_alert = int((tiers != "none").sum())
    cost_policy = (tiers == "fast").sum() * ms_fast + (tiers == "full").sum() * ms_full
    cost_all_full = n_alert * ms_full
    rep = {"alerts": n_alert, "full_tier_frac": float((tiers == "full").sum() / max(n_alert, 1)),
           "explanation_ms_policy": float(cost_policy), "explanation_ms_always_full": float(cost_all_full),
           "cost_saving_frac": float(1 - cost_policy / max(cost_all_full, 1e-9))}
    if S_fast is not None and S_full is not None:
        fast_idx = np.flatnonzero(tiers == "fast")
        if len(fast_idx):
            rep["fast_vs_full_kendall_on_fast_tier"] = float(np.mean([kendall(S_fast[i], S_full[i]) for i in fast_idx]))
            rep[f"fast_vs_full_top{k}_on_fast_tier"] = float(np.mean([topk_jaccard(S_fast[i], S_full[i], k) for i in fast_idx]))
    if unreliable is not None:
        u = np.asarray(unreliable, bool)
        alerts = tiers != "none"
        rep["unreliable_alerts_routed_to_full"] = float(((tiers == "full") & u).sum() / max((u & alerts).sum(), 1))
    return rep
