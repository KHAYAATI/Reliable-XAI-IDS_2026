"""Trace-driven real-time replay testbed for explained intrusion detection (reviewer R2: real-time test bed;
R1-m7: edge measurements).

What it does
  * Replays test flows of both corpora (Semantic-Bridge space) as a Poisson arrival stream at a given rate.
  * Detection: the five-member GTT ensemble scores micro-batches (up to `max_batch` flows, taken as soon as the
    detector is free). Every micro-batch is really executed on this machine and its wall-clock service time is
    used, so detection latency = queueing delay + measured compute.
  * Explanation: alerts go to a separate explanation worker. Policy `all_full` explains every alert with the
    full multi-method consensus (IG, DeepLIFT, Kernel SHAP, LIME, FWC); policy `cer` routes alerts whose ensemble
    entropy is below the CER threshold (alpha = 0.10, calibrated in stage E) to the fast tier (IG only).
    Service times per tier are measured on real alerts with the configured explainers and replayed in the queue.
  * Edge-constrained profile: one CPU thread (torch.set_num_threads(1)), optionally dynamic INT8 quantisation
    of the Linear layers. This emulates a single-core edge node; it is NOT a measurement on a physical edge
    device. Run this script on the target device to obtain its own figures.

Output: JSON/CSV with p50/p95/p99 detection latency, detector utilisation, sustained throughput, alert rate,
explanation-worker utilisation, share of alerts explained within a deadline, peak RSS memory, model size.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import pandas as pd
import psutil
import torch


def _ensemble_prob(models, X, device):
    with torch.no_grad():
        xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        P = []
        for m, T in models:
            out = m(xt)
            out = out[0] if isinstance(out, tuple) else out
            P.append(torch.sigmoid(out.reshape(-1) / T).cpu().numpy())
    return np.stack(P)


def quantize(models):
    q = []
    for m, T in models:
        mq = torch.ao.quantization.quantize_dynamic(copy.deepcopy(m).cpu().eval(), {torch.nn.Linear}, dtype=torch.qint8)
        q.append((mq, T))
    return q


def _binary_entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def simulate_detection(models, X, rate, n_flows, max_batch, device, seed=0):
    """Poisson arrivals at `rate` flows/s; the detector takes all queued flows (<= max_batch) when free.
    Each batch is executed for real; its measured time is the service time."""
    rng = np.random.default_rng(seed)
    arr = np.cumsum(rng.exponential(1.0 / rate, n_flows))
    order = rng.integers(0, len(X), n_flows)
    t_free, i, lat, busy, probs = 0.0, 0, np.empty(n_flows), 0.0, np.empty((len(models), n_flows))
    while i < n_flows:
        start = max(t_free, arr[i])
        j = i + 1
        while j < n_flows and j - i < max_batch and arr[j] <= start:
            j += 1
        t0 = time.perf_counter()
        probs[:, i:j] = _ensemble_prob(models, X[order[i:j]], device)
        s = time.perf_counter() - t0
        t_free = start + s
        busy += s
        lat[i:j] = t_free - arr[i:j]
        i = j
    span = max(t_free, arr[-1]) - arr[0]
    return {"lat": lat, "order": order, "probs": probs, "util": busy / max(span, 1e-9),
            "throughput": n_flows / max(t_free - arr[0], 1e-9), "arrivals": arr}


def measure_explanation_service(m, X_alerts, bg, device, weights, n=60, seed=0):
    """Measured per-alert service time of the fast tier (IG) and the full tier (IG + DeepLIFT + Kernel SHAP
    + LIME + FWC fusion), with the paper's explainer settings."""
    from ..novel.fwc import consensus
    from ..xai.explainers import run_explainer
    cfg = {"ig_steps": 64, "shap_nsamples": 256, "lime_num_samples": 500}
    idx = np.random.default_rng(seed).choice(len(X_alerts), min(n, len(X_alerts)), replace=False)
    fast, full = [], []
    for i in idx:
        x = X_alerts[i:i + 1]
        t0 = time.perf_counter(); S_ig = run_explainer("ig", m, x, bg, device, cfg, seed=seed)[0]; t_ig = time.perf_counter() - t0
        S = {"ig": S_ig}
        t0 = time.perf_counter()
        for meth in ["deeplift", "shap_kernel", "lime"]:
            S[meth] = run_explainer(meth, m, x, bg, device, cfg, seed=seed)[0]
        consensus(S, weights)
        full.append(t_ig + time.perf_counter() - t0); fast.append(t_ig)
    return np.array(fast), np.array(full)


def simulate_explanations(alert_rate, fast_share, s_fast, s_full, policy, deadline, workers=1, horizon_s=60.0,
                          max_events=100000, seed=0):
    """Poisson alert stream at `alert_rate` alerts/s over `horizon_s` (capped at `max_events` alerts), served FIFO by
    `workers` explanation workers. Service times are drawn from the measured per-tier distributions; with policy
    `cer` an alert takes the fast tier with probability `fast_share` (measured CER routing share)."""
    import heapq
    rng = np.random.default_rng(seed)
    n = int(min(max_events, max(1, alert_rate * horizon_s)))
    t = np.cumsum(rng.exponential(1.0 / max(alert_rate, 1e-9), n))
    fast = rng.random(n) < (fast_share if policy == "cer" else 0.0)
    serv = np.where(fast, rng.choice(s_fast, n), rng.choice(s_full, n))
    free = [0.0] * workers
    resp = np.empty(n)
    for k in range(n):
        w0 = heapq.heappop(free)
        end = max(w0, t[k]) + serv[k]
        heapq.heappush(free, end); resp[k] = end - t[k]
    return {"expl_offered_load": float(alert_rate * serv.mean() / workers), "expl_p50_s": float(np.percentile(resp, 50)),
            "expl_p95_s": float(np.percentile(resp, 95)), "within_deadline": float((resp <= deadline).mean()),
            "horizon_s": float(t[-1]), "capacity_alerts_s": float(workers / serv.mean())}


def _size_mb(m):
    import io
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return buf.tell() / 2**20


def run_testbed(R, load_member, out_csv, threads=(2, 1), int8=(False, True), rates=(100, 1e3, 1e4, 3e4, 1e5),
                alert_rates=(1, 2, 5, 10, 20, 50), n_flows=20000, max_batch=256, deadline=1.0, cer_lambdas=None,
                fwc_weights=None, label=""):
    """R: pooled ensemble dict from realexp.pooled_ensemble(); load_member(R, s) -> model.
    cer_lambdas: {"cer_a0.10": lambda, "cer_a0.20": lambda} entropy thresholds from stage E.
    Writes two CSVs: <out>_detection.csv (flows/s) and <out>_explanation.csv (alerts/s)."""
    X = R["Z"]["test"]
    det_rows, exp_rows = [], []
    proc = psutil.Process(os.getpid())
    base = [(load_member(R, s).cpu().eval(), float(R["T"][s])) for s in range(len(R["state"]))]
    bg = R["Z"]["train"][np.random.default_rng(0).choice(len(R["Z"]["train"]), 30, replace=False)]
    p_ref = _ensemble_prob(base, X, "cpu").mean(0)
    flag_ref = p_ref >= R["thr"]
    alerts = X[flag_ref & (R["y"]["test"] == 1)]
    ent_ref = _binary_entropy(p_ref[flag_ref])
    shares = {k: float((ent_ref <= lam).mean()) for k, lam in (cer_lambdas or {}).items()}
    for th in threads:
        torch.set_num_threads(th)
        for q in int8:
            models = quantize(base) if q else base
            pq = _ensemble_prob(models, X, "cpu").mean(0)
            agree = float(((pq >= R["thr"]) == flag_ref).mean())
            size_mb = sum(_size_mb(m) for m, _ in models)
            for rate in rates:
                sim = simulate_detection(models, X, rate, n_flows, max_batch, "cpu")
                det_rows.append({"label": label, "threads": th, "int8": q, "decision_agreement_vs_fp32": agree,
                                 "ensemble_size_mb": size_mb, "rate_flows_s": rate, "n_flows": n_flows,
                                 "det_p50_ms": 1e3 * np.percentile(sim["lat"], 50), "det_p95_ms": 1e3 * np.percentile(sim["lat"], 95),
                                 "det_p99_ms": 1e3 * np.percentile(sim["lat"], 99), "det_util": sim["util"],
                                 "det_throughput_flows_s": sim["throughput"], "rss_mb": proc.memory_info().rss / 2**20})
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in det_rows[-1].items()}, flush=True)
                pd.DataFrame(det_rows).to_csv(str(out_csv).replace(".csv", "_detection.csv"), index=False)
        # explanations always run on the FP32 model (gradient explainers need it); one worker per thread
        s_fast, s_full = measure_explanation_service(base[0][0], alerts, bg, "cpu", fwc_weights)
        pols = {"all_full": 0.0, **shares, "all_fast": 1.0}
        for ar in alert_rates:
            for pol, share in pols.items():
                e = simulate_explanations(ar, share, s_fast, s_full, "cer", deadline, workers=th)
                exp_rows.append({"label": label, "threads": th, "workers": th, "alert_rate_s": ar, "policy": pol,
                                 "fast_share": share, "fast_ms_mean": 1e3 * s_fast.mean(), "full_ms_mean": 1e3 * s_full.mean(), **e})
        pd.DataFrame(exp_rows).to_csv(str(out_csv).replace(".csv", "_explanation.csv"), index=False)
    torch.set_num_threads(max(threads))
    return pd.DataFrame(det_rows), pd.DataFrame(exp_rows)
