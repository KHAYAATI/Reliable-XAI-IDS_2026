"""Ten-seed extension of the real-data study (reviewer R1-M11: >= 10 seeds, mean +- sd for every metric,
including cross-corpus transfer and explanation agreement).

Every stage is resumable: a (configuration, model, seed) row that already exists in the result file is not
recomputed, and the file is saved after each fit. Seeds 0..4 / 0..2 produced by the original run are kept.

  S10B   in-domain detection: GTT and trees, seeds 0..9 (logistic regression is deterministic: one run)
  S10C   cross-corpus transfer: RF, XGBoost, GTT, seeds 0..9, both byte mappings
  S10D   explanation reliability across 10 detector seeds (pooled GTT, one model per seed): faithfulness
         gain (kNN-conditional and mean replacement), agreement, FWC vs equal weighting, CDER
  S10B2  MLP and CNN-LSTM baselines, imbalance and port ablations, feature-order permutation: seeds 0..9
  S10F   AIR sweep, seeds 0..9
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import realexp as rx
from .evaluation.metrics import detection_metrics, select_threshold
from .evaluation.uncertainty import ece, sigmoid
from .models.classical import build_classical
from .training.trainer import predict_logits

SEEDS = list(range(10))
log = rx.log


def _load(name, keys):
    f = rx.p(name)
    if f.exists():
        df = pd.read_csv(f)
        return df.to_dict("records"), {tuple(r.get(k) for k in keys) for r in df.to_dict("records")}
    return [], set()


def _norm(v):
    return None if (isinstance(v, float) and np.isnan(v)) else v


# ------------------------------------------------------------------ B
def stage_S10B():
    unsw, ton = rx.corpora()
    keys = ["corpus", "protocol", "space", "model", "seed"]
    rows, done = _load("B_in_domain.csv", keys)
    for c, protos in [(unsw, ["official", "official_dedup"]), (ton, ["random", "dedup_random", "host_disjoint"])]:
        for pr in protos:
            pt = rx.splits(c, pr)
            y = {k: c.y[v] for k, v in pt.items()}
            for space in ["native", "bridge"]:
                Z = None
                for name in ["rf", "xgboost", "lightgbm", "gtt"]:
                    for seed in SEEDS:
                        if (c.name, pr, space, name, seed) in done:
                            continue
                        if Z is None:
                            Z, _ = rx.design(c, pt, space)
                        if name == "gtt":
                            _, o = rx.fit_gtt(Z, y, seed)
                            r = {"train_s": o["time"], "epochs": len(o["hist"]), "ece": ece(y["test"], o["pt"]),
                                 **detection_metrics(y["test"], o["pt"], o["thr"])}
                            pt_ = o["pt"]
                        else:
                            import time
                            t0 = time.perf_counter()
                            clf = build_classical(name, rx.tree_params(name), seed).fit(Z["train"][:, 0], y["train"])
                            thr = select_threshold(y["val"], clf.predict_proba(Z["val"][:, 0])[:, 1])
                            pt_ = clf.predict_proba(Z["test"][:, 0])[:, 1]
                            r = {"train_s": time.perf_counter() - t0, **detection_metrics(y["test"], pt_, thr)}
                        np.save(rx.p("preds", f"B_{c.name}_{pr}_{space}_{name}_s{seed}.npy"), pt_)
                        rows.append({"corpus": c.name, "protocol": pr, "space": space, "model": name, "seed": seed, **r})
                        done.add((c.name, pr, space, name, seed))
                        rx.save(pd.DataFrame(rows), "B_in_domain.csv")
                log.info("S10B %s %s %s done", c.name, pr, space)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C
def stage_S10C():
    unsw, ton = rx.corpora()
    keys = ["mapping", "source", "model", "seed"]
    rows, done = _load("C_cross_corpus.csv", keys)
    for alt in [False, True]:
        mp = "ton_payload_bytes" if alt else "ip_bytes"
        for src, tgt in [(unsw, ton), (ton, unsw)]:
            for seed in SEEDS:
                todo = [m for m in ["rf", "xgboost", "gtt"] if (mp, src.name, m, seed) not in done]
                if not todo:
                    continue
                Zs, ys, Xt, yt, _ = rx.pair_designs(src, tgt, alt, seed)
                for name in todo:
                    if name == "gtt":
                        m, o = rx.fit_gtt(Zs, ys, seed)
                        ptt = sigmoid(predict_logits(m, Xt, rx.DEV) / o["T"])
                        mi = detection_metrics(ys["test"], o["pt"], o["thr"]); mo = detection_metrics(yt, ptt, o["thr"])
                    else:
                        clf = build_classical(name, rx.tree_params(name), seed).fit(Zs["train"][:, 0], ys["train"])
                        thr = select_threshold(ys["val"], clf.predict_proba(Zs["val"][:, 0])[:, 1])
                        mi = detection_metrics(ys["test"], clf.predict_proba(Zs["test"][:, 0])[:, 1], thr)
                        mo = detection_metrics(yt, clf.predict_proba(Xt[:, 0])[:, 1], thr)
                    rows.append({"mapping": mp, "source": src.name, "target": tgt.name, "model": name, "seed": seed,
                                 "in_f1": mi["f1"], "in_mcc": mi["mcc"], **{f"tgt_{k}": mo[k] for k in ["f1", "mcc", "roc_auc", "recall", "fpr"]}})
                    done.add((mp, src.name, name, seed))
                    rx.save(pd.DataFrame(rows), "C_cross_corpus.csv")
        log.info("S10C mapping %s done", mp)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ D across detector seeds
def stage_S10D():
    import torch
    from .models.deep import build
    from .novel.cder_test import permutation_test
    from .novel.fwc import consensus, equal_minmax_consensus, fit_weights
    from .reliability.metrics import faithfulness_table, pairwise_agreement
    from .xai.explainers import model_prob_fn

    keys = ["seed"]
    rows, done = _load("S10_explanations_by_seed.csv", keys)
    agr_rows, _ = _load("S10_agreement_by_seed.csv", ["seed"])
    if all((s_,) in done for s_ in SEEDS):
        log.info("S10D: all seeds already done"); return pd.DataFrame(rows)
    Z, y, dom, pre = rx.pooled(0)
    rng0 = np.random.default_rng(0)
    Ztr = Z["train"]
    benign = Ztr[y["train"] == 0][rng0.choice((y["train"] == 0).sum(), 500, replace=False)]
    E = None
    try:
        E = rx.pooled_ensemble()
    except Exception:
        pass
    for seed in SEEDS:
        if (seed,) in done:
            continue
        cache = rx.p("cache", f"pooled_gtt_s{seed}.pt")
        if E is not None and seed < len(E["state"]):
            m = rx.load_member(E, seed)
            pv, pt = E["pv"][seed], E["pt"][seed]
            thr = select_threshold(y["val"], pv)
        else:
            m, o = rx.fit_gtt(Z, y, seed)
            torch.save(m.state_dict(), cache)
            pv, pt, thr = o["pv"], o["pt"], o["thr"]
        m = m.to(rx.DEV).eval()
        f = model_prob_fn(m, rx.DEV, 1, Ztr.shape[2])
        rng = np.random.default_rng(seed)
        bg = Ztr[rng.choice(len(Ztr), rx.BUDGET["bg"], replace=False)]
        R = {"pv": pv[None], "pt": pt[None], "thr": thr, "y": y, "dom": dom}
        n = rx.BUDGET["n_alerts"] // 4          # 50 per domain on test, 50 per domain on validation
        out = {}
        for split in ["val", "test"]:
            idx = rx.pick_alerts(R, split, n, seed=seed)
            X = Z[split][idx]
            S, _, _ = rx.explain_all(m, X, bg, seed=seed)
            ft, _ = faithfulness_table(f, X, S, benign, ops=("mean", "knn_conditional"), steps=rx.BUDGET["del_steps"])
            out[split] = (idx, X, S, ft)
        kv = out["val"][3][out["val"][3].operator == "knn_conditional"].set_index("method")
        gains = {mm: float(kv.loc["random", "deletion_auc"] - kv.loc[mm, "deletion_auc"]) for mm in ["ig", "deeplift", "shap_kernel", "lime"]}
        w, fb = fit_weights(gains)
        idx, X, S, ft = out["test"]
        Sc = {**S, "fwc": consensus(S, w), "equal_minmax": equal_minmax_consensus(S, ["ig", "deeplift", "shap_kernel", "lime"])}
        fc, _ = faithfulness_table(f, X, {k: Sc[k] for k in ["fwc", "equal_minmax"]}, benign, ops=("knn_conditional", "mean"), steps=rx.BUDGET["del_steps"])
        r = {"seed": seed, "n_test_alerts": len(idx), "fwc_fallback": fb, **{f"w_{k}": v for k, v in w.items()}}
        for op in ["knn_conditional", "mean"]:
            t = ft[ft.operator == op].set_index("method")
            for mm in ["ig", "deeplift", "shap_kernel", "lime"]:
                r[f"gain_{mm}_{op}"] = float(t.loc["random", "deletion_auc"] - t.loc[mm, "deletion_auc"])
            t2 = fc[fc.operator == op].set_index("method")
            r[f"delauc_fwc_{op}"] = float(t2.loc["fwc", "deletion_auc"]); r[f"delauc_eq_{op}"] = float(t2.loc["equal_minmax", "deletion_auc"])
            r[f"delauc_shap_{op}"] = float(t.loc["shap_kernel", "deletion_auc"])
        d = dom["test"][idx]
        for mm in ["ig", "deeplift", "shap_kernel", "lime"]:
            pt_ = permutation_test(S[mm][d == 0], S[mm][d == 1], B=min(200, rx.BUDGET["n_perm"]), seed=seed)
            r[f"cder_tau_{mm}"] = pt_["tau_obs"]; r[f"cder_p_{mm}"] = pt_["p_value"]
        rows.append(r)
        for a in pairwise_agreement(S, 5):
            agr_rows.append({"seed": seed, **a})
        rx.save(pd.DataFrame(rows), "S10_explanations_by_seed.csv")
        rx.save(pd.DataFrame(agr_rows), "S10_agreement_by_seed.csv")
        log.info("S10D seed %d done", seed)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ B2 extensions
def stage_S10B2():
    from .data.preprocessing import Preprocessor
    from .training.trainer import resample_train
    unsw, ton = rx.corpora()
    rows, _ = _load("B2_extra.csv", [])
    # feature order: keep only the per-seed design (permutation 0 = original order, 1 = permutation drawn from the seed)
    rows = [{k: _norm(v) for k, v in r.items()} for r in rows
            if r["experiment"] != "feature_order" or _norm(r.get("permutation")) in (0, 1, 0.0, 1.0)]
    def has(**kv):
        return any(all(r.get(k) == v for k, v in kv.items()) for r in rows)
    # (1) baselines
    for c, pr, sp in [(unsw, "official", "native"), (unsw, "official", "bridge"), (ton, "dedup_random", "native"), (ton, "host_disjoint", "native")]:
        pt = rx.splits(c, pr); y = {k: c.y[v] for k, v in pt.items()}
        Z = None
        for name in ["mlp", "cnn_lstm"]:
            for seed in SEEDS:
                if has(experiment="baseline", corpus=c.name, protocol=pr, space=sp, model=name, seed=seed):
                    continue
                if Z is None:
                    Z, _ = rx.design(c, pt, sp)
                _, o = rx.fit_deep(name, Z, y, seed)
                rows.append({"experiment": "baseline", "corpus": c.name, "protocol": pr, "space": sp, "model": name, "seed": seed,
                             "train_s": o["time"], "epochs_run": o["epochs"], **detection_metrics(y["test"], o["pt"], o["thr"])})
                np.save(rx.p("preds", f"B_{c.name}_{pr}_{sp}_{name}_s{seed}.npy"), o["pt"])
                rx.save(pd.DataFrame(rows), "B2_extra.csv")
        log.info("S10B2 baselines %s %s %s done", c.name, pr, sp)
    c, pr = ton, "dedup_random"
    pt = rx.splits(c, pr); y = {k: c.y[v] for k, v in pt.items()}
    Zb, _ = rx.design(c, pt, "native")
    # (2) imbalance treatments
    for imb in ["none", "class_weight", "random_oversample", "smote", "smote+class_weight"]:
        for seed in SEEDS:
            if not has(experiment="imbalance", model="gtt", treatment=imb, seed=seed):
                _, o = rx.fit_deep("gtt", Zb, y, seed, imbalance=imb, n_domains=1)
                rows.append({"experiment": "imbalance", "corpus": c.name, "protocol": pr, "space": "native", "model": "gtt", "seed": seed,
                             "treatment": imb, **detection_metrics(y["test"], o["pt"], o["thr"])})
            if not has(experiment="imbalance", model="xgboost", treatment=imb, seed=seed):
                Xr, yr = resample_train(Zb["train"], y["train"], "smote" if "smote" in imb else ("random_oversample" if imb == "random_oversample" else "none"), seed)
                prm = rx.tree_params("xgboost")
                if "class_weight" in imb:
                    prm["scale_pos_weight"] = float((yr == 0).sum() / max((yr == 1).sum(), 1))
                clf = build_classical("xgboost", prm, seed).fit(Xr[:, 0], yr)
                thr = select_threshold(y["val"], clf.predict_proba(Zb["val"][:, 0])[:, 1])
                rows.append({"experiment": "imbalance", "corpus": c.name, "protocol": pr, "space": "native", "model": "xgboost", "seed": seed,
                             "treatment": imb, **detection_metrics(y["test"], clf.predict_proba(Zb["test"][:, 0])[:, 1], thr)})
            rx.save(pd.DataFrame(rows), "B2_extra.csv")
    log.info("S10B2 imbalance done")
    # (3) ports
    _, _, raw = rx.load_raw()
    for prr in ["dedup_random", "host_disjoint"]:
        pt2 = rx.splits(c, prr); y2 = {k: c.y[v] for k, v in pt2.items()}
        for with_ports in [False, True]:
            tr = "with_ports" if with_ports else "without_ports"
            if all(has(experiment="shortcut_ports", protocol=prr, treatment=tr, seed=s) for s in SEEDS):
                continue
            Xn = c.Xn.copy()
            if with_ports:
                Xn["src_port"], Xn["dst_port"] = raw.src_port.values, raw.dst_port.values
            pre = Preprocessor(categorical=c.cats_n).fit(Xn.iloc[pt2["train"]])
            Z2 = {k: pre.transform(Xn.iloc[v])[:, None, :] for k, v in pt2.items()}
            for seed in SEEDS:
                if has(experiment="shortcut_ports", protocol=prr, treatment=tr, seed=seed):
                    continue
                clf = build_classical("xgboost", rx.tree_params("xgboost"), seed).fit(Z2["train"][:, 0], y2["train"])
                thr = select_threshold(y2["val"], clf.predict_proba(Z2["val"][:, 0])[:, 1])
                rows.append({"experiment": "shortcut_ports", "corpus": c.name, "protocol": prr, "space": "native", "model": "xgboost",
                             "seed": seed, "treatment": tr, **detection_metrics(y2["test"], clf.predict_proba(Z2["test"][:, 0])[:, 1], thr)})
            rx.save(pd.DataFrame(rows), "B2_extra.csv")
    log.info("S10B2 ports done")
    # (4) feature order: per seed, original column order vs one random permutation (drawn from the seed)
    for seed in SEEDS:
        perm = np.random.default_rng(1000 + seed).permutation(Zb["train"].shape[2])
        for r_, pp in [(0, np.arange(Zb["train"].shape[2])), (1, perm)]:
            Zp = {k: v[:, :, pp] for k, v in Zb.items()}
            for name in ["cnn_lstm", "gtt"]:
                if has(experiment="feature_order", model=name, seed=seed, permutation=r_):
                    continue
                _, o = rx.fit_deep(name, Zp, y, seed, **({"n_domains": 1} if name == "gtt" else {}))
                rows.append({"experiment": "feature_order", "corpus": c.name, "protocol": pr, "space": "native", "model": name, "seed": seed,
                             "permutation": r_, **detection_metrics(y["test"], o["pt"], o["thr"])})
        rx.save(pd.DataFrame(rows), "B2_extra.csv")
        log.info("S10B2 feature order seed %d done", seed)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ F
def stage_S10F():
    from .novel.cder_test import permutation_test
    from .xai.explainers import run_explainer
    rows, done = _load("F_air_sweep.csv", ["lambda", "seed"])
    if all((l_, s_) in done for l_ in rx.BUDGET["air_lambdas"] for s_ in SEEDS):
        log.info("S10F: all settings already done"); return pd.DataFrame(rows)
    Z, y, dom, pre = rx.pooled(0)
    for lam in rx.BUDGET["air_lambdas"]:
        for seed in SEEDS:
            if (lam, seed) in done:
                continue
            m, o = rx.fit_gtt(Z, y, seed, lam_air=lam, dom=dom["train"])
            met = {d: detection_metrics(y["test"][dom["test"] == d], o["pt"][dom["test"] == d], o["thr"]) for d in [0, 1]}
            rng = np.random.default_rng(seed)
            cands = [np.flatnonzero((dom["test"] == d) & (y["test"] == 1) & (o["pt"] >= o["thr"])) for d in [0, 1]]
            sel = [rng.choice(cnd, min(150, len(cnd)), replace=False) for cnd in cands]
            bg = Z["train"][rng.choice(len(Z["train"]), rx.BUDGET["bg"], replace=False)]
            S = [run_explainer("ig", m, Z["test"][s], bg, rx.DEV, {"ig_steps": 32})[0] for s in sel]
            pt = permutation_test(S[0], S[1], B=min(300, rx.BUDGET["n_perm"]), seed=seed)
            rows.append({"lambda": lam, "seed": seed, "f1_UNSW": met[0]["f1"], "f1_TON": met[1]["f1"], "mcc_UNSW": met[0]["mcc"],
                         "mcc_TON": met[1]["mcc"], "cder_tau": pt["tau_obs"], "cder_perm_p": pt["p_value"], "train_s": o["time"]})
            done.add((lam, seed))
            rx.save(pd.DataFrame(rows), "F_air_sweep.csv")
        log.info("S10F lambda %s done", lam)
    return pd.DataFrame(rows)


rx.STAGES.update({"S10B": stage_S10B, "S10C": stage_S10C, "S10D": stage_S10D, "S10B2": stage_S10B2, "S10F": stage_S10F})


# ------------------------------------------------------------------ G3: ROC-AUC with DeLong CIs and paired tests
def stage_G3():
    from .statistics.tests import delong, holm
    rows = []
    for c, protos in [("UNSW-NB15", ["official", "official_dedup"]), ("TON_IoT", ["random", "dedup_random", "host_disjoint"])]:
        for pr in protos:
            y = np.load(rx.p("preds", f"B_{c}_{pr}_y.npy"))
            for space in ["native", "bridge"]:
                S = {}
                for mo in ["gtt", "xgboost", "rf", "lightgbm", "logreg"]:
                    f = rx.p("preds", f"B_{c}_{pr}_{space}_{mo}_s0.npy")
                    if f.exists():
                        S[mo] = np.load(f)
                for mo in [m for m in S if m != "gtt"]:
                    o = delong(y, S["gtt"], S[mo])
                    rows.append({"corpus": c, "protocol": pr, "space": space, "model_a": "gtt", "model_b": mo,
                                 "auc_a": o["auc"][0], "ci_a_low": o["ci_low"][0], "ci_a_high": o["ci_high"][0],
                                 "auc_b": o["auc"][1], "ci_b_low": o["ci_low"][1], "ci_b_high": o["ci_high"][1], "p": o["p_paired"]})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.tolist())
    rx.save(df, "G3_delong_auc.csv")
    return df


rx.STAGES.update({"G3": stage_G3})
