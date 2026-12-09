"""Real-data experiment pipeline on UNSW-NB15 (official partition) and TON_IoT (Train_Test_Network).

Stages (each writes CSV/JSON into OUT and can be re-run independently):
  A  inventory + leakage/shortcut audit
  B  in-domain detection, native and Semantic-Bridge feature spaces, several split protocols
  C  cross-corpus transfer in the Semantic-Bridge space (+ mapping-sensitivity variant, pooled training)
  D  explanations of the pooled GTT detector: faithfulness (3 operators), stability, agreement,
     infidelity, FWC consensus, CDER permutation test, counterfactuals
  E  uncertainty -> explanation reliability: ERP and Conformal Explanation Routing (CER)
  F  Attribution-Invariance Regularisation (AIR) sweep
  G  statistics across seeds; H  latency on this machine
Budgets (seeds, explained alerts, SHAP/LIME samples) are in BUDGET and are reported in the paper.
"""
from __future__ import annotations

import os

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ROOT, environment_report, get_logger, set_seed, sha256_file
from .data.preprocessing import Preprocessor
from .data.splits import row_hash
from .evaluation.metrics import detection_metrics, select_threshold
from .evaluation.uncertainty import TemperatureScaler, ece, ensemble_stats, sigmoid
from .feature_mapping.semantic_bridge import CATEGORICAL as BR_CAT, bridge_ton, bridge_unsw, mapping_table
from .leakage_audit.audit import exact_duplicates, single_feature_shortcuts, domain_separability
from .models.classical import build_classical
from .models.deep import build, count_parameters
from .training.trainer import predict_logits, train_model

log = get_logger("rxids.realexp")
OUT = ROOT / "results_real"
DATA = ROOT / "data" / "raw"
BUDGET = {"seeds_deep": [0, 1, 2, 3, 4], "seeds_tree": [0, 1, 2], "epochs": 40, "patience": 6, "batch": 1024,
          "n_alerts": 200, "bg": 30, "shap_nsamples": 256, "lime_samples": 500, "del_steps": 12, "ens": 5,
          "air_lambdas": [0.0, 0.3, 1.0, 3.0], "air_seeds": [0, 1], "rf_trees": 150,
          "n_boot": 500, "n_perm": 500, "n_rep": 500, "feat_perms": 4, "imb_seeds": [0, 1], "port_seeds": [0, 1, 2],
          "max_train": None, "cnn_max_train": 30000, "cnn_epochs": 15, "cnn_seeds": [0]}
PROFILES = {
    # ~20-40 min on a laptop CPU: every stage runs end to end on a training subsample, numbers are NOT the paper's
    "quick": {"seeds_deep": [0], "seeds_tree": [0], "epochs": 8, "patience": 3, "n_alerts": 40, "bg": 20,
              "shap_nsamples": 64, "lime_samples": 200, "del_steps": 8, "ens": 2, "air_lambdas": [0.0, 0.3],
              "air_seeds": [0], "rf_trees": 60, "n_boot": 100, "n_perm": 100, "n_rep": 100, "feat_perms": 2,
              "imb_seeds": [0], "port_seeds": [0], "max_train": 30000,
              "cnn_max_train": 8000, "cnn_epochs": 4},
    # settings of the submitted manuscript (2 CPU cores: several hours)
    "paper": {},
    # reviewer request: 10 seeds (GPU workstation recommended)
    "full10": {"seeds_deep": list(range(10)), "seeds_tree": list(range(10)), "air_seeds": [0, 1, 2], "n_alerts": 400,
               "imb_seeds": [0, 1, 2], "port_seeds": [0, 1, 2, 3, 4]},
}
_DEFAULT = None


def configure(profile: str = "paper", out: str | None = None):
    """Select a budget profile and an output folder. quick -> results_quick/, paper -> results_real/,
    full10 -> results_full10/. Must be called before run()."""
    global OUT, _DEFAULT
    import copy
    if _DEFAULT is None:
        _DEFAULT = copy.deepcopy(BUDGET)
    BUDGET.clear(); BUDGET.update(copy.deepcopy(_DEFAULT)); BUDGET.update(PROFILES[profile])
    if os.environ.get("RXIDS_FULL_CNN") == "1":        # GPU: train the CNN-LSTM baseline on the full training set
        BUDGET.update(cnn_max_train=None, cnn_epochs=BUDGET["epochs"])
    OUT = Path(out) if out else ROOT / {"quick": "results_quick", "paper": "results_real", "full10": "results_full10"}[profile]
    log.info("profile %s -> %s", profile, OUT)
    return BUDGET
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TON_DROP = ["src_ip", "dst_ip", "src_port", "dst_port", "dns_query", "ssl_subject", "ssl_issuer", "http_uri",
            "http_user_agent", "weird_name", "weird_addl", "weird_notice", "label", "type"]


def p(*a) -> Path:
    q = OUT.joinpath(*a)
    q.parent.mkdir(parents=True, exist_ok=True)
    return q


def save(df, name):
    df.to_csv(p(name), index=False)
    return df


def jdump(obj, name):
    json.dump(obj, open(p(name), "w"), indent=2, default=float)


# ------------------------------------------------------------------ data
def load_raw():
    d = DATA / "UNSW-NB15-partition"
    a, b = pd.read_csv(d / "UNSW_NB15_training-set.csv"), pd.read_csv(d / "UNSW_NB15_testing-set.csv")
    u_tr, u_te = (a, b) if len(a) > len(b) else (b, a)   # mirror file names are swapped; official train = 175,341
    ton = pd.read_csv(DATA / "TON_IoT-network" / "train_test_network.csv", encoding="utf-8-sig", low_memory=False)
    return u_tr, u_te, ton


def native_unsw(df):
    X = df.drop(columns=["id", "label"])
    for c in ["xProt", "xServ", "xState"]:
        X[c] = X[c].astype(str)
    return X, ["xProt", "xServ", "xState"]


def native_ton(df):
    X = df.drop(columns=[c for c in TON_DROP if c in df])
    cats = [c for c in X.columns if X[c].dtype == object]
    for c in X.columns:
        if c not in cats:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X, cats


class Corpus:
    """Rows of one corpus with split indices; features in native or bridge space."""

    def __init__(self, name, Xn, cats_n, Xb, y, family, groups):
        self.name, self.Xn, self.cats_n, self.Xb, self.y, self.family, self.groups = name, Xn, cats_n, Xb, y, family, groups


def corpora():
    f = p("cache", "corpora.pkl")
    if f.exists():
        return pickle.load(open(f, "rb"))
    u_tr, u_te, ton = load_raw()
    U = pd.concat([u_tr.assign(_part="train"), u_te.assign(_part="test")], ignore_index=True)
    Xn, cn = native_unsw(U.drop(columns="_part"))
    unsw = Corpus("UNSW-NB15", Xn, cn, bridge_unsw(U), U.label.values.astype(int), np.where(U.label == 1, "attack", "normal"),
                  np.full(len(U), "na"))
    unsw.official = U._part.values
    Tn, ct = native_ton(ton)
    tonc = Corpus("TON_IoT", Tn, ct, bridge_ton(ton), ton.label.values.astype(int), ton.type.values, ton.src_ip.astype(str).values)
    tonc.Xb_alt = bridge_ton(ton, "ton_bytes")
    pickle.dump((unsw, tonc), open(f, "wb"))
    return unsw, tonc


def splits(c: Corpus, protocol: str, seed: int = 0):
    pt = _splits(c, protocol, seed)
    m = BUDGET.get("max_train")
    if m and len(pt["train"]) > m:
        pt = dict(pt); pt["train"] = np.sort(np.random.default_rng(seed).choice(pt["train"], m, replace=False))
    return pt


def _splits(c: Corpus, protocol: str, seed: int = 0):
    from sklearn.model_selection import train_test_split
    from .data.splits import group_split

    y, n = c.y, len(c.y)
    if c.name == "UNSW-NB15":
        tr_all = np.flatnonzero(c.official == "train"); te = np.flatnonzero(c.official == "test")
        tr, va = train_test_split(tr_all, test_size=0.15, stratify=y[tr_all], random_state=seed)
        if protocol == "official_dedup":
            h = row_hash(c.Xn.fillna(-1))
            seen = set(h[tr_all])
            te = te[[x not in seen for x in h[te]]]
        return {"train": tr, "val": va, "test": te}
    idx = np.arange(n)
    if protocol == "random":
        tr, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=y[tr], random_state=seed)
        return {"train": tr, "val": va, "test": te}
    if protocol == "dedup_random":
        h = row_hash(c.Xn.fillna(-1))
        keep = ~pd.Series(h.astype(str) + "_" + y.astype(str)).duplicated().values
        idx = idx[keep]
        tr, te = train_test_split(idx, test_size=0.15, stratify=y[idx], random_state=seed)
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=y[tr], random_state=seed)
        seen = set(h[tr])
        return {"train": tr, "val": va[[x not in seen for x in h[va]]], "test": te[[x not in seen for x in h[te]]]}
    if protocol == "host_disjoint":
        return group_split(c.groups, y, 0.15, 0.15, seed, tries=200, min_attack=50)
    raise ValueError(protocol)


def design(c: Corpus, parts, space="bridge", alt=False, fit_on=None):
    X = (c.Xb_alt if alt else c.Xb) if space == "bridge" else c.Xn
    cats = BR_CAT if space == "bridge" else c.cats_n
    pre = fit_on or Preprocessor(categorical=cats).fit(X.iloc[parts["train"]])
    Z = {k: pre.transform(X.iloc[v])[:, None, :] for k, v in parts.items()}
    return Z, pre


# ------------------------------------------------------------------ A
def stage_A():
    unsw, ton = corpora()
    inv = []
    for c, files in [(unsw, ["UNSW-NB15-partition/UNSW_NB15_training-set.csv", "UNSW-NB15-partition/UNSW_NB15_testing-set.csv"]),
                     (ton, ["TON_IoT-network/train_test_network.csv"])]:
        inv.append({"corpus": c.name, "records": len(c.y), "attack_frac": c.y.mean(), "native_features": c.Xn.shape[1],
                    "bridge_features": c.Xb.shape[1], "families": json.dumps(pd.Series(c.family).value_counts().to_dict()),
                    "sha256": json.dumps({f: sha256_file(DATA / f) for f in files})})
    save(pd.DataFrame(inv), "A_inventory.csv")
    save(mapping_table(), "A_bridge_mapping.csv")
    rows, sc = [], []
    for c, protos in [(unsw, ["official", "official_dedup"]), (ton, ["random", "dedup_random", "host_disjoint"])]:
        dup = exact_duplicates(c.Xn.fillna(-1), c.y)
        for pr in protos:
            pt = splits(c, pr)
            h = row_hash(c.Xn.fillna(-1)); seen = set(h[pt["train"]])
            rows.append({"corpus": c.name, "protocol": pr, **{f"n_{k}": len(v) for k, v in pt.items()},
                         **{f"attack_{k}": float(c.y[v].mean()) for k, v in pt.items()},
                         "test_identical_to_train_frac": float(np.mean([x in seen for x in h[pt["test"]]])),
                         "test_hosts_seen_in_train_frac": float(np.mean(np.isin(c.groups[pt["test"]], c.groups[pt["train"]]))) if c.name == "TON_IoT" else np.nan,
                         **{f"dataset_{k}": v for k, v in dup.items()}})
        pt = splits(c, protos[0])
        num = c.Xn.copy()
        for col in c.cats_n:
            num[col] = num[col].astype("category").cat.codes
        s = single_feature_shortcuts(num, c.y, pt, max_depth=2)
        s.insert(0, "corpus", c.name); sc.append(s)
    save(pd.DataFrame(rows), "A_split_audit.csv")
    save(pd.concat(sc), "A_single_feature_shortcuts.csv")
    # separability of the two corpora in the bridge space (benign and attack separately)
    sep = {}
    for lab in [0, 1]:
        a = unsw.Xb[unsw.y == lab].sample(20000, random_state=0); b = ton.Xb[ton.y == lab].sample(min(20000, (ton.y == lab).sum()), random_state=0)
        Xab = pd.concat([a, b]); pre = Preprocessor(categorical=BR_CAT).fit(Xab)
        sep[f"label{lab}"] = domain_separability(pre.transform(Xab), np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int))
    jdump(sep, "A_corpus_separability_bridge.json")
    return sep


# ------------------------------------------------------------------ B
def fit_gtt(Z, y, seed, n_domains=1, dom=None, lam_air=0.0, **kw):
    set_seed(seed)
    m = build("gtt", Z["train"].shape[2], 1, n_domains=n_domains, domain_adversarial=False, **kw)
    if lam_air > 0:
        from .novel.air import train_air
        m, hist, tt = train_air(m, Z["train"], y["train"], dom, Z["val"], y["val"], DEV, lam=lam_air,
                                epochs=BUDGET["epochs"], batch_size=BUDGET["batch"], patience=BUDGET["patience"], seed=seed)
    else:
        m, hist, tt = train_model(m, Z["train"], y["train"], Z["val"], y["val"], DEV, epochs=BUDGET["epochs"],
                                  batch_size=BUDGET["batch"], patience=BUDGET["patience"], seed=seed)
    lv, lt = predict_logits(m, Z["val"], DEV), predict_logits(m, Z["test"], DEV)
    ts = TemperatureScaler().fit(lv, y["val"])
    return m, {"pv": ts.transform(lv), "pt": ts.transform(lt), "T": ts.T, "hist": hist, "time": tt,
               "thr": select_threshold(y["val"], ts.transform(lv))}


TREES = ["logreg", "rf", "xgboost", "lightgbm"]


def tree_params(name):
    from .config import load_config
    prm = dict(load_config()["models"]["classical"][name])
    if name == "rf":
        prm.update(n_estimators=BUDGET["rf_trees"], max_samples=0.5)
    if name == "xgboost":
        prm["n_estimators"] = 300
        if os.environ.get("RXIDS_XGB_DEVICE"):          # optional device for XGBoost, e.g. "cuda" (results differ slightly from CPU)
            prm["device"] = os.environ["RXIDS_XGB_DEVICE"]
    return prm


def stage_B():
    unsw, ton = corpora()
    rows = []
    for c, protos in [(unsw, ["official", "official_dedup"]), (ton, ["random", "dedup_random", "host_disjoint"])]:
        for pr in protos:
            pt = splits(c, pr)
            y = {k: c.y[v] for k, v in pt.items()}
            for space in ["native", "bridge"]:
                Z, _ = design(c, pt, space)
                for name in TREES:
                    for seed in (BUDGET["seeds_tree"] if name not in ("logreg",) else [0]):
                        t0 = time.perf_counter()
                        clf = build_classical(name, tree_params(name), seed).fit(Z["train"][:, 0], y["train"])
                        thr = select_threshold(y["val"], clf.predict_proba(Z["val"][:, 0])[:, 1])
                        pt_ = clf.predict_proba(Z["test"][:, 0])[:, 1]
                        rows.append({"corpus": c.name, "protocol": pr, "space": space, "model": name, "seed": seed,
                                     "train_s": time.perf_counter() - t0, **detection_metrics(y["test"], pt_, thr)})
                        np.save(p("preds", f"B_{c.name}_{pr}_{space}_{name}_s{seed}.npy"), pt_)
                for seed in BUDGET["seeds_deep"]:
                    m, o = fit_gtt(Z, y, seed)
                    rows.append({"corpus": c.name, "protocol": pr, "space": space, "model": "gtt", "seed": seed,
                                 "train_s": o["time"], "epochs": len(o["hist"]), "ece": ece(y["test"], o["pt"]),
                                 **detection_metrics(y["test"], o["pt"], o["thr"])})
                    np.save(p("preds", f"B_{c.name}_{pr}_{space}_gtt_s{seed}.npy"), o["pt"])
                np.save(p("preds", f"B_{c.name}_{pr}_y.npy"), y["test"])
                log.info("B %s %s %s done", c.name, pr, space)
                save(pd.DataFrame(rows), "B_in_domain.csv")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C
def pair_designs(src: Corpus, tgt: Corpus, alt=False, seed=0):
    ps = splits(src, "official" if src.name == "UNSW-NB15" else "dedup_random", seed)
    pt_ = splits(tgt, "official" if tgt.name == "UNSW-NB15" else "dedup_random", seed)
    Zs, pre = design(src, ps, "bridge", alt=alt and src.name == "TON_IoT")
    Xt = (tgt.Xb_alt if (alt and tgt.name == "TON_IoT") else tgt.Xb).iloc[pt_["test"]]
    return Zs, {k: src.y[v] for k, v in ps.items()}, pre.transform(Xt)[:, None, :], tgt.y[pt_["test"]], pre


def stage_C():
    unsw, ton = corpora()
    rows = []
    for alt in [False, True]:
        for src, tgt in [(unsw, ton), (ton, unsw)]:
            for seed in BUDGET["seeds_tree"]:
                Zs, ys, Xt, yt, _ = pair_designs(src, tgt, alt, seed)
                for name in ["rf", "xgboost"]:
                    clf = build_classical(name, tree_params(name), seed).fit(Zs["train"][:, 0], ys["train"])
                    thr = select_threshold(ys["val"], clf.predict_proba(Zs["val"][:, 0])[:, 1])
                    mi = detection_metrics(ys["test"], clf.predict_proba(Zs["test"][:, 0])[:, 1], thr)
                    mo = detection_metrics(yt, clf.predict_proba(Xt[:, 0])[:, 1], thr)
                    rows.append({"mapping": "ton_payload_bytes" if alt else "ip_bytes", "source": src.name, "target": tgt.name, "model": name,
                                 "seed": seed, "in_f1": mi["f1"], "in_mcc": mi["mcc"], **{f"tgt_{k}": mo[k] for k in ["f1", "mcc", "roc_auc", "recall", "fpr"]}})
                m, o = fit_gtt(Zs, ys, seed)
                pt = sigmoid(predict_logits(m, Xt, DEV) / o["T"])
                mi = detection_metrics(ys["test"], o["pt"], o["thr"]); mo = detection_metrics(yt, pt, o["thr"])
                rows.append({"mapping": "ton_payload_bytes" if alt else "ip_bytes", "source": src.name, "target": tgt.name, "model": "gtt",
                             "seed": seed, "in_f1": mi["f1"], "in_mcc": mi["mcc"], **{f"tgt_{k}": mo[k] for k in ["f1", "mcc", "roc_auc", "recall", "fpr"]}})
            save(pd.DataFrame(rows), "C_cross_corpus.csv")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ pooled design (D, E, F)
def pooled(seed=0, cap_train=None):
    unsw, ton = corpora()
    pu, pt_ = splits(unsw, "official", seed), splits(ton, "dedup_random", seed)
    X = pd.concat([unsw.Xb, ton.Xb], ignore_index=True)
    off = len(unsw.y)
    parts = {k: np.r_[pu[k], pt_[k] + off] for k in pu}
    y_all, d_all = np.r_[unsw.y, ton.y], np.r_[np.zeros(len(unsw.y), int), np.ones(len(ton.y), int)]
    pre = Preprocessor(categorical=BR_CAT).fit(X.iloc[parts["train"]])
    Z = {k: pre.transform(X.iloc[v])[:, None, :] for k, v in parts.items()}
    y = {k: y_all[v] for k, v in parts.items()}
    dom = {k: d_all[v] for k, v in parts.items()}
    return Z, y, dom, pre


def pooled_ensemble():
    f = p("cache", "pooled_ensemble.pkl")
    if f.exists():
        return pickle.load(open(f, "rb"))
    Z, y, dom, pre = pooled(0)
    models, outs = [], []
    for s in range(BUDGET["ens"]):
        m, o = fit_gtt(Z, y, s)
        torch.save(m.state_dict(), p("cache", f"pooled_gtt_s{s}.pt")); models.append(m.cpu()); outs.append(o)
    pv = np.stack([o["pv"] for o in outs]); pt = np.stack([o["pt"] for o in outs])
    thr = float(np.mean([o["thr"] for o in outs]))
    res = {"Z": Z, "y": y, "dom": dom, "pre": pre, "pv": pv, "pt": pt, "thr": thr, "T": [o["T"] for o in outs],
           "metrics": [detection_metrics(y["test"], o["pt"], o["thr"]) for o in outs]}
    pickle.dump({**res, "state": [m.state_dict() for m in models]}, open(f, "wb"))
    return {**res, "state": [m.state_dict() for m in models]}


def load_member(R, s=0):
    m = build("gtt", R["Z"]["train"].shape[2], 1, n_domains=1)
    m.load_state_dict(R["state"][s]); return m.to(DEV).eval()


# ------------------------------------------------------------------ D
def explain_all(m, X, bg, seed=0):
    from .xai.explainers import run_explainer

    cfg = {"ig_steps": 64, "shap_nsamples": BUDGET["shap_nsamples"], "lime_num_samples": BUDGET["lime_samples"]}
    S, SG, conf = {}, {}, []
    for meth in ["ig", "deeplift", "shap_kernel", "lime", "random"]:
        s, sg, c = run_explainer(meth, m, X, bg, DEV, cfg, seed=seed)
        S[meth], SG[meth] = s, sg; conf.append(c)
    return S, SG, conf


def pick_alerts(R, split, n, seed=0, per_domain=True):
    rng = np.random.default_rng(seed)
    pm = R["pv" if split == "val" else "pt"].mean(0)
    flag = pm >= R["thr"]
    out = []
    for d in ([0, 1] if per_domain else [None]):
        cand = np.flatnonzero(flag & (R["y"][split] == 1) & ((R["dom"][split] == d) if d is not None else True))
        out.append(rng.choice(cand, min(n, len(cand)), replace=False))
    return np.concatenate(out)


def stage_D():
    from .novel.cder_test import permutation_test
    from .novel.fwc import consensus, equal_minmax_consensus, fit_weights
    from .reliability.counterfactual import evaluate_counterfactuals
    from .reliability.metrics import cder, faithfulness_table, infidelity, pairwise_agreement, stability_under_noise
    from .xai.explainers import model_prob_fn, run_explainer

    R = pooled_ensemble()
    m = load_member(R)
    f = model_prob_fn(m, DEV, 1, R["Z"]["train"].shape[2])
    rng = np.random.default_rng(0)
    Ztr = R["Z"]["train"]
    bg = Ztr[rng.choice(len(Ztr), BUDGET["bg"], replace=False)]
    benign = Ztr[R["y"]["train"] == 0][rng.choice((R["y"]["train"] == 0).sum(), 500, replace=False)]
    n = BUDGET["n_alerts"] // 2
    res = {}
    for split in ["val", "test"]:
        idx = pick_alerts(R, split, n)
        X = R["Z"][split][idx]
        S, SG, conf = explain_all(m, X, bg)
        ft, curves = faithfulness_table(f, X, S, benign, ops=("mean", "marginal", "knn_conditional"), steps=BUDGET["del_steps"])
        res[split] = (idx, X, S, SG, ft, curves, conf)
        pickle.dump(res[split], open(p("cache", f"D_{split}.pkl"), "wb"))
    idx, X, S, SG, ft, curves, conf = res["test"]
    save(pd.DataFrame(conf), "D_xai_configurations.csv")
    save(ft.drop(columns="deletion_auc_per_sample"), "D_faithfulness.csv")
    save(pd.DataFrame([{"method": mm, "operator": op, "frac_removed": a, "p_deletion": b, "p_insertion": c}
                       for (mm, op), (fr, cd, ci) in curves.items() for a, b, c in zip(fr, cd, ci)]), "D_faithfulness_curves.csv")
    # significance vs random (per operator)
    from .statistics.tests import holm, wilcoxon_paired
    tests = []
    for op in ["mean", "marginal", "knn_conditional"]:
        r = ft[(ft.method == "random") & (ft.operator == op)].deletion_auc_per_sample.iloc[0]
        for mm in ["ig", "deeplift", "shap_kernel", "lime"]:
            a = ft[(ft.method == mm) & (ft.operator == op)].deletion_auc_per_sample.iloc[0]
            tests.append({"method": mm, "operator": op, **wilcoxon_paired(a, r)})
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p.tolist()); save(tests, "D_faithfulness_tests.csv")
    # rank of methods per operator (does the verdict depend on the operator?)
    piv = ft.pivot_table(index="method", columns="operator", values="deletion_auc")
    jdump({"spearman_mean_vs_knn": float(piv["mean"].corr(piv["knn_conditional"], method="spearman")),
           "spearman_marginal_vs_knn": float(piv["marginal"].corr(piv["knn_conditional"], method="spearman")),
           "rank_by_operator": piv.rank().to_dict()}, "D_operator_rank_agreement.json")
    save(pd.DataFrame(pairwise_agreement(S, 5)), "D_agreement.csv")
    inf = [{"method": mm, "infidelity": float(np.mean(infidelity(f, X, SG[mm], sigma=0.1, n_pert=64)))} for mm in S]
    save(pd.DataFrame(inf), "D_infidelity.csv")
    stab = []
    for mm in ["ig", "deeplift", "shap_kernel", "lime", "random"]:
        fn = lambda Xx, mm=mm: run_explainer(mm, m, Xx, bg, DEV, {"shap_nsamples": BUDGET["shap_nsamples"], "lime_num_samples": BUDGET["lime_samples"]})[0]
        tau, jac = stability_under_noise(fn, X[:60], sigma=0.05)
        stab.append({"method": mm, "kendall_mean": np.nanmean(tau), "kendall_sd": np.nanstd(tau), "top5_jaccard": np.mean(jac)})
    save(pd.DataFrame(stab), "D_stability.csv")
    # FWC: weights from validation faithfulness (kNN operator), evaluated on test
    ftv = res["val"][4]
    kv = ftv[ftv.operator == "knn_conditional"].set_index("method")
    gains = {mm: float(kv.loc["random", "deletion_auc"] - kv.loc[mm, "deletion_auc"]) for mm in ["ig", "deeplift", "shap_kernel", "lime"]}
    w, fallback = fit_weights(gains)
    Sc = dict(S)
    Sc["fwc"] = consensus(S, w)
    Sc["equal_minmax"] = equal_minmax_consensus(S, ["ig", "deeplift", "shap_kernel", "lime"])
    fc, _ = faithfulness_table(f, X, {k: Sc[k] for k in ["fwc", "equal_minmax", "ig", "deeplift", "shap_kernel", "lime", "random"]},
                               benign, ops=("knn_conditional", "mean"), steps=BUDGET["del_steps"])
    t2 = []
    for op in ["knn_conditional", "mean"]:
        a = fc[(fc.method == "fwc") & (fc.operator == op)].deletion_auc_per_sample.iloc[0]
        b = fc[(fc.method == "equal_minmax") & (fc.operator == op)].deletion_auc_per_sample.iloc[0]
        t2.append({"operator": op, "comparison": "fwc_vs_equal_minmax", **wilcoxon_paired(a, b)})
    save(fc.drop(columns="deletion_auc_per_sample"), "D_fwc_faithfulness.csv"); save(pd.DataFrame(t2), "D_fwc_tests.csv")
    jdump({"val_gains": gains, "weights": w, "fallback_equal": fallback}, "D_fwc_weights.json")
    # CDER: UNSW alerts vs TON alerts, same pooled model
    dom = R["dom"]["test"][idx]
    cd = []
    for mm in ["ig", "deeplift", "shap_kernel", "lime"]:
        A, B = S[mm][dom == 0], S[mm][dom == 1]
        cd.append({"method": mm, **cder(A, B, n_boot=BUDGET["n_boot"]), **{f"perm_{k}": v for k, v in permutation_test(A, B, B=BUDGET["n_perm"]).items()}})
    save(pd.DataFrame(cd), "D_cder_pooled.csv")
    names = list(R["pre"].feature_names)
    gp = pd.DataFrame({"feature": names, **{f"{mm}_UNSW": (S[mm][dom == 0] / (S[mm][dom == 0].sum(1, keepdims=True) + 1e-12)).mean(0) for mm in ["ig", "shap_kernel"]},
                       **{f"{mm}_TON": (S[mm][dom == 1] / (S[mm][dom == 1].sum(1, keepdims=True) + 1e-12)).mean(0) for mm in ["ig", "shap_kernel"]}})
    save(gp, "D_global_profiles_by_domain.csv")
    # counterfactuals
    d = X.shape[2]
    lower = np.full(d, -np.inf, dtype=np.float32)
    for j, nme in enumerate(R["pre"].num_cols):
        lower[j] = (0 - R["pre"].mu[nme]) / (R["pre"].sd[nme] + 1e-8)
    mutable = np.array([("=" not in nm) for nm in names])
    cf = evaluate_counterfactuals(m, X[:100], benign, DEV, mutable, R["thr"], lower=lower)
    cf["domain"] = dom[:100]
    save(cf, "D_counterfactuals.csv")
    return ft


# ------------------------------------------------------------------ E
def stage_E():
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from .novel import cer, erp
    from .novel.fwc import consensus, fit_weights
    from .reliability.metrics import Replacer, deletion_insertion
    from .xai.explainers import model_prob_fn

    R = pooled_ensemble()
    m = load_member(R)
    f = model_prob_fn(m, DEV, 1, R["Z"]["train"].shape[2])
    rng = np.random.default_rng(1)
    Ztr = R["Z"]["train"]
    benign = Ztr[R["y"]["train"] == 0][rng.choice((R["y"]["train"] == 0).sum(), 500, replace=False)]
    rep = Replacer(benign, "knn_conditional")
    w = json.load(open(p("D_fwc_weights.json")))["weights"]
    knn = erp.KNNDistance(Ztr[:, 0])
    base = Ztr[rng.choice(len(Ztr), BUDGET["bg"], replace=False)].mean(0, keepdims=True)
    feats, labels = {}, {}
    rows = []
    for split in ["val", "test"]:
        idx, X, S, SG, *_ = pickle.load(open(p("cache", f"D_{split}.pkl"), "rb"))
        full = consensus(S, w)
        gain = np.array([deletion_insertion(f, X[i], S["random"][i], rep, BUDGET["del_steps"])[3]
                         - deletion_insertion(f, X[i], full[i], rep, BUDGET["del_steps"])[3] for i in range(len(X))])
        z, jac = cer.unreliable_labels(S["ig"], full, gain, k=5, jaccard_min=0.5)
        P = R["pv" if split == "val" else "pt"][:, idx]
        st = ensemble_stats(P)
        F = erp.build_features(st["p"], st["std"], R["thr"], knn(X[:, 0]), S["ig"], SG["ig"], f(X), f(base)[0])
        feats[split], labels[split] = F, z
        rows += [{"split": split, "idx": int(i), "domain": int(R["dom"][split][i]), "unreliable": int(a), "jaccard_fast_full": b,
                  "full_gain": g, **dict(zip(erp.FEATURES, fe))} for i, a, b, g, fe in zip(idx, z, jac, gain, F)]
    df = save(pd.DataFrame(rows), "E_alert_reliability.csv")
    model = erp.fit(feats["val"], labels["val"])
    s_erp = {k: model.predict_proba(feats[k])[:, 1] for k in feats}
    s_unc = {k: feats[k][:, 0] for k in feats}
    out = {"unreliable_rate_val": float(labels["val"].mean()), "unreliable_rate_test": float(labels["test"].mean())}
    for k, sc in [("entropy", s_unc), ("erp", s_erp)]:
        try:
            out[f"auroc_{k}_test"] = float(roc_auc_score(labels["test"], sc["test"]))
        except ValueError:
            out[f"auroc_{k}_test"] = float("nan")
    out["spearman_entropy_vs_jaccard_test"] = float(spearmanr(s_unc["test"], df[df.split == "test"].jaccard_fast_full).statistic)
    jdump(out, "E_uaer_erp.json")
    crows, vrows = [], []
    for k, sc in [("entropy", s_unc), ("erp", s_erp)]:
        for a in [0.05, 0.1, 0.2]:
            c = cer.calibrate(sc["val"], labels["val"], a)
            crows.append({"score": k, **c, **{f"test_{kk}": v for kk, v in cer.evaluate(sc["test"], labels["test"], c["lambda"]).items()}})
            allsc = np.r_[sc["val"], sc["test"]]; allz = np.r_[labels["val"], labels["test"]]
            vrows.append({"score": k, **cer.repeated_validity(allsc, allz, a, n_rep=BUDGET["n_rep"])})
    save(pd.DataFrame(crows), "E_cer_calibration.csv"); save(pd.DataFrame(vrows), "E_cer_repeated_validity.csv")
    return out


# ------------------------------------------------------------------ F
def stage_F():
    from .novel.cder_test import permutation_test
    from .xai.explainers import run_explainer

    Z, y, dom, pre = pooled(0)
    rows = []
    for lam in BUDGET["air_lambdas"]:
        for seed in BUDGET["air_seeds"]:
            m, o = fit_gtt(Z, y, seed, lam_air=lam, dom=dom["train"])
            met = {d: detection_metrics(y["test"][dom["test"] == d], o["pt"][dom["test"] == d], o["thr"]) for d in [0, 1]}
            rng = np.random.default_rng(seed)
            cands = [np.flatnonzero((dom["test"] == d) & (y["test"] == 1) & (o["pt"] >= o["thr"])) for d in [0, 1]]
            sel = [rng.choice(cnd, min(150, len(cnd)), replace=False) for cnd in cands]
            bg = Z["train"][rng.choice(len(Z["train"]), BUDGET["bg"], replace=False)]
            S = [run_explainer("ig", m, Z["test"][s], bg, DEV, {"ig_steps": 32})[0] for s in sel]
            pt = permutation_test(S[0], S[1], B=min(300, BUDGET["n_perm"]), seed=seed)
            rows.append({"lambda": lam, "seed": seed, "f1_UNSW": met[0]["f1"], "f1_TON": met[1]["f1"], "mcc_UNSW": met[0]["mcc"],
                         "mcc_TON": met[1]["mcc"], "cder_tau": pt["tau_obs"], "cder_perm_p": pt["p_value"], "train_s": o["time"]})
            save(pd.DataFrame(rows), "F_air_sweep.csv")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ G, H
def stage_G():
    from .statistics.tests import friedman_nemenyi, mcnemar_exact, pairwise_wilcoxon_holm, summary

    B = pd.read_csv(p("B_in_domain.csv"))
    summ = pd.DataFrame([{"corpus": c, "protocol": pr, "space": sp, "model": mo, "metric": k, **summary(g[k])}
                         for (c, pr, sp, mo), g in B.groupby(["corpus", "protocol", "space", "model"]) for k in ["f1", "mcc", "roc_auc", "fpr"]])
    save(summ, "G_seed_summary.csv")
    mc = []
    for (c, pr, sp), g in B.groupby(["corpus", "protocol", "space"]):
        y = np.load(p("preds", f"B_{c}_{pr}_y.npy"))
        a = np.load(p("preds", f"B_{c}_{pr}_{sp}_gtt_s0.npy")); ta = g[(g.model == "gtt") & (g.seed == 0)].threshold.iloc[0]
        for other in ["xgboost", "rf", "lightgbm", "logreg"]:
            b = np.load(p("preds", f"B_{c}_{pr}_{sp}_{other}_s0.npy")); tb = g[(g.model == other) & (g.seed == 0)].threshold.iloc[0]
            mc.append({"corpus": c, "protocol": pr, "space": sp, "gtt_vs": other, **mcnemar_exact(y, (a >= ta).astype(int), (b >= tb).astype(int))})
    from .statistics.tests import holm
    mc = pd.DataFrame(mc); mc["p_holm"] = holm(mc.p_exact.tolist()); save(mc, "G_mcnemar.csv")
    # Friedman across the 10 (corpus, protocol, space) blocks, models' mean MCC
    piv = B.groupby(["corpus", "protocol", "space", "model"]).mcc.mean().unstack()
    jdump(friedman_nemenyi(piv.dropna(axis=1)), "G_friedman.json")
    save(pairwise_wilcoxon_holm(piv.dropna(axis=1), "gtt"), "G_wilcoxon_blocks.csv")
    return summ


def stage_H():
    from .deployment.benchmark import count_macs, latency, model_size_mb
    R = pooled_ensemble()
    m = load_member(R)
    d = R["Z"]["train"].shape[2]
    rows = latency(m, 1, d, DEV, batch_sizes=(1, 256, 4096), reps=200)
    save(pd.DataFrame(rows).assign(params=count_parameters(m)["trainable"], macs=count_macs(m.cpu(), 1, d), size_mb=model_size_mb(m)), "H_latency.csv")
    conf = pd.read_csv(p("D_xai_configurations.csv"))[["method", "ms_per_sample", "device", "n_explained", "background_size"]]
    save(conf, "H_explanation_latency.csv")
    jdump(environment_report(), "H_environment.json")


STAGES = {"A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D, "E": stage_E, "F": stage_F, "G": stage_G, "H": stage_H}


def run(stages="ABCDEFGH"):
    OUT.mkdir(exist_ok=True)
    (OUT / "PROVENANCE.txt").write_text("real")
    (OUT / "BUDGET.json").write_text(json.dumps(BUDGET, indent=1))
    if isinstance(stages, str):
        stages = list(stages)
    for s in stages:
        t0 = time.perf_counter()
        log.info("=== stage %s ===", s)
        STAGES[s]()
        log.info("stage %s finished in %.1f s", s, time.perf_counter() - t0)


# ------------------------------------------------------------------ B2: reviewer-requested baselines and ablations
def fit_deep(name, Z, y, seed, imbalance="class_weight", **kw):
    from .training.trainer import resample_train
    set_seed(seed)
    m = build(name, Z["train"].shape[2], 1, **kw)
    Ztr, ytr0 = Z["train"], y["train"]
    epochs = BUDGET["epochs"]
    if name == "cnn_lstm":   # the earlier CNN-LSTM costs ~80x GTT per batch on CPU: stratified training subsample
        epochs = BUDGET["cnn_epochs"]
        if BUDGET["cnn_max_train"] and len(ytr0) > BUDGET["cnn_max_train"]:
            from sklearn.model_selection import train_test_split
            keep, _ = train_test_split(np.arange(len(ytr0)), train_size=BUDGET["cnn_max_train"], stratify=ytr0, random_state=seed)
            Ztr, ytr0 = Ztr[keep], ytr0[keep]
    Xtr, ytr = resample_train(Ztr, ytr0, imbalance if imbalance in ("random_oversample", "smote") else "none", seed)
    cw = imbalance in ("class_weight", "smote+class_weight")
    if imbalance == "smote+class_weight":
        Xtr, ytr = resample_train(Ztr, ytr0, "smote", seed)
    m, hist, tt = train_model(m, Xtr, ytr, Z["val"], y["val"], DEV, epochs=epochs, batch_size=BUDGET["batch"],
                              patience=BUDGET["patience"], class_weight=cw, seed=seed)
    lv, lt = predict_logits(m, Z["val"], DEV), predict_logits(m, Z["test"], DEV)
    ts = TemperatureScaler().fit(lv, y["val"])
    thr = select_threshold(y["val"], ts.transform(lv))
    return m, {"pt": ts.transform(lt), "thr": thr, "time": tt, "epochs": len(hist)}


def stage_B2():
    from .training.trainer import resample_train
    unsw, ton = corpora()
    rows = []
    # (1) MLP and the earlier CNN-LSTM (convolution over the feature axis) as additional baselines
    for c, pr, sp in [(unsw, "official", "native"), (unsw, "official", "bridge"), (ton, "dedup_random", "native"), (ton, "host_disjoint", "native")]:
        pt = splits(c, pr); y = {k: c.y[v] for k, v in pt.items()}
        Z, _ = design(c, pt, sp)
        for name in ["mlp", "cnn_lstm"]:
            for seed in (BUDGET["seeds_tree"] if name == "mlp" else BUDGET["cnn_seeds"]):
                _, o = fit_deep(name, Z, y, seed)
                rows.append({"experiment": "baseline", "corpus": c.name, "protocol": pr, "space": sp, "model": name, "seed": seed,
                             "train_s": o["time"], "epochs_run": o["epochs"], **detection_metrics(y["test"], o["pt"], o["thr"])})
                np.save(p("preds", f"B_{c.name}_{pr}_{sp}_{name}_s{seed}.npy"), o["pt"])
            save(pd.DataFrame(rows), "B2_extra.csv")
    # (2) feature-order permutation with retraining: CNN over features vs GTT (column-order invariant)
    c, pr = ton, "dedup_random"
    pt = splits(c, pr); y = {k: c.y[v] for k, v in pt.items()}
    Z, _ = design(c, pt, "native")
    rng = np.random.default_rng(0)
    for r in range(BUDGET["feat_perms"]):
        perm = np.arange(Z["train"].shape[2]) if r == 0 else rng.permutation(Z["train"].shape[2])
        Zp = {k: v[:, :, perm] for k, v in Z.items()}
        for name in ["cnn_lstm", "gtt"]:
            _, o = fit_deep(name, Zp, y, 0, **({"n_domains": 1} if name == "gtt" else {}))
            rows.append({"experiment": "feature_order", "corpus": c.name, "protocol": pr, "space": "native", "model": name, "seed": 0,
                         "permutation": r, **detection_metrics(y["test"], o["pt"], o["thr"])})
        save(pd.DataFrame(rows), "B2_extra.csv")
    # (3) imbalance treatments (training rows only), incl. the earlier SMOTE + class-weight combination
    Zb, _ = design(c, pt, "native")
    for imb in ["none", "class_weight", "random_oversample", "smote", "smote+class_weight"]:
        for seed in BUDGET["imb_seeds"]:
            _, o = fit_deep("gtt", Zb, y, seed, imbalance=imb, n_domains=1)
            rows.append({"experiment": "imbalance", "corpus": c.name, "protocol": pr, "space": "native", "model": "gtt", "seed": seed,
                         "treatment": imb, **detection_metrics(y["test"], o["pt"], o["thr"])})
            Xr, yr = resample_train(Zb["train"], y["train"], "smote" if "smote" in imb else ("random_oversample" if imb == "random_oversample" else "none"), seed)
            prm = tree_params("xgboost")
            if "class_weight" in imb:
                prm["scale_pos_weight"] = float((yr == 0).sum() / max((yr == 1).sum(), 1))
            clf = build_classical("xgboost", prm, seed).fit(Xr[:, 0], yr)
            thr = select_threshold(y["val"], clf.predict_proba(Zb["val"][:, 0])[:, 1])
            rows.append({"experiment": "imbalance", "corpus": c.name, "protocol": pr, "space": "native", "model": "xgboost", "seed": seed,
                         "treatment": imb, **detection_metrics(y["test"], clf.predict_proba(Zb["test"][:, 0])[:, 1], thr)})
        save(pd.DataFrame(rows), "B2_extra.csv")
    # (4) shortcut ablation: re-insert ports (identifier-like fields) into TON_IoT native features
    _, _, raw = load_raw()
    for prr in ["dedup_random", "host_disjoint"]:
        pt2 = splits(c, prr); y2 = {k: c.y[v] for k, v in pt2.items()}
        for with_ports in [False, True]:
            Xn = c.Xn.copy()
            if with_ports:
                Xn["src_port"], Xn["dst_port"] = raw.src_port.values, raw.dst_port.values
            pre = Preprocessor(categorical=c.cats_n).fit(Xn.iloc[pt2["train"]])
            Z2 = {k: pre.transform(Xn.iloc[v])[:, None, :] for k, v in pt2.items()}
            for seed in BUDGET["port_seeds"]:
                clf = build_classical("xgboost", tree_params("xgboost"), seed).fit(Z2["train"][:, 0], y2["train"])
                thr = select_threshold(y2["val"], clf.predict_proba(Z2["val"][:, 0])[:, 1])
                rows.append({"experiment": "shortcut_ports", "corpus": c.name, "protocol": prr, "space": "native", "model": "xgboost",
                             "seed": seed, "treatment": "with_ports" if with_ports else "without_ports",
                             **detection_metrics(y2["test"], clf.predict_proba(Z2["test"][:, 0])[:, 1], thr)})
        save(pd.DataFrame(rows), "B2_extra.csv")
    return pd.DataFrame(rows)


def stage_G2():
    """Family-wise detection rates (TON_IoT) and bootstrap 95% CIs (host-clustered for TON_IoT)."""
    from .evaluation.metrics import fast_bootstrap_ci, family_recall
    unsw, ton = corpora()
    B = pd.read_csv(p("B_in_domain.csv"))
    fam, ci = [], []
    for c, protos in [(unsw, ["official", "official_dedup"]), (ton, ["random", "dedup_random", "host_disjoint"])]:
        for pr in protos:
            te = splits(c, pr)["test"]
            y = c.y[te]
            for sp in ["native", "bridge"]:
                for mo in ["gtt", "xgboost", "rf"]:
                    f = p("preds", f"B_{c.name}_{pr}_{sp}_{mo}_s0.npy")
                    if not f.exists():
                        continue
                    pr_ = np.load(f); thr = B[(B.corpus == c.name) & (B.protocol == pr) & (B.space == sp) & (B.model == mo) & (B.seed == 0)].threshold.iloc[0]
                    if c.name == "TON_IoT":
                        fr = family_recall(y, pr_, c.family[te].astype(str), thr)
                        fr.insert(0, "model", mo); fr.insert(0, "space", sp); fr.insert(0, "protocol", pr); fam.append(fr)
                    cl = c.groups[te] if c.name == "TON_IoT" else None
                    res = fast_bootstrap_ci(y, pr_, thr, cl, n_boot=BUDGET["n_boot"])
                    for metric, (pt_, lo, hi) in res.items():
                        ci.append({"corpus": c.name, "protocol": pr, "space": sp, "model": mo, "metric": metric, "point": pt_,
                                   "n_test": len(te), "n_clusters": int(len(np.unique(cl))) if cl is not None else len(te),
                                   "ci_low": lo, "ci_high": hi, "resampling": "source hosts" if cl is not None else "flows"})
    save(pd.concat(fam), "G2_family_recall_TON.csv"); save(pd.DataFrame(ci), "G2_bootstrap_ci.csv")


STAGES.update({"B2": stage_B2, "G2": stage_G2})
