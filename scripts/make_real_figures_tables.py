"""Figures (figures_real/) and LaTeX tables/macros (manuscript/generated/) from results_real/*.csv.
Every number in the manuscript comes from here. Refuses to run unless results_real/PROVENANCE.txt == 'real'.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import os
_RES = os.environ.get("RXIDS_RESULTS", "results_real")   # results_quick -> figures_quick/, generated_quick/
R = ROOT / _RES
FIG, GEN = (ROOT / "figures_real", ROOT / "manuscript" / "generated") if _RES == "results_real" else \
           (ROOT / _RES.replace("results", "figures"), ROOT / _RES / "generated")
FIG.mkdir(exist_ok=True); GEN.mkdir(parents=True, exist_ok=True)
assert (R / "PROVENANCE.txt").read_text().strip() == "real", "results are not from a real run"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "legend.frameon": False, "axes.titlesize": 8})
C = ["#1f4e79", "#c55a11", "#548235", "#7030a0", "#bf9000", "#7f7f7f", "#2e75b6", "#a50021"]
MACROS = {}
NICE = {"ig": "IG", "deeplift": "DeepLIFT", "shap_kernel": "Kernel SHAP", "lime": "LIME", "random": "Random",
        "fwc": "FWC (ours)", "equal_minmax": "Equal-weight (old)", "gtt": "GTT", "xgboost": "XGBoost", "rf": "RF",
        "lightgbm": "LightGBM", "logreg": "LogReg", "knn_conditional": "kNN-conditional", "mean": "mean", "marginal": "marginal"}


_W = "Zero One Two Three Four Five Six Seven Eight Nine".split()


def mac(name, val, fmt="{:.3f}"):
    import re as _re
    name = _re.sub(r"\d", lambda m: _W[int(m.group())], name)  # LaTeX command names cannot contain digits
    MACROS[name] = fmt.format(val) if isinstance(val, (float, int, np.floating, np.integer)) else str(val)


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{e}", bbox_inches="tight")
    plt.close(fig)


def tex_table(df, name, caption, label, fmt="{:.3f}", colfmt=None):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "--" if pd.isna(v) else fmt.format(v))
    cols = colfmt or "l" * len(df.columns)
    body = " \\\\\n".join(" & ".join(str(v).replace("_", "\\_").replace("%", "\\%") for v in r) for r in df.values.tolist())
    head = " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in df.columns)
    (GEN / f"{name}.tex").write_text(
        f"\\begin{{center}}\\captionof{{table}}{{{caption}}}\\label{{{label}}}\\small\n"
        f"\\adjustbox{{max width=\\linewidth}}{{\\begin{{tabular}}{{{cols}}}\\hline\n{head} \\\\\\hline\n{body} \\\\\\hline\n\\end{{tabular}}}}\n\\end{{center}}\n")


def ms(x):
    return f"{np.mean(x):.3f} $\\pm$ {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}"


# ---------------- A
inv = pd.read_csv(R / "A_inventory.csv"); au = pd.read_csv(R / "A_split_audit.csv")
sep = json.load(open(R / "A_corpus_separability_bridge.json"))
for _, r in inv.iterrows():
    k = "Unsw" if r.corpus.startswith("UNSW") else "Ton"
    mac(f"N{k}", f"{int(r.records):,}"); mac(f"Att{k}", 100 * r.attack_frac, "{:.1f}")
for _, r in au.iterrows():
    k = ("Unsw" if r.corpus.startswith("UNSW") else "Ton") + r.protocol.title().replace("_", "")
    mac(f"Ident{k}", 100 * r.test_identical_to_train_frac, "{:.1f}")
    mac(f"Dup{('Unsw' if r.corpus.startswith('UNSW') else 'Ton')}", 100 * r.dataset_dup_frac, "{:.1f}")
mac("SepBenign", sep["label0"], "{:.4f}"); mac("SepAttack", sep["label1"], "{:.4f}")
t = au[["corpus", "protocol", "n_train", "n_val", "n_test", "attack_test", "test_identical_to_train_frac", "test_hosts_seen_in_train_frac"]].copy()
t.columns = ["Corpus", "Protocol", "Train", "Val", "Test", "Attack share (test)", "Test rows identical to train", "Test hosts seen in train"]
tex_table(t, "tab_audit", "Leakage audit of the split protocols (computed on the real files).", "tab:audit")

# ---------------- B
B = pd.read_csv(R / "B_in_domain.csv")
g = B.groupby(["corpus", "protocol", "space", "model"])
tb = g.mcc.agg(["mean", "std"]).reset_index()
tb["MCC"] = tb["mean"].map("{:.3f}".format) + " $\\pm$ " + tb["std"].fillna(0).map("{:.3f}".format)
tb["F1"] = g.f1.mean().values; tb["FPR"] = g.fpr.mean().values
piv = tb.pivot_table(index=["corpus", "protocol", "space"], columns="model", values="MCC", aggfunc="first").reset_index()
piv = piv[["corpus", "protocol", "space"] + [m for m in ["logreg", "rf", "xgboost", "lightgbm", "gtt"] if m in piv]]
piv.columns = ["Corpus", "Protocol", "Space"] + [NICE.get(c, c) for c in piv.columns[3:]]
tex_table(piv, "tab_detection", "In-domain detection: MCC (mean $\\pm$ sd over seeds) per corpus, split protocol and feature space.", "tab:detection")
for (c, pr, sp), gg in B[B.model == "gtt"].groupby(["corpus", "protocol", "space"]):
    k = ("Unsw" if c.startswith("UNSW") else "Ton") + pr.title().replace("_", "") + sp.title()
    mac(f"GttMccSd{k}", gg.mcc.std());
    mac(f"GttMcc{k}", gg.mcc.mean()); mac(f"GttFone{k}", gg.f1.mean()); mac(f"GttFpr{k}", 100 * gg.fpr.mean(), "{:.2f}")
for (c, pr, sp), gg in B[B.model == "xgboost"].groupby(["corpus", "protocol", "space"]):
    k = ("Unsw" if c.startswith("UNSW") else "Ton") + pr.title().replace("_", "") + sp.title()
    mac(f"XgbMcc{k}", gg.mcc.mean()); mac(f"XgbMccSd{k}", gg.mcc.std())
for _mo, _nm in [("rf", "Rf"), ("lightgbm", "Lgbm")]:
    for (c, pr, sp), gg in B[B.model == _mo].groupby(["corpus", "protocol", "space"]):
        k = ("Unsw" if c.startswith("UNSW") else "Ton") + pr.title().replace("_", "") + sp.title()
        mac(f"{_nm}Mcc{k}", gg.mcc.mean()); mac(f"{_nm}MccSd{k}", gg.mcc.std())
mac("NSeedsB", int(B[B.model == "gtt"].groupby(["corpus", "protocol", "space"]).seed.nunique().min()), "{}")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, cor in zip(axs, ["UNSW-NB15", "TON_IoT"]):
    d = B[(B.corpus == cor) & (B.space == "native")]
    prot = list(dict.fromkeys(d.protocol))
    for i, m in enumerate(["logreg", "rf", "xgboost", "lightgbm", "gtt"]):
        v = [d[(d.protocol == q) & (d.model == m)].mcc.mean() for q in prot]
        e = [d[(d.protocol == q) & (d.model == m)].mcc.std() for q in prot]
        ax.bar(np.arange(len(prot)) + i * 0.16, v, 0.16, yerr=np.nan_to_num(e), label=NICE[m], color=C[i], capsize=1.5)
    ax.set_xticks(np.arange(len(prot)) + 0.32, prot); ax.set_title(cor + " (native features)"); ax.set_ylabel("MCC")
    ax.set_ylim(max(0, min(B.mcc.min() - 0.05, 0.9)), 1.0)
axs[0].legend(fontsize=6, ncol=2)
save(fig, "fig2_detection_protocols")

# ---------------- C
Cc = pd.read_csv(R / "C_cross_corpus.csv")
tc = Cc.groupby(["mapping", "source", "target", "model"]).agg(in_mcc=("in_mcc", "mean"), tgt_mcc=("tgt_mcc", "mean"),
                                                             tgt_auc=("tgt_roc_auc", "mean"), tgt_recall=("tgt_recall", "mean"), tgt_fpr=("tgt_fpr", "mean")).reset_index()
tc.columns = ["Byte mapping", "Source", "Target", "Model", "In-domain MCC", "Target MCC", "Target ROC-AUC", "Target recall", "Target FPR"]
tex_table(tc, "tab_cross", "Cross-corpus transfer in the Semantic-Bridge space (mean over seeds); target data use source statistics only.", "tab:cross")
for (mp, s, tg, m), gg in Cc.groupby(["mapping", "source", "target", "model"]):
    k = ("U2T" if s.startswith("UNSW") else "T2U") + ("Ip" if mp == "ip_bytes" else "Pay") + NICE.get(m, m).replace(" ", "")
    mac(f"XTgtMccSd{k}", gg.tgt_mcc.std());
    mac(f"XTgtMcc{k}", gg.tgt_mcc.mean()); mac(f"XInMcc{k}", gg.in_mcc.mean()); mac(f"XTgtAuc{k}", gg.tgt_roc_auc.mean())

# ---------------- D
F = pd.read_csv(R / "D_faithfulness.csv"); Ft = pd.read_csv(R / "D_faithfulness_tests.csv")
tf = F.pivot_table(index="method", columns="operator", values="deletion_gain_vs_random").reindex(["ig", "deeplift", "shap_kernel", "lime", "random"])
tf = tf[["mean", "marginal", "knn_conditional"]].reset_index()
tf["method"] = tf.method.map(NICE); tf.columns = ["Explainer", "Gain (mean)", "Gain (marginal)", "Gain (kNN-cond.)"]
ins = F.pivot_table(index="method", columns="operator", values="insertion_auc").reindex(["ig", "deeplift", "shap_kernel", "lime", "random"])
tf["Insertion AUC (kNN)"] = ins["knn_conditional"].values
st = pd.read_csv(R / "D_stability.csv").set_index("method").reindex(["ig", "deeplift", "shap_kernel", "lime", "random"])
inf = pd.read_csv(R / "D_infidelity.csv").set_index("method").reindex(["ig", "deeplift", "shap_kernel", "lime", "random"])
tf["Stability $\\tau$"] = st.kendall_mean.values; tf["Infidelity"] = inf.infidelity.values
conf = pd.read_csv(R / "D_xai_configurations.csv").set_index("method")
tf["ms / alert"] = [conf.loc[m, "ms_per_sample"] for m in ["ig", "deeplift", "shap_kernel", "lime", "random"]]
tex_table(tf, "tab_faith", "Explanation reliability of the pooled GTT detector on test alerts: deletion-AUC gain over the random ranking under three replacement operators (higher is better), insertion AUC, stability under noise, infidelity (lower is better) and cost.", "tab:faith")
for _, r in F.iterrows():
    if r.method != "random":
        mac(f"Gain{NICE[r.method].replace(' ', '').replace('-', '')}{r.operator.replace('_', '').title()}", r.deletion_gain_vs_random)
opr = json.load(open(R / "D_operator_rank_agreement.json"))
mac("OpRankMeanKnn", opr["spearman_mean_vs_knn"], "{:.2f}"); mac("OpRankMargKnn", opr["spearman_marginal_vs_knn"], "{:.2f}")
mac("NSigKnn", int(((Ft.operator == "knn_conditional") & (Ft.p_holm < 0.05) & (Ft.cliffs_delta < 0)).sum()), "{}")
mac("NSigMean", int(((Ft.operator == "mean") & (Ft.p_holm < 0.05) & (Ft.cliffs_delta < 0)).sum()), "{}")
curves = pd.read_csv(R / "D_faithfulness_curves.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, op in zip(axs, ["mean", "marginal", "knn_conditional"]):
    for i, m in enumerate(["ig", "deeplift", "shap_kernel", "lime", "random"]):
        d = curves[(curves.operator == op) & (curves.method == m)]
        ax.plot(d.frac_removed, d.p_deletion, color=C[i] if m != "random" else "k", ls="--" if m == "random" else "-", lw=1.2, label=NICE[m])
    ax.set_title(f"Deletion, {NICE[op]} replacement"); ax.set_xlabel("fraction of features removed")
axs[0].set_ylabel("P(attack)"); axs[0].legend(fontsize=6)
save(fig, "fig3_deletion_operators")
fw = pd.read_csv(R / "D_fwc_faithfulness.csv"); fwt = pd.read_csv(R / "D_fwc_tests.csv"); fwj = json.load(open(R / "D_fwc_weights.json"))
k = fw[fw.operator == "knn_conditional"].set_index("method")
_ff = pd.read_csv(R / "D_fwc_faithfulness.csv").set_index(["method", "operator"])
mac("ShapDelAucFwcSet", _ff.loc[("shap_kernel", "knn_conditional"), "deletion_auc"])
mac("FwcDelAucMean", _ff.loc[("fwc", "mean"), "deletion_auc"]); mac("EqDelAucMean", _ff.loc[("equal_minmax", "mean"), "deletion_auc"])
mac("FwcVsEqPMean", fwt[fwt.operator == "mean"].p.iloc[0], "{:.1g}")
_ci = pd.read_csv(R / "G2_bootstrap_ci.csv") if (R / "G2_bootstrap_ci.csv").exists() else None
if _ci is not None:
    _h = _ci[(_ci.protocol == "host_disjoint") & (_ci.space == "native") & (_ci.metric == "mcc") & (_ci.model == "gtt")]
    if len(_h):
        mac("HostCiLo", _h.ci_low.iloc[0]); mac("HostCiHi", _h.ci_high.iloc[0]); mac("HostNClusters", int(_h.n_clusters.iloc[0]), "{}")
mac("FwcDelAuc", k.loc["fwc", "deletion_auc"]); mac("EqDelAuc", k.loc["equal_minmax", "deletion_auc"])
mac("FwcVsEqP", fwt[fwt.operator == "knn_conditional"].p.iloc[0], "{:.2g}"); mac("FwcVsEqDelta", fwt[fwt.operator == "knn_conditional"].cliffs_delta.iloc[0], "{:.2f}")
mac("FwcWeights", ", ".join(f"{NICE[m]} {w:.2f}" for m, w in fwj["weights"].items()))
cd = pd.read_csv(R / "D_cder_pooled.csv")
tcd = cd[["method", "kendall", "kendall_ci_low", "kendall_ci_high", "within_source_splithalf_kendall", "perm_p_value", "top10_jaccard"]].copy()
tcd["method"] = tcd.method.map(NICE)
tcd.columns = ["Explainer", "$\\tau$ (UNSW vs TON)", "95\\% CI low", "95\\% CI high", "Split-half $\\tau$ (UNSW)", "Permutation p", "Top-10 Jaccard"]
tex_table(tcd, "tab_cder", "Cross-domain explanation consistency (CDER) of the pooled detector: alerts from UNSW-NB15 vs TON\\_IoT.", "tab:cder")
for _, r in cd.iterrows():
    mac(f"Cder{NICE[r.method].replace(' ', '')}", r.kendall); mac(f"CderP{NICE[r.method].replace(' ', '')}", r.perm_p_value, "{:.3g}")
    mac(f"CderHalf{NICE[r.method].replace(' ', '')}", r.within_source_splithalf_kendall)
gp = pd.read_csv(R / "D_global_profiles_by_domain.csv")
fig, ax = plt.subplots(figsize=(3.6, 3.2))
top = gp.assign(s=gp.shap_kernel_UNSW + gp.shap_kernel_TON).sort_values("s", ascending=False).head(12)[::-1]
ax.barh(np.arange(len(top)) + 0.2, top.shap_kernel_UNSW, 0.4, color=C[0], label="UNSW-NB15 alerts")
ax.barh(np.arange(len(top)) - 0.2, top.shap_kernel_TON, 0.4, color=C[1], label="TON_IoT alerts")
ax.set_yticks(np.arange(len(top)), top.feature); ax.set_xlabel("mean normalised |SHAP|"); ax.legend(fontsize=6)
save(fig, "fig4_profiles_by_domain")
cf = pd.read_csv(R / "D_counterfactuals.csv")
mac("CfValid", 100 * cf.valid.mean(), "{:.0f}"); mac("CfSparsity", cf.sparsity.median(), "{:.0f}")
mac("CfDepViol", 100 * (cf.dependency_violation > 1).mean(), "{:.0f}"); mac("CfDepMed", cf.dependency_violation.median(), "{:.1f}")

# ---------------- E
E = json.load(open(R / "E_uaer_erp.json")); cer = pd.read_csv(R / "E_cer_calibration.csv"); rv = pd.read_csv(R / "E_cer_repeated_validity.csv")
mac("UnrelRate", 100 * E["unreliable_rate_test"], "{:.0f}"); mac("AurocEnt", E["auroc_entropy_test"], "{:.2f}"); mac("AurocErp", E["auroc_erp_test"], "{:.2f}")
mac("SpearEntJac", E["spearman_entropy_vs_jaccard_test"], "{:.2f}")
tcer = cer[["score", "alpha", "cal_fast_share", "test_risk_joint", "test_fast_share", "test_unreliable_given_fast"]].merge(
    rv[["score", "alpha", "mean_test_risk", "q95_test_risk", "mean_fast_share"]], on=["score", "alpha"])
tcer.columns = ["Score", "$\\alpha$", "Fast share (cal)", "Risk (test)", "Fast share (test)", "Unreliable $|$ fast", "Mean risk (500 splits)", "95th pct risk", "Mean fast share"]
tex_table(tcer, "tab_cer", "Conformal explanation routing: ERP was fitted and CER calibrated on the validation alerts and evaluated on the held-out test alerts; the repeated splits pool validation and test alerts, so for ERP (but not for entropy) the scores of validation alerts are in-sample. Target risk $\\alpha$ = P(fast explanation and unreliable).", "tab:cer")
for _, r in rv.iterrows():
    k = ("Erp" if r.score == "erp" else "Ent") + str(int(round(r.alpha * 100)))
    mac(f"CerRisk{k}", r.mean_test_risk); mac(f"CerFast{k}", 100 * r.mean_fast_share, "{:.0f}")
    mac(f"CerQ{k}", r.q95_test_risk)
for _, r in cer.iterrows():
    k = ("Erp" if r.score == "erp" else "Ent") + str(int(round(r.alpha * 100)))
    mac(f"CerHo{k}", r.test_risk_joint); mac(f"CerHoFast{k}", 100 * r.test_fast_share, "{:.0f}")
ar = pd.read_csv(R / "E_alert_reliability.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
for z, col in [(0, C[0]), (1, C[1])]:
    axs[0].hist(ar[(ar.split == "test") & (ar.unreliable == z)].entropy, bins=25, alpha=.6, color=col, label="unreliable" if z else "reliable", density=True)
axs[0].set_xlabel("predictive entropy"); axs[0].legend(fontsize=6); axs[0].set_title("Test alerts")
for i, sc in enumerate(["entropy", "erp"]):
    d = rv[rv.score == sc]
    axs[1].plot(d.alpha, d.mean_test_risk, "o-", color=C[i], label=f"{sc}: realised risk")
    axs[1].plot(d.alpha, d.mean_fast_share, "s--", color=C[i], label=f"{sc}: fast share", alpha=.7)
axs[1].plot([0, .22], [0, .22], "k:", lw=.8, label="risk = alpha"); axs[1].set_xlabel("target alpha"); axs[1].legend(fontsize=5.5)
save(fig, "fig5_cer")

# ---------------- F
A = pd.read_csv(R / "F_air_sweep.csv")
ta = A.groupby("lambda").agg(f1U=("f1_UNSW", "mean"), f1T=("f1_TON", "mean"), mccU=("mcc_UNSW", "mean"), mccT=("mcc_TON", "mean"),
                             tau=("cder_tau", "mean"), tau_sd=("cder_tau", "std"), p=("cder_perm_p", "median")).reset_index()
ta.columns = ["$\\lambda$", "F1 UNSW", "F1 TON", "MCC UNSW", "MCC TON", "CDER $\\tau$ (IG)", "sd", "median perm. p"]
tex_table(ta, "tab_air", "Attribution-Invariance Regularisation: detection and cross-domain explanation consistency of the pooled detector (mean over seeds).", "tab:air")
for _, r in A.groupby("lambda").mean(numeric_only=True).reset_index().iterrows():
    k = str(r["lambda"]).replace(".", "p")
    mac(f"AirTau{k}", r.cder_tau); mac(f"AirMccU{k}", r.mcc_UNSW); mac(f"AirMccT{k}", r.mcc_TON)

# ---------------- G, H
fr = json.load(open(R / "G_friedman.json")); mc = pd.read_csv(R / "G_mcnemar.csv")
mac("FriedP", (lambda v: f"{v:.2g}" if v >= 1e-3 else ("{:.1f}".format(v / 10 ** __import__("math").floor(__import__("math").log10(v))) + r"\times 10^{" + str(__import__("math").floor(__import__("math").log10(v))) + "}"))(fr["p"]), "{}"); mac("NemCD", fr["nemenyi_cd"], "{:.2f}")
mac("RankGtt", fr["mean_ranks"].get("gtt", float("nan")), "{:.2f}")
mac("RankXgb", fr["mean_ranks"].get("xgboost", float("nan")), "{:.2f}")
mac("RankRf", fr["mean_ranks"].get("rf", float("nan")), "{:.2f}"); mac("RankLgbm", fr["mean_ranks"].get("lightgbm", float("nan")), "{:.2f}")
mac("RankLr", fr["mean_ranks"].get("logreg", float("nan")), "{:.2f}")
H = pd.read_csv(R / "H_latency.csv"); env = json.load(open(R / "H_environment.json"))
_HW = (f"Machine of the run ({env.get('cpu_count')} virtual CPUs, {float(env.get('ram_gb')):.1f} GB RAM"
       + (f"; NVIDIA {env['gpu_name']} GPU, not used by the testbed" if env.get("cuda_available") else "") + "). ")
mac("LatOne", H[H.batch == 1].ms_per_window.iloc[0], "{:.3f}"); mac("Thru", H.windows_per_s.max(), "{:,.0f}")
mac("Params", f"{int(H.params.iloc[0]):,}"); mac("Cpu", f"{env.get('cpu_count')} virtual CPUs and {float(env.get('ram_gb')):.1f} GB RAM" + (f", NVIDIA {env['gpu_name']} GPU ({float(env.get('gpu_mem_gb', 0)):.1f} GB)" if env.get("cuda_available") else ""))
mac("Py", env.get("python")); mac("Sk", env.get("v_sklearn")); mac("Xgbv", env.get("v_xgboost")); mac("Shapv", env.get("v_shap")); mac("Captumv", env.get("v_captum"))
mac("Torch", env.get("v_torch"))
for _, r in conf.reset_index().iterrows():
    mac(f"Ms{NICE[r.method].replace(' ', '')}", r.ms_per_sample, "{:.2f}")
mac("Macs", f"{int(H.macs.iloc[0]):,}")
ag = pd.read_csv(R / "D_agreement.csv")
for _, r in ag.iterrows():
    k = NICE[r.method_a].replace(" ", "") + NICE[r.method_b].replace(" ", "")
    mac(f"Agree{k}", r.kendall_mean, "{:.2f}"); mac(f"AgreeJac{k}", r.top5_jaccard_mean, "{:.2f}")
tag = ag[["method_a", "method_b", "kendall_mean", "kendall_sd", "top5_jaccard_mean", "n"]].copy()
tag["method_a"] = tag.method_a.map(NICE); tag["method_b"] = tag.method_b.map(NICE)
tag.columns = ["Method A", "Method B", "Kendall tau (mean)", "sd", "Top-5 Jaccard", "Alerts"]
tex_table(tag, "tab_agreement", "Per-alert agreement between explainers on test alerts of the pooled detector (Kendall's tau averaged over alerts; Random is the control).", "tab:agreement")
fx = pd.read_csv(R / "D_faithfulness.csv")
for _, r in fx[fx.operator == "knn_conditional"].iterrows():
    k = NICE[r.method].replace(" ", "")
    mac(f"Comp{k}", r["comprehensiveness@5"]); mac(f"Suff{k}", r["sufficiency@5"])


# ---------------- supplementary tables
ti = inv[["corpus", "records", "attack_frac", "native_features", "bridge_features"]].copy()
ti["sha256 (first 16 hex)"] = [", ".join(f"{k.split('/')[-1]}: {v[:16]}" for k, v in json.loads(x).items()) for x in inv.sha256]
ti.columns = ["Corpus", "Flows", "Attack share", "Native features", "Bridge features (before one-hot)", "SHA-256 (first 16 hex)"]
tex_table(ti, "tab_inventory", "Data files used (public mirrors of the official releases).", "tab:inventory")
_MIRROR = {"UNSW_NB15_training-set.csv": "https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/UNSW_NB15.zip (archive member)",
           "UNSW_NB15_testing-set.csv": "https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/UNSW_NB15.zip (archive member)",
           "train_test_network.csv": "https://raw.githubusercontent.com/thawatchai2799/SecurityArchitectureSmartCityIoT/main/data/TON_IoT_Train_Test_Network.csv"}
_shas = []
for _, r_ in inv.iterrows():
    for k_, v_ in json.loads(r_.sha256).items():
        fn = k_.split("/")[-1]
        _shas.append(f"\\path{{{fn}}} & \\texttt{{{v_[:16]}\\,{v_[16:32]}}}\\newline\\texttt{{{v_[32:48]}\\,{v_[48:]}}} & \\url{{{_MIRROR.get(fn, '')}}} \\\\")
_shas.append(r"\path{UNSW_NB15.zip} (archive) & \texttt{1389c2ff5c49160c\,370e07d38aeb565f}\newline\texttt{8468bcac579d9d23\,81cc9a826b3b3ad6} & \url{https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/UNSW_NB15.zip} \\")
(GEN / "tab_sha_full.tex").write_text(r"""\begin{center}\captionof{table}{Full SHA-256 checksums of the files as used and the mirrors they were downloaded from. Official distribution pages: the UNSW-NB15 and TON\_IoT dataset pages of UNSW Canberra (references in the article).}\label{tab:sha_full}\fontsize{7}{9}\selectfont\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{4.8cm}>{\raggedright\arraybackslash}p{5.0cm}@{}}\hline
File & SHA-256 & Mirror \\\hline
""" + "\n".join(_shas) + r"""
\hline\end{tabular}\end{center}
""")


bm = pd.read_csv(R / "A_bridge_mapping.csv")
tex_table(bm, "tab_bridge", "Semantic Bridge between Argus/Bro (UNSW-NB15) and Zeek (TON\\_IoT) flow fields.", "tab:bridge", colfmt="lllll")
mcs = mc[["corpus", "protocol", "space", "gtt_vs", "b_A_wrong_B_right", "c_A_right_B_wrong", "p_exact", "p_holm"]].copy()
mcs.columns = ["Corpus", "Protocol", "Space", "GTT vs", "GTT wrong / other right", "GTT right / other wrong", "exact p", "Holm p"]
tex_table(mcs, "tab_mcnemar", "Exact McNemar tests on paired test predictions (seed 0).", "tab:mcnemar", fmt="{:.3g}")
sc = pd.read_csv(R / "A_single_feature_shortcuts.csv").groupby("corpus").head(8)[["corpus", "feature", "test_auc_single_feature"]]
sc.columns = ["Corpus", "Feature", "Test ROC-AUC of a depth-2 tree on this feature alone"]
tex_table(sc, "tab_shortcuts", "Strongest single-feature predictors (no feature reached 0.95).", "tab:shortcuts")

# ---------------- B2 / G2 (reviewer-requested baselines, ablations, family recall, CIs)
if (R / "B2_extra.csv").exists():
    X2 = pd.read_csv(R / "B2_extra.csv")
    bl = X2[X2.experiment == "baseline"]
    if len(bl):
        tb = bl.groupby(["corpus", "protocol", "space", "model"]).agg(mcc=("mcc", "mean"), mcc_sd=("mcc", "std"), f1=("f1", "mean"),
                                                                       fpr=("fpr", "mean"), train_s=("train_s", "mean")).reset_index()
        tb.columns = ["Corpus", "Protocol", "Space", "Model", "MCC", "MCC sd", "F1", "FPR", "Train s"]
        tex_table(tb, "tab_baselines_extra", "Additional baselines requested by the reviewers: MLP and the earlier CNN-LSTM (1-D convolution over the feature axis), trained per flow on the same splits (mean over 10 seeds; the CNN-LSTM is trained on a stratified subsample of 30,000 training flows, at most 15 epochs).", "tab:baselines_extra")
        for (c_, pr_, sp_, m_), gg in bl.groupby(["corpus", "protocol", "space", "model"]):
            k = ("Unsw" if c_.startswith("UNSW") else "Ton") + pr_.title().replace("_", "") + sp_.title() + m_.replace("_", "").title()
            mac(f"BlMcc{k}", gg.mcc.mean()); mac(f"BlMccSd{k}", gg.mcc.std())
    fo = X2[X2.experiment == "feature_order"]
    if len(fo):
        pv = fo.pivot_table(index=["model", "seed"], columns="permutation", values="mcc").reset_index()
        pv["drop"] = pv[0] - pv[1]
        tfo = pv.groupby("model").agg(orig=(0, "mean"), orig_sd=(0, "std"), perm=(1, "mean"), perm_sd=(1, "std"),
                                      drop=("drop", "mean"), drop_sd=("drop", "std"), n=("seed", "count")).reset_index()
        tfo["model"] = tfo.model.map(lambda x: "CNN-LSTM (earlier work)" if x == "cnn_lstm" else NICE.get(x, x))
        tfo.columns = ["Model", "MCC original order", "sd", "MCC permuted order", "sd ", "Drop (orig. - perm.)", "sd  ", "Seeds"]
        tex_table(tfo, "tab_feature_order", "Feature-order sensitivity with retraining (TON\\_IoT, de-duplicated random split): for each seed the model is trained on the original column order and on one random permutation drawn from that seed.", "tab:feature_order")
        for m_ in ["cnn_lstm", "gtt"]:
            v = pv[pv.model == m_]["drop"]
            if len(v):
                mac(f"FoDrop{m_.replace('_', '').title()}", v.mean()); mac(f"FoDropSd{m_.replace('_', '').title()}", v.std())
                mac(f"FoRange{m_.replace('_', '').title()}", v.abs().max())
    im = X2[X2.experiment == "imbalance"]
    if len(im):
        ti2 = im.groupby(["model", "treatment"]).agg(mcc=("mcc", "mean"), recall=("recall", "mean"), fpr=("fpr", "mean")).reset_index()
        ti2.columns = ["Model", "Imbalance treatment", "MCC", "Recall", "FPR"]
        tex_table(ti2, "tab_imbalance", "Imbalance-treatment ablation (TON\\_IoT, de-duplicated random split, 10 seeds); resampling applied to training rows only.", "tab:imbalance")
        for (m_, t_), gg in im.groupby(["model", "treatment"]):
            mac(f"Imb{m_.title()}{t_.replace('+', 'Plus').replace('_', ' ').title().replace(' ', '')}", gg.mcc.mean())
    sp2 = X2[X2.experiment == "shortcut_ports"]
    if len(sp2):
        ts = sp2.groupby(["protocol", "treatment"]).agg(mcc=("mcc", "mean"), fpr=("fpr", "mean"), recall=("recall", "mean")).reset_index()
        ts.columns = ["Protocol", "Ports", "MCC", "FPR", "Recall"]
        tex_table(ts, "tab_ports", "Shortcut ablation: XGBoost on TON\\_IoT with and without source/destination ports (10 seeds).", "tab:ports")
        for (pr_, t_), gg in sp2.groupby(["protocol", "treatment"]):
            mac(f"Ports{pr_.title().replace('_', '')}{t_.replace('_', ' ').title().replace(' ', '')}", gg.mcc.mean())
if (R / "G2_family_recall_TON.csv").exists():
    fa = pd.read_csv(R / "G2_family_recall_TON.csv")
    fa = fa[fa.space == "native"]
    tf = fa.pivot_table(index="family", columns=["protocol", "model"], values="recall")
    tf.columns = [f"{a} / {NICE.get(b, b)}" for a, b in tf.columns]
    tf = tf.reset_index().rename(columns={"family": "Family"})
    sup = fa.drop_duplicates(["protocol", "family"]).pivot_table(index="family", columns="protocol", values="support")
    tex_table(tf, "tab_family", "Family-wise detection rate (recall) on TON\\_IoT, native features, seed 0. The benign row is specificity.", "tab:family")
    for (pr_, mo_), gg in fa[fa.family != "Benign (specificity)"].groupby(["protocol", "model"]):
        mac(f"FamMin{pr_.title().replace('_', '')}{NICE.get(mo_, mo_).replace(' ', '')}", gg.recall.min())
if (R / "G2_bootstrap_ci.csv").exists():
    ci = pd.read_csv(R / "G2_bootstrap_ci.csv")
    ci = ci[(ci.metric == "mcc") & (ci.space == "native")]
    ci["95% CI"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(ci.ci_low, ci.ci_high)]
    tci = ci[["corpus", "protocol", "model", "point", "95% CI", "resampling", "n_clusters"]].copy()
    tci.columns = ["Corpus", "Protocol", "Model", "MCC", "Bootstrap 95% CI", "Resampled unit", "Units in test set"]
    tex_table(tci, "tab_ci", "Test MCC with bootstrap 95\\% confidence intervals (500 resamples; TON\\_IoT resamples source hosts).", "tab:ci")

# ---------------- ten-seed explanation reliability (R1-M11), DeLong AUC (R2-16), real-time testbed (R2, R1-m7)
def _ms(v):
    v = np.asarray(v, float); return f"{np.nanmean(v):.3f} $\\pm$ {np.nanstd(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
if (R / "S10_explanations_by_seed.csv").exists():
    E10 = pd.read_csv(R / "S10_explanations_by_seed.csv")
    mac("NSeedsExpl", len(E10), "{}")
    rows10 = []
    for mm in ["ig", "deeplift", "shap_kernel", "lime"]:
        k = NICE[mm].replace(" ", "")
        rows10.append([NICE[mm], _ms(E10[f"gain_{mm}_knn_conditional"]), _ms(E10[f"gain_{mm}_mean"]), _ms(E10[f"cder_tau_{mm}"]),
                       f"{(E10[f'cder_p_{mm}'] < 0.05).sum()}/{len(E10)}", _ms(E10[f"w_{mm}"])])
        mac(f"SGain{k}", E10[f"gain_{mm}_knn_conditional"].mean()); mac(f"SGainSd{k}", E10[f"gain_{mm}_knn_conditional"].std())
        mac(f"SCder{k}", E10[f"cder_tau_{mm}"].mean()); mac(f"SCderSig{k}", int((E10[f"cder_p_{mm}"] < 0.05).sum()), "{}")
        mac(f"SGainPos{k}", int((E10[f"gain_{mm}_knn_conditional"] > 0).sum()), "{}")
    tex_table(pd.DataFrame(rows10, columns=["Explainer", "Gain kNN (mean $\\pm$ sd)", "Gain mean repl.", "CDER $\\tau$", "Seeds with CDER $p<0.05$", "FWC weight"]),
              "tab_expl_seeds", f"Explanation reliability over {len(E10)} detector seeds (pooled GTT, one model per seed; 100 test and 100 validation alerts per seed). Gain = random deletion AUC minus method deletion AUC.", "tab:expl_seeds")
    from scipy.stats import wilcoxon
    d = E10.delauc_eq_knn_conditional - E10.delauc_fwc_knn_conditional
    mac("SFwcDel", E10.delauc_fwc_knn_conditional.mean()); mac("SEqDel", E10.delauc_eq_knn_conditional.mean())
    mac("SShapDel", E10.delauc_shap_knn_conditional.mean()); mac("SFwcBetter", int((d > 0).sum()), "{}")
    mac("SFwcVsEqP", wilcoxon(E10.delauc_fwc_knn_conditional, E10.delauc_eq_knn_conditional).pvalue, "{:.2g}")
    mac("SFwcVsShapP", wilcoxon(E10.delauc_fwc_knn_conditional, E10.delauc_shap_knn_conditional).pvalue, "{:.2g}")
    mac("SFwcMinusEq", (E10.delauc_fwc_knn_conditional - E10.delauc_eq_knn_conditional).mean())
    mac("SFwcMinusShap", (E10.delauc_fwc_knn_conditional - E10.delauc_shap_knn_conditional).mean())
if (R / "S10_agreement_by_seed.csv").exists():
    A10 = pd.read_csv(R / "S10_agreement_by_seed.csv")
    g = A10.groupby(["method_a", "method_b"]).agg(t=("kendall_mean", "mean"), ts=("kendall_mean", "std"), j=("top5_jaccard_mean", "mean")).reset_index()
    for _, r in g.iterrows():
        mac(f"SAgree{NICE[r.method_a].replace(' ', '')}{NICE[r.method_b].replace(' ', '')}", r.t, "{:.2f}")
    g["method_a"] = g.method_a.map(NICE); g["method_b"] = g.method_b.map(NICE)
    g.columns = ["Method A", "Method B", "Kendall tau (mean over seeds)", "sd over seeds", "Top-5 Jaccard"]
    tex_table(g, "tab_agreement_seeds", "Agreement between explainers averaged over detector seeds (per-alert Kendall's tau, then mean and sd over seeds).", "tab:agreement_seeds")
if (R / "G3_delong_auc.csv").exists():
    G3 = pd.read_csv(R / "G3_delong_auc.csv")
    G3 = G3[G3.space == "native"]
    t3 = pd.DataFrame({"Corpus": G3.corpus, "Protocol": G3.protocol, "Baseline": G3.model_b.map(lambda x: NICE.get(x, x)),
                       "AUC GTT [95% CI]": [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(G3.auc_a, G3.ci_a_low, G3.ci_a_high)],
                       "AUC baseline [95% CI]": [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(G3.auc_b, G3.ci_b_low, G3.ci_b_high)],
                       "DeLong p (Holm)": [f"{x:.2g}" for x in G3.p_holm]})
    tex_table(t3, "tab_delong", "Test ROC-AUC with DeLong 95\\% confidence intervals and paired DeLong tests (GTT vs each baseline, seed 0, native features, Holm-corrected).", "tab:delong")
    h = G3[(G3.protocol == "host_disjoint") & (G3.model_b == "xgboost")]
    if len(h):
        mac("AucHostGtt", h.auc_a.iloc[0], "{:.4f}"); mac("AucHostXgb", h.auc_b.iloc[0], "{:.4f}")
# real-time testbed runs: the machine that ran the notebook (label of its result files) and, optionally, a second device
_auto = sorted(f.name[len("H_testbed_"):-len("_detection.csv")] for f in R.glob("H_testbed_*_detection.csv"))
_TESTBEDS = [(os.environ.get("RXIDS_PC_LABEL", _auto[0] if _auto else "colab-t4"), "Pc")] + \
    ([(os.environ["RXIDS_TESTBED_LABEL"], "Tb")] if os.environ.get("RXIDS_TESTBED_LABEL") else [])
for lab, pre in _TESTBEDS:
    fd, fe = R / f"H_testbed_{lab}_detection.csv", R / f"H_testbed_{lab}_explanation.csv"
    if fd.exists():
        TD = pd.read_csv(fd)
        td = TD[["threads", "int8", "rate_flows_s", "det_p50_ms", "det_p95_ms", "det_p99_ms", "det_util", "det_throughput_flows_s"]].copy()
        td["int8"] = td.int8.map({True: "INT8", False: "FP32"})
        td["rate_flows_s"] = td.rate_flows_s.map(lambda v: f"{v:,.0f}"); td["det_throughput_flows_s"] = td.det_throughput_flows_s.map(lambda v: f"{v:,.0f}")
        for _c in ["det_p50_ms", "det_p95_ms", "det_p99_ms"]: td[_c] = td[_c].map(lambda v: f"{v:.2f}")
        td["det_util"] = td.det_util.map(lambda v: f"{v:.2f}")
        td.columns = ["Threads", "Precision", "Offered flows/s", "p50 ms", "p95 ms", "p99 ms", "Detector util.", "Served flows/s"]
        tex_table(td, f"tab_testbed_detection_{pre.lower()}", ("Second device. " if pre == "Tb" else _HW) + "Real-time replay testbed, detection: five-member GTT ensemble, micro-batches of up to 256 flows, Poisson arrivals; every batch executed on the stated CPU. One thread emulates a single-core edge node. Utilisation 1.0 means the detector was never idle; the served rate shows whether it kept up.", f"tab:testbed_det_{pre.lower()}")
        ok = TD[(TD.det_util < 0.9)]
        for th in TD.threads.unique():
            for q in [False, True]:
                o = TD[(TD.threads == th) & (TD.int8 == q)]
                if len(o):
                    sus = o[(o.det_throughput_flows_s >= 0.98 * o.rate_flows_s) & (o.det_p99_ms <= 100)].rate_flows_s.max()
                    mac(f"{pre}Sus{'One' if th == 1 else 'Two'}{'Int' if q else 'Fp'}", sus if pd.notna(sus) else 0, "{:,.0f}")
                    mac(f"{pre}PNinetyFive{'One' if th == 1 else 'Two'}{'Int' if q else 'Fp'}", o[o.rate_flows_s == 1000].det_p95_ms.iloc[0] if (o.rate_flows_s == 1000).any() else float("nan"), "{:.2f}")
        q8 = TD[TD.int8 == True]
        if len(q8):
            mac(f"{pre}IntAgree", 100 * q8.decision_agreement_vs_fp32.iloc[0], "{:.1f}")
            mac(f"{pre}IntChanged", 100 * (1 - q8.decision_agreement_vs_fp32.iloc[0]), "{:.1f}")
            mac(f"{pre}SizeFp", TD[TD.int8 == False].ensemble_size_mb.iloc[0], "{:.2f}"); mac(f"{pre}SizeInt", q8.ensemble_size_mb.iloc[0], "{:.2f}")
    if fe.exists():
        TE = pd.read_csv(fe)
        _pol = {"all_full": "All full", "cer_a0.10": "CER 0.10", "cer_a0.20": "CER 0.20", "all_fast": "All fast"}
        te = TE.pivot_table(index=["threads", "alert_rate_s"], columns="policy", values="within_deadline").reset_index()
        te = te[["threads", "alert_rate_s"] + [c for c in _pol if c in te.columns]]
        for c in _pol:
            if c in te.columns:
                te[c] = te[c].map(lambda v: f"{100 * v:.0f}")
        te.columns = ["Workers", "Alerts/s"] + [_pol[c] for c in _pol if c in TE.policy.unique()]
        tex_table(te, f"tab_testbed_expl_{pre.lower()}", ("Second device. " if pre == "Tb" else _HW) + "Real-time replay testbed, explanation worker(s): measured per-alert service times of the fast tier (IG) and the full tier (IG, DeepLIFT, Kernel SHAP, LIME, FWC) replayed in a FIFO queue for 60 s of Poisson alerts. Cells: percentage of alerts explained within 1 s under each routing policy.", f"tab:testbed_expl_{pre.lower()}")
        for th in TE.threads.unique():
            sub = TE[TE.threads == th]
            nm = "One" if th == 1 else "Two"
            mac(f"{pre}Fast{nm}", sub.fast_ms_mean.iloc[0], "{:.1f}"); mac(f"{pre}Full{nm}", sub.full_ms_mean.iloc[0], "{:.1f}")
            for pol, pn in [("all_full", "Full"), ("cer_a0.10", "CerTen"), ("cer_a0.20", "CerTwenty"), ("all_fast", "Fast")]:
                x = sub[sub.policy == pol]
                if len(x):
                    mac(f"{pre}Cap{pn}{nm}", x.capacity_alerts_s.mean(), "{:.0f}")
                    mac(f"{pre}Dl{pn}{nm}", 100 * x[x.alert_rate_s == 10].within_deadline.iloc[0], "{:.0f}")
                    if nm == "One":
                        for ar_, an_ in [(20, "TwentyA"), (50, "FiftyA")]:
                            y_ = x[x.alert_rate_s == ar_]
                            if len(y_):
                                mac(f"{pre}Dl{pn}{an_}", 100 * y_.within_deadline.iloc[0], "{:.1f}" if y_.within_deadline.iloc[0] < 0.1 else "{:.0f}")
                                mac(f"{pre}Pq{pn}{an_}", y_.expl_p95_s.iloc[0], "{:.2f}")

if (R / "F_air_sweep.csv").exists():
    from scipy.stats import wilcoxon as _wx
    _F = pd.read_csv(R / "F_air_sweep.csv")
    mac("NSeedsAir", int(_F.groupby("lambda").seed.nunique().min()), "{}")
    for lam, nm in [(0.3, "ZeropThree"), (1.0, "OnepZero"), (3.0, "ThreepZero")]:
        a0 = _F[_F["lambda"] == 0.0].set_index("seed").cder_tau; a1 = _F[_F["lambda"] == lam].set_index("seed").cder_tau
        jj = a0.index.intersection(a1.index)
        if len(jj) > 5:
            mac(f"AirP{nm}", _wx(a1[jj], a0[jj]).pvalue, "{:.2g}")
            _d = (a1[jj] - a0[jj]).values; _rb = np.random.default_rng(0)
            _bs = [np.mean(_rb.choice(_d, len(_d))) for _ in range(5000)]
            mac(f"AirDiff{nm}", _d.mean()); mac(f"AirDiffLo{nm}", np.quantile(_bs, 0.025)); mac(f"AirDiffHi{nm}", np.quantile(_bs, 0.975))
            mac(f"AirPos{nm}", int((_d > 0).sum()), "{}")
        mac(f"AirTauSd{nm}", a1.std())
    mac("AirTauSdZeropZero", _F[_F["lambda"] == 0.0].cder_tau.std())
_C = pd.read_csv(R / "C_cross_corpus.csv")
_g = _C.groupby(["mapping", "source", "model"]).tgt_roc_auc.mean()
mac("XMaxTgtAuc", _g.max(), "{:.2f}"); mac("XMinTgtAuc", _g.min(), "{:.2f}")
mac("NSeedsC", int(_C.groupby(["mapping", "source", "model"]).seed.nunique().min()), "{}")
# ---------------- Table 2 (main): datasets, provenance and leakage audit
_inv = pd.read_csv(R / "A_inventory.csv").set_index("corpus")
_au = pd.read_csv(R / "A_split_audit.csv")
def _pct(x): return "--" if pd.isna(x) else f"{100 * x:.1f}"
_rows = []
for c, prs in [("UNSW-NB15", ["official", "official_dedup"]), ("TON_IoT", ["random", "dedup_random", "host_disjoint"])]:
    for pr in prs:
        r = _au[(_au.corpus == c) & (_au.protocol == pr)].iloc[0]
        _rows.append(f"{c.replace('_', chr(92) + '_') if pr == prs[0] else ''} & {pr.replace('_', chr(92) + '_')} & {int(r.n_train):,} & {int(r.n_val):,} & {int(r.n_test):,} & {_pct(r.attack_test)} & {_pct(r.test_identical_to_train_frac)} & {_pct(r.test_hosts_seen_in_train_frac)} \\\\")
_u, _t = _inv.loc["UNSW-NB15"], _inv.loc["TON_IoT"]
_ud = _au[_au.corpus == "UNSW-NB15"].iloc[0]; _td = _au[_au.corpus == "TON_IoT"].iloc[0]
tab2 = r"""\begin{table}[t]
\centering
\caption{Datasets, provenance and leakage audit. Upper part: the two corpora as used (public mirrors pinned by SHA-256; official pages cited). Lower part: split protocols; test copies = share of test flows whose feature vector and label are identical to a training flow; hosts seen = share of test flows whose source host also appears in training (UNSW-NB15 partition has no host field).}
\label{tab:data}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}X>{\raggedleft\arraybackslash}p{1.05cm}>{\raggedleft\arraybackslash}p{0.95cm}>{\raggedleft\arraybackslash}p{1.15cm}>{\raggedright\arraybackslash}p{1.6cm}@{}}
\toprule
Corpus & Exporter / origin & File used (mirror) and SHA-256 prefix & Flows & Attacks (\%) & Dup. rows (\%) & Classes \\
\midrule
UNSW-NB15\cite{moustafa2015unsw} & Argus + Bro, UNSW Canberra Cyber Range (IXIA PerfectStorm) & official train/test partition, feature-coded mirror (GitHub InitRoot/UNSW\_NB15); 9a2cfb99\ldots, 46b708f8\ldots & """ + f"{int(_u.records):,}" + r""" & """ + _pct(_u.attack_frac) + r""" & """ + _pct(_ud.dataset_dup_frac) + r""" & normal, attack (categories absent in mirror) \\
TON\_IoT\cite{alsaedi2020ton} & Zeek, UNSW Canberra IoT/IIoT testbed & Train\_Test\_Network file (GitHub mirror thawatchai2799/ SecurityArchitectureSmartCityIoT); 3019999c\ldots & """ + f"{int(_t.records):,}" + r""" & """ + _pct(_t.attack_frac) + r""" & """ + _pct(_td.dataset_dup_frac) + r""" & normal + 9 attack types \\
\midrule
 & Protocol & Train / validation / test & & & Test attacks (\%) & Test copies (\%) / hosts seen (\%) \\
\midrule
"""
for r_ in _rows:
    parts = r_.rstrip("\\ ").split(" & ")
    tab2 += f"{parts[0]} & {parts[1]} & {parts[2]} / {parts[3]} / {parts[4]} & & & {parts[5]} & {parts[6]} / {parts[7]} \\\\\n"
tab2 += r"""\botrule
\end{tabularx}
\end{table}
"""
(GEN / "tab_data.tex").write_text(tab2)

# ---------------- hyper-parameter table (R2-13)
sys.path.insert(0, str(ROOT / "src")); from rxids import realexp as _rx
hp = [("Pre-processing", "numeric", "median imputation; log1p for non-negative heavy-tailed columns (max > 1000); standardisation; all statistics fitted on training rows only"),
      ("Pre-processing", "categorical", "one-hot encoding of the 16 most frequent training levels; other or unseen levels map to all-zero"),
      ("Pre-processing", "dropped fields", "addresses, ports, timestamps, text fields (identifier-like)"),
      ("GTT", "architecture", "residual tabular encoder (2 blocks, width 128, dropout 0.2) + head 64; GRU branch and gate inactive at T = 1"),
      ("GTT", "optimiser", f"AdamW (lr 1e-3, weight decay 1e-4, ReduceLROnPlateau x0.5), batch {_rx.BUDGET['batch']}, max {_rx.BUDGET['epochs']} epochs, early stopping patience {_rx.BUDGET['patience']} on validation loss"),
      ("GTT", "imbalance", "class-weighted cross-entropy (default); see ablation"),
      ("GTT", "ensemble / seeds", f"{_rx.BUDGET['ens']} members for uncertainty; seeds {_rx.BUDGET['seeds_deep']}"),
      ("Trees", "RF", f"{_rx.BUDGET['rf_trees']} trees, max_samples 0.5, class_weight balanced_subsample"),
      ("Trees", "XGBoost / LightGBM", "XGBoost: 300 trees, depth 8, lr 0.1, subsample/colsample 0.8, hist; LightGBM: 400 trees, 63 leaves, lr 0.05, balanced"),
      ("Trees", "seeds", f"{_rx.BUDGET['seeds_tree']}"),
      ("Decision", "threshold", "maximises validation F1 (501-quantile grid of validation scores)"),
      ("Calibration", "temperature", "grid search on validation NLL, T in [0.05, 20]"),
      ("Explainers", "IG / DeepLIFT", "Captum; baseline = mean of background rows; IG 64 steps (32 in the AIR sweep)"),
      ("Explainers", "Kernel SHAP", f"{_rx.BUDGET['shap_nsamples']} coalitions, {_rx.BUDGET['bg']} background rows, grouped one-hot"),
      ("Explainers", "LIME", f"{_rx.BUDGET['lime_samples']} perturbations, grouped one-hot"),
      ("Faithfulness", "deletion/insertion", f"{_rx.BUDGET['del_steps']} steps; mean, marginal and kNN-conditional (k=10, benign rows) replacement"),
      ("Faithfulness", "alerts", f"{_rx.BUDGET['n_alerts']} alerts per domain (half validation, half test)"),
      ("AIR", "lambda grid", f"{_rx.BUDGET['air_lambdas']}, seeds {_rx.BUDGET['air_seeds']}"),
      ("CER", "alpha", "0.05, 0.10, 0.20; 500 random calibration/test splits")]
tex_table(pd.DataFrame(hp, columns=["Component", "Setting", "Value"]), "tab_hparams",
          "Pre-processing, model, training and explainer settings (fixed a priori; only the threshold and the temperature are fitted, on validation data).", "tab:hparams", colfmt=r"ll>{\raggedright\arraybackslash}p{9cm}")

# ---------------- Figure 1: pipeline architecture (drawn by its own script)
import subprocess as _sp
_sp.run([sys.executable, str(ROOT / "scripts" / "make_pipeline_figure.py")], check=True)



# ---------------- Main-text results tables (Section 5): compact, booktabs, one page width
def _pm(m, s, f="{:.3f}"):
    sd = f.format(s)
    sd = sd[1:] if sd.startswith("0.") else sd
    return f"{f.format(m)}$\\,\\pm\\,${sd}"


def _write_main(name, body):
    (GEN / f"{name}.tex").write_text(body)


_NICE = {"gtt": "GTT", "xgboost": "XGBoost", "lightgbm": "LightGBM", "rf": "RF", "logreg": "LR",
         "ig": "Integrated Gradients", "deeplift": "DeepLIFT", "shap_kernel": "Kernel SHAP", "lime": "LIME", "random": "Random ranking"}
_PROT = [("UNSW-NB15", "official", "UNSW-NB15 & official"), ("UNSW-NB15", "official_dedup", " & off.\\ dedup."),
         ("TON_IoT", "random", "TON\\_IoT & random"), ("TON_IoT", "dedup_random", " & dedup."),
         ("TON_IoT", "host_disjoint", " & host")]
GS = pd.read_csv(R / "G_seed_summary.csv")
_models = ["gtt", "xgboost", "lightgbm", "rf", "logreg"]
rows = []
for corp, prot, lab in _PROT:
    cells = []
    sub = GS[(GS.corpus == corp) & (GS.protocol == prot) & (GS.space == "native") & (GS.metric == "mcc")]
    best = sub["mean"].max()
    for m in _models:
        r = sub[sub.model == m]
        if len(r):
            c = _pm(r["mean"].iloc[0], r["sd"].iloc[0])
            cells.append(f"\\textbf{{{c}}}" if abs(r["mean"].iloc[0] - best) < 1e-12 else c)
        else:
            cells.append("--")
    fp = GS[(GS.corpus == corp) & (GS.protocol == prot) & (GS.space == "native") & (GS.metric == "fpr") & (GS.model == "gtt")]
    cells.append(f"{100 * fp['mean'].iloc[0]:.2f}" if len(fp) else "--")
    rows.append(lab + " & " + " & ".join(cells) + " \\\\")
_write_main("tab_res_detection", r"""\begin{table}[t]
\centering
\caption{In-domain detection on native features: test MCC (mean $\pm$ sd over ten seeds) for every corpus and split protocol; best mean in bold. Protocols: official partition (off.), official with test copies removed (off.\ dedup.), random, de-duplicated random (dedup.) and host-disjoint (host) splits. The last column is the false-positive rate of GTT. Host-level bootstrap intervals: Supplementary Section S16; F1, ROC-AUC, DeLong tests and the Semantic-Bridge space are in the result files of the code repository.}
\label{tab:res_detection}
\footnotesize\setlength{\tabcolsep}{1.8pt}
\begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}X ccccc c@{}}
\toprule
Corpus & Protocol & GTT & XGBoost & LightGBM & RF & LR & FPR$_{\mathrm{GTT}}$\,\% \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabularx}
\end{table}
""")

CC = pd.read_csv(R / "C_cross_corpus.csv")
rows = []
for mp, mlab in [("ip_bytes", "IP"), ("ton_payload_bytes", "payload")]:
    for src, tgt in [("UNSW-NB15", "TON_IoT"), ("TON_IoT", "UNSW-NB15")]:
        cells = []
        for m in ["gtt", "xgboost", "rf"]:
            s_ = CC[(CC.mapping == mp) & (CC.source == src) & (CC.model == m)]
            cells += [_pm(s_.in_mcc.mean(), s_.in_mcc.std(ddof=1)), _pm(s_.tgt_roc_auc.mean(), s_.tgt_roc_auc.std(ddof=1))]
        rows.append(f"{'U' if src.startswith('UNSW') else 'T'}$\\rightarrow${'T' if src.startswith('UNSW') else 'U'} & {mlab} & " + " & ".join(cells) + " \\\\")
_write_main("tab_res_transfer", r"""\begin{table}[t]
\centering
\caption{Cross-corpus transfer in the Semantic-Bridge space (ten seeds, mean $\pm$ sd). In-domain: test MCC on the source corpus; target: ROC-AUC on the other corpus (0.5 = chance). U$\rightarrow$T: trained on UNSW-NB15, tested on TON\_IoT; T$\rightarrow$U: the reverse. Values below 0.5 mean that the source model ranks target flows in inverted order. Mapping: Zeek IP-level or payload bytes matched to Argus bytes (mapping-sensitivity analysis).}
\label{tab:res_transfer}
\footnotesize\setlength{\tabcolsep}{2pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X l cccccc@{}}
\toprule
 & & \multicolumn{2}{c}{GTT} & \multicolumn{2}{c}{XGBoost} & \multicolumn{2}{c}{RF} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Direction & Mapping & In-domain & Target & In-domain & Target & In-domain & Target \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabularx}
\end{table}
""")

DF = pd.read_csv(R / "D_faithfulness.csv"); ST = pd.read_csv(R / "D_stability.csv"); INF = pd.read_csv(R / "D_infidelity.csv")
LT = pd.read_csv(R / "H_explanation_latency.csv"); S10E = pd.read_csv(R / "S10_explanations_by_seed.csv")
rows = []
for m in ["ig", "deeplift", "shap_kernel", "lime", "random"]:
    g = {op: DF[(DF.method == m) & (DF.operator == op)].deletion_gain_vs_random.iloc[0] for op in ["mean", "marginal", "knn_conditional"]}
    ins = DF[(DF.method == m) & (DF.operator == "knn_conditional")].insertion_auc.iloc[0]
    st = ST[ST.method == m].kendall_mean; inf = INF[INF.method == m].infidelity; lt = LT[LT.method == m].ms_per_sample
    col = f"gain_{m}_knn_conditional"
    s10 = _pm(S10E[col].mean(), S10E[col].std(ddof=1)) if col in S10E else "0 (control)"
    rows.append(f"{_NICE[m]} & {g['mean']:.3f} & {g['marginal']:.3f} & {g['knn_conditional']:.3f} & {s10} & {ins:.3f} & "
                f"{(f'{st.iloc[0]:.2f}' if len(st) and m != 'random' else '--')} & {(f'{inf.iloc[0]:.3f}' if len(inf) else '--')} \\\\")
_write_main("tab_res_faith", r"""\begin{table}[t]
\centering
\caption{Faithfulness of the explainers (pooled detector, 200 test alerts). Gain: deletion-AUC of the random ranking minus that of the explainer (higher is better; 0 = random) under mean, marginal and kNN-conditional replacement; ten seeds: kNN-conditional gain over ten detector seeds (mean $\pm$ sd, 50 alerts per domain each). Insertion AUC (kNN-conditional), stability (Kendall $\tau$ under small noise) and infidelity (lower is better). Explanation cost is reported in Table~\ref{tab:res_realtime}. Wilcoxon tests: Supplementary Section S21.}
\label{tab:res_faith}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X cccc ccc@{}}
\toprule
 & \multicolumn{4}{c}{Deletion gain over random} & & & \\
\cmidrule(lr){2-5}
Explainer & Mean & Marginal & kNN-cond. & kNN, ten seeds & Insertion & Stability & Infidelity \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabularx}
\end{table}
""")

CD = pd.read_csv(R / "D_cder_pooled.csv"); AIRD = pd.read_csv(R / "F_air_sweep.csv")
rows = []
for m in ["ig", "deeplift", "shap_kernel", "lime"]:
    r = CD[CD.method == m].iloc[0]
    sig = int((S10E[f"cder_p_{m}"] < 0.05).sum()); n = len(S10E)
    rows.append(f"{_NICE[m]} & {r.kendall:.3f} [{r.kendall_ci_low:.3f}, {r.kendall_ci_high:.3f}] & {r.within_source_splithalf_kendall:.3f} & "
                f"{r.perm_tau_null_mean:.3f} & {r.perm_p_value:.3f} & {_pm(S10E[f'cder_tau_{m}'].mean(), S10E[f'cder_tau_{m}'].std(ddof=1))} & {sig}/{n} \\\\")
arow = []
for lam, a in AIRD.groupby("lambda"):
    arow.append(f"$\\lambda={lam:g}$ & {_pm(a.f1_UNSW.mean(), a.f1_UNSW.std(ddof=1))} & {_pm(a.f1_TON.mean(), a.f1_TON.std(ddof=1))} & "
                f"{_pm(a.cder_tau.mean(), a.cder_tau.std(ddof=1))} & {int((a.cder_perm_p < 0.05).sum())}/{len(a)} \\\\")
_write_main("tab_res_cder", r"""\begin{table}[t]
\centering
\caption{Cross-domain explanation consistency (CDER). Upper part: Kendall $\tau$ between the mean attribution profiles of UNSW-NB15 and TON\_IoT alerts (95\% bootstrap interval), split-half consistency within one corpus, mean $\tau$ under permuted domain labels, permutation $p$ ($B=500$), and the same statistic over ten detector seeds with the number of seeds in which $p<0.05$. Lower part: AIR sweep (ten seeds per $\lambda$; Integrated Gradients).}
\label{tab:res_cder}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X cccccc@{}}
\toprule
Explainer & $\tau$ UNSW vs TON [95\% CI] & Split-half & Null mean & $p$ & $\tau$, ten seeds & $p<0.05$ \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
AIR penalty & F1 UNSW-NB15 & F1 TON\_IoT & CDER $\tau$ & $p<0.05$ & & \\
\midrule
""" + "\n".join(a.replace(" \\\\", " & & \\\\") for a in arow) + r"""
\botrule
\end{tabularx}
\end{table}
""")

CERc = pd.read_csv(R / "E_cer_calibration.csv"); CERr = pd.read_csv(R / "E_cer_repeated_validity.csv")
rows = []
for _, r in CERc.iterrows():
    rr = CERr[(CERr.score == r.score) & (abs(CERr.alpha - r.alpha) < 1e-9)].iloc[0]
    rows.append(f"{'Entropy' if r.score == 'entropy' else 'ERP'} & {r.alpha:.2f} & {r.test_risk_joint:.3f} & {r.test_fast_share:.3f} & "
                f"{rr.mean_test_risk:.3f} & {rr.q95_test_risk:.3f} & {rr.mean_fast_share:.3f} \\\\")
_write_main("tab_res_cer", r"""\begin{table}[t]
\centering
\caption{Conformal explanation routing. Risk = share of alerts that receive the fast explanation and whose fast explanation is unreliable; the guarantee is that its expectation does not exceed $\alpha$. Held-out test: ERP fitted and CER calibrated on the 200 validation alerts, evaluated on the 200 test alerts. Repeated splits: 500 random calibration/evaluation splits of the pooled 400 alerts (mean and 95th percentile of the risk, mean fast share); for ERP these reuse its training alerts and are therefore optimistic.}
\label{tab:res_cer}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X c cc ccc@{}}
\toprule
 & & \multicolumn{2}{c}{Held-out test} & \multicolumn{3}{c}{500 repeated splits} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Score & $\alpha$ & Risk & Fast share & Mean risk & 95th pct.\ risk & Fast share \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabularx}
\end{table}
""")

_write_main("tab_res_realtime", r"""\begin{table}[t]
\centering
\caption{Real-time replay testbed restricted to one CPU thread of the Google Colab runtime (single-core edge profile; the GPU was not used). Detection: largest tested Poisson rate sustained by the micro-batched five-member ensemble and 95th-percentile decision latency at $10^3$ flows/s. Explanation: service time of one full multi-method explanation, capacity of one thread in alerts per second under three policies, and share of alerts explained within one second and 95th-percentile explanation delay at 20 and 50 alerts/s. INT8: dynamic quantisation of the detector. Full tables: Supplementary Section S18.}
\label{tab:res_realtime}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X c@{}}
\toprule
Quantity (one CPU thread) & Value \\
\midrule
Detection sustained (flows/s), FP32 & \RPcSusOneFp \\
p95 decision latency at $10^3$ flows/s (ms) & \RPcPNinetyFiveOneFp \\
Model size FP32 $\rightarrow$ INT8 (MB) & \RPcSizeFp{} $\rightarrow$ \RPcSizeInt \\
Decisions unchanged by INT8 (\%) & \RPcIntAgree \\
\midrule
Fast explanation per alert, Integrated Gradients (ms) & \RPcFastOne \\
Full multi-method explanation per alert (ms) & \RPcFullOne \\
Capacity, all full (alerts/s) & \RPcCapFullOne \\
Capacity, CER $\alpha=0.20$ (alerts/s) & \RPcCapCerTwentyOne \\
Capacity, fast only (alerts/s) & \RPcCapFastOne \\
\midrule
p95 explanation delay at 20 alerts/s: full / CER 0.20 (s) & \RPcPqFullTwentyA{} / \RPcPqCerTwentyTwentyA \\
Explained within 1 s at 50 alerts/s: full / CER 0.10 / CER 0.20 (\%) & \RPcDlFullFiftyA{} / \RPcDlCerTenFiftyA{} / \RPcDlCerTwentyFiftyA \\
\botrule
\end{tabularx}
\end{table}
""")
print("main-text result tables written")


# detection latency at each offered rate (single core, FP32) for the real-time table
for lab, pre in _TESTBEDS:
    fd = R / f"H_testbed_{lab}_detection.csv"
    if fd.exists():
        T = pd.read_csv(fd); T1 = T[(T.threads == 1) & (~T.int8.astype(bool))]
        for rate, rk in [(1000, "K"), (10000, "TenK")]:
            r = T1[T1.rate_flows_s == rate]
            if len(r):
                for q, qn in [("50", "Fifty"), ("95", "NinetyFive"), ("99", "NinetyNine")]:
                    mac(f"{pre}Lat{rk}P{qn}", r[f"det_p{q}_ms"].iloc[0], "{:.2f}")
        mac(f"{pre}MaxServedOne", T1.det_throughput_flows_s.max(), "{:,.0f}")
        Tq = T[(T.threads == 1) & (T.int8.astype(bool)) & (T.rate_flows_s == 1000)]
        if len(Tq):
            mac(f"{pre}LatKPNinetyFiveInt", Tq.det_p95_ms.iloc[0], "{:.2f}")
rt = (GEN / "tab_res_realtime.tex").read_text()
rt = rt.replace(r"""p95 decision latency at $10^3$ flows/s (ms) & \RPcPNinetyFiveOneFp \\""",
r"""Latency p50/p95/p99 at $10^3$ flows/s (ms) & \RPcLatKPFifty/\RPcLatKPNinetyFive/\RPcLatKPNinetyNine \\
Latency p50/p95/p99 at $10^4$ flows/s (ms) & \RPcLatTenKPFifty/\RPcLatTenKPNinetyFive/\RPcLatTenKPNinetyNine \\
Largest served rate under overload (flows/s) & \RPcMaxServedOne \\""")
rt = rt.replace("Detection: largest tested Poisson rate sustained by the micro-batched five-member ensemble and 95th-percentile decision latency at $10^3$ flows/s.",
                "Detection: largest tested Poisson rate (of $10^2$, $10^3$, $10^4$, $3\\times10^4$, $10^5$ flows/s) that the micro-batched five-member ensemble kept up with, decision-latency percentiles measured at two offered rates, and the largest rate served when the offered rate exceeded capacity; FP32 unless stated.")
(GEN / "tab_res_realtime.tex").write_text(rt)
print("real-time table written")

with open(GEN / "results_macros.tex", "w") as f:
    f.write("% AUTO-GENERATED from results_real/ by scripts/make_real_figures_tables.py\n")
    for k, v in MACROS.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
print(len(MACROS), "macros;", len(list(GEN.glob('*.tex'))), "tex files;", len(list(FIG.glob('*.pdf'))), "figures")

# Supplementary material is printed as appendices of the manuscript: rewrite references in generated tables
sys.path.insert(0, str(ROOT / "scripts"))
from supp_to_appendix import convert as _conv  # noqa: E402
for _f in GEN.glob("*.tex"):
    if _f.name != "results_macros.tex":
        _t = _f.read_text(); _n = _conv(_t, latex=True)
        if _n != _t:
            _f.write_text(_n)
