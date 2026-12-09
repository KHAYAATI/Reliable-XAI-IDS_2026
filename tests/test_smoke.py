"""End-to-end smoke test on the SYNTHETIC fixture (checks that code runs; produces no findings).
Run:  python -m pytest -q tests/test_smoke.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rxids.config import load_config, set_seed  # noqa: E402
from rxids.models.deep import build, count_parameters  # noqa: E402


@pytest.fixture(scope="module")
def prepared():
    fx = ROOT / "tests" / "fixture_raw"
    if not fx.exists():
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "make_synthetic_fixture.py"), "--out", str(fx), "--rows", "1500"])
    cfg = load_config()
    cfg["datasets"]["root_dir"] = str(fx)
    cfg["datasets"]["datasets"]["NF-UNSW-NB15-v3"]["path_glob"] = "NF-UNSW-NB15-v3/*.csv"
    from rxids.pipeline import load_netflow_corpora, prepare

    df = load_netflow_corpora(["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3"], cfg)
    cfg["splits"]["min_attack_per_split"] = 5
    return cfg, df, prepare(df, cfg, protocol="temporal", T=4)


def test_original_backbone_parameter_count():
    m = build("cnn_lstm", 52, 10)
    c = count_parameters(m)
    # manuscript Table 5: 461,441 trainable (Keras, one LSTM bias per gate), 896 BN running statistics
    assert c["trainable_keras_equivalent"] == 461_441
    assert c["non_trainable_buffers"] == 896


@pytest.mark.parametrize("name", ["mlp", "cnn", "lstm", "gru", "bilstm", "cnn_lstm_temporal", "transformer", "gtt"])
def test_models_forward(name):
    m = build(name, 12, 4)
    assert m(torch.randn(3, 4, 12)).shape == (3,)


def test_pipeline_train_explain(prepared):
    cfg, df, P = prepared
    from rxids.evaluation.metrics import detection_metrics, select_threshold
    from rxids.evaluation.uncertainty import TemperatureScaler
    from rxids.leakage_audit.audit import full_audit
    from rxids.reliability.metrics import faithfulness_table, pairwise_agreement, cder
    from rxids.training.trainer import predict_logits, train_model
    from rxids.xai.explainers import run_explainer, model_prob_fn

    set_seed(0)
    d, T = P.X["train"].shape[2], P.X["train"].shape[1]
    model = build("gtt", d, T, domain_adversarial=True, n_domains=2)
    dom = (P.domain["train"] == "NF-ToN-IoT-v3").astype(int)
    model, hist, _ = train_model(model, P.X["train"], P.y["train"], P.X["val"], P.y["val"], torch.device("cpu"),
                                 epochs=3, batch_size=128, domains_tr=dom)
    lv = predict_logits(model, P.X["val"], torch.device("cpu"))
    ts = TemperatureScaler().fit(lv, P.y["val"])
    pv = ts.transform(lv)
    thr = select_threshold(P.y["val"], pv)
    pt = ts.transform(predict_logits(model, P.X["test"], torch.device("cpu")))
    m = detection_metrics(P.y["test"], pt, thr)
    assert 0 <= m["accuracy"] <= 1
    bg = P.X["train"][:40]
    Xe = P.X["test"][:6]
    scores = {}
    for meth in ["ig", "deeplift", "random", "lime", "shap_kernel"]:
        cfg["xai"]["shap_nsamples"] = 64
        cfg["xai"]["lime_num_samples"] = 100
        S, signed, c = run_explainer(meth, model, Xe, bg, torch.device("cpu"), cfg["xai"])
        assert S.shape == (len(Xe), d)
        scores[meth] = S
    assert len(pairwise_agreement(scores)) == 10
    ft, _ = faithfulness_table(model_prob_fn(model, torch.device("cpu"), T, d), Xe, scores, bg, steps=5)
    assert "deletion_gain_vs_random" in ft
    assert -1 <= cder(scores["ig"], scores["deeplift"], n_boot=50)["kendall"] <= 1


def test_audit_uncertainty_cf_controller_stats_bench(prepared):
    cfg, df, P = prepared
    import pandas as pd
    from rxids.leakage_audit.audit import full_audit, single_feature_shortcuts
    from rxids.data.loaders import clean_numeric, feature_frame
    from rxids.evaluation.uncertainty import SplitConformal, conformal_summary, ensemble_stats, risk_coverage, ece
    from rxids.reliability.counterfactual import evaluate_counterfactuals
    from rxids.controller.raec import fit_policy, evaluate_policy
    from rxids.statistics.tests import mcnemar_exact, friedman_nemenyi, pairwise_wilcoxon_holm, paired_bootstrap
    from rxids.deployment.benchmark import count_macs, latency, quantize_dynamic
    from sklearn.metrics import f1_score

    F = clean_numeric(feature_frame(df)).reset_index(drop=True)
    cols = [c for c in F.columns if F[c].dtype != object]
    Z = P.pre.transform(F[[c for c in P.pre.num_cols + P.pre.cat_cols]])
    rep = full_audit(P.meta, F[cols], Z, P.parts)
    assert "exact_duplicates" in rep
    sf = single_feature_shortcuts(F[cols], P.meta.label.values, P.parts)
    assert len(sf) > 0
    rng = np.random.default_rng(0)
    pm = rng.random((5, 100)); y = (rng.random(100) > 0.7).astype(int)
    st = ensemble_stats(pm)
    cp = SplitConformal().fit(st["p"][:50], y[:50], 0.1)
    assert 0 <= conformal_summary(cp.predict_set(st["p"][50:]), y[50:])["coverage"] <= 1
    cov, risk, aurc = risk_coverage(y, st["p"], st["total"])
    pol = fit_policy(st["p"], st["total"], 0.5)
    ev = evaluate_policy(pol.tier(st["p"], st["total"]), 5.0, 80.0, rng.random((100, 8)), rng.random((100, 8)))
    assert 0 <= ev["cost_saving_frac"] <= 1
    assert mcnemar_exact(y, (st["p"] > .5).astype(int), (pm[0] > .5).astype(int))["p_exact"] <= 1
    sc = pd.DataFrame(rng.random((10, 3)), columns=list("abc"))
    assert "nemenyi_cd" in friedman_nemenyi(sc)
    assert len(pairwise_wilcoxon_holm(sc, "a")) == 2
    paired_bootstrap(y, st["p"], pm[0], lambda a, b: f1_score(a, b > .5), n_boot=50)
    m = build("gtt", P.X["train"].shape[2], 4)
    assert count_macs(m, 4, P.X["train"].shape[2]) > 0
    assert len(latency(m, 4, P.X["train"].shape[2], torch.device("cpu"), (1, 8), reps=3, warmup=1)) == 2
    quantize_dynamic(m)
    d = P.X["train"].shape[2]
    cf = evaluate_counterfactuals(build("gtt", d, 4), P.X["test"][:3], P.X["train"][P.y["train"] == 0][:200],
                                  torch.device("cpu"), np.ones(d, bool), 0.5)
    assert {"valid", "dependency_violation"} <= set(cf.columns)
