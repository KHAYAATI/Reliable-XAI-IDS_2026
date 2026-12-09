# Architecture and pipeline

The pipeline has four lanes (Fig. 1 of the manuscript) and nine numbered components. Every stage
reads and writes plain CSV/JSON in `results_real/`, so any stage can be re-run alone and a run resumes
where it stopped.

```
A  DATA ─────────── public corpora ─▶ (1) leakage audit ─▶ split protocols ─▶ (2) Semantic Bridge ─▶ pre-processing
B  DETECTION ────── baselines (LR, RF, XGBoost, LightGBM, MLP, CNN–LSTM) · (3) GTT ensemble · (7) AIR · cross-corpus transfer · statistics
C  EXPLANATION ──── explainers (IG, DeepLIFT, Kernel SHAP, LIME) ─▶ (4) faithfulness, 3 operators ─▶ (5) FWC ─▶ (6) CDER test ─▶ robustness
D  REAL TIME ────── (8) ERP + CER routing ─▶ fast / full explainer ─▶ (9) replay testbed + 1-core INT8 edge profile ─▶ alert stream
```

| # | Component | Question it answers | Code | Stage | Result files |
|---|---|---|---|---|---|
| 1 | Leakage audit | how much of a benchmark score is memorisation? | `leakage_audit/audit.py` | A | `A_split_audit.csv`, `A_inventory.csv`, `A_single_feature_shortcuts.csv` |
| 2 | Semantic Bridge | can Argus/Bro and Zeek flows be compared feature by feature? | `feature_mapping/semantic_bridge.py` | A | `A_bridge_mapping.csv`, `A_corpus_separability_bridge.json` |
| 3 | GTT ensemble | does a differentiable, order-invariant detector match strong baselines? | `models/`, `realexp.py` | B, B2, S10B | `B_in_domain.csv`, `B2_extra.csv`, `G_seed_summary.csv` |
| 4 | Three-operator faithfulness | is an explainer's verdict an off-manifold artefact? | `reliability/metrics.py` | D, S10D | `D_faithfulness*.csv` |
| 5 | FWC | can unfaithful explainers be removed automatically? | `novel/fwc.py` | D | `D_fwc_*.csv` |
| 6 | CDER permutation test | does one detector use the same evidence in two networks? | `novel/cder_test.py` | D | `D_cder_pooled.csv` |
| 7 | AIR (negative result) | can training enforce consistent explanations? | `novel/air.py` | F | `F_air_sweep.csv` |
| 8 | ERP + CER | when is a cheap explanation good enough, with a guarantee? | `novel/erp.py`, `novel/cer.py` | E | `E_alert_reliability.csv`, `E_uaer_erp.json`, `E_cer_*.csv` |
| 9 | Real-time testbed | what latency and explanation capacity are achievable? | `deployment/testbed.py`, `scripts/realtime_testbed.py` | H | `H_testbed_<label>_*.csv` |

Other stages: C (cross-corpus transfer, mapping sensitivity), G (McNemar, Friedman/Nemenyi, Wilcoxon),
G2 (host-resampled bootstrap intervals, family-wise recall), G3 (DeLong ROC-AUC tests), S10* (ten-seed
repetitions). Pseudocode of FWC, CDER and CER: Algorithms 1–3 in the appendix of the manuscript.

From results to paper: `scripts/make_real_figures_tables.py` writes `figures_real/` and
`manuscript/generated/` (tables and `results_macros.tex`); the manuscript prints numbers only through
these macros, so no number is typed by hand. `scripts/make_pipeline_figure.py` draws Fig. 1.
