# Reliable-XAI-IDS

[![tests](https://github.com/KHAYAATI/Reliable-XAI-IDS_2026/actions/workflows/tests.yml/badge.svg)](https://github.com/KHAYAATI/Reliable-XAI-IDS_2026/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository holds the code and results of the article **"Data documentation and data provenance for trustworthy
explainable intrusion detection: a leakage-audited, cross-network evaluation of explanation faithfulness with
conformal routing"**. The authors are M. Khayati, M. Bensalih, R. Bourigue, D. Ait Omar and M. Baslam (Sultan Moulay Slimane
University). The article is submitted to *Scientific Reports*.

Intrusion detectors increasingly justify their alerts with feature attributions. This repository tests whether those
explanations are **faithful**, **consistent across networks** and **affordable in real time**. It uses two public
corpora exported by different tools: UNSW-NB15 (Argus/Bro) and TON_IoT (Zeek). The evaluation runs under a leakage
audit, with ten seeds and six baselines. Every data file is pinned by its SHA-256 checksum and every reported
number is traced to a result file.

## Main results (all from `results_real/`, one Colab T4 run)
| | Finding | Evidence |
|---|---|---|
| Leakage | 57.8 % of TON_IoT random-split test flows copy training flows. On unseen hosts, ROC-AUC stays close to 1 but thresholds fitted on other hosts fail. | validated |
| Transfer | No detector transfers between the corpora (target ROC-AUC ≤ 0.53; inverted rankings). | validated |
| Detector | GTT (tabular configuration) does not beat tree ensembles or a plain MLP. | partly validated |
| Faithfulness | Kernel SHAP, IG and DeepLIFT beat random rankings under 3 replacement operators; LIME does not. The ranking does not depend on the operator. | validated |
| FWC | Gives LIME weight 0 automatically; not better than Kernel SHAP alone. | partly validated |
| CDER | The same detector uses different evidence in the two networks, in all 10 seeds. | validated |
| AIR | The attribution-invariance penalty does not remove this difference. | not validated (negative result) |
| CER | The rate of unreliable fast explanations stays at the chosen level on held-out alerts; the guarantee is marginal, not per corpus. | validated |
| Real time | Emulated single CPU thread: 30,000 flows/s detection and about 21 alerts/s full explanation (28 with CER α = 0.20); no physical edge device. | validated (emulation) |

Architecture and pipeline: `docs/ARCHITECTURE.md`. Datasets and provenance: `docs/DATASETS.md`.

## Quick start (Linux, macOS, Windows)
```bash
git clone https://github.com/KHAYAATI/Reliable-XAI-IDS_2026.git
cd Reliable-XAI-IDS_2026
python -m venv .venv && source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests                                     # 17 tests, about 30 s, no download needed

python scripts/run_pipeline.py --download                     # UNSW-NB15 partition + TON_IoT, SHA-256 checked
python scripts/run_pipeline.py --paper                        # figures (figures_real/) and LaTeX tables (manuscript/generated/)
python scripts/run_pipeline.py --profile paper --fresh        # recompute every stage (a GPU is recommended; several hours)
python scripts/run_pipeline.py --stages D E --fresh          # recompute selected stages only
python scripts/realtime_testbed.py --threads 4 1 --label my-device
```
`results_real/RESULTS_PROVENANCE.md` describes the run that produced every result file.

## The notebook
One notebook produced all the results of the article: `notebooks/COLAB_T4_full_run.ipynb`. It is stored in its
executed form, with every output. It was run once on Google Colab (NVIDIA Tesla T4 GPU, 8 virtual CPUs, 54.8 GB RAM;
318.6 min). It runs the stages A, B, C, D, E, F, G, H, B2, G2 and G3, then the ten-seed stages. It writes
`results_real/` and the real-time testbed files.

To repeat the run, open `notebooks/COLAB_T4_rerun.ipynb` in Colab. This is the same notebook with its outputs cleared;
it clones this repository. Choose a T4 GPU runtime, then *Run all*. The notebook keeps the shipped results as
`results_real_article/` for comparison, recomputes every stage, and offers a zip of the new results for download.
Every stage is resumable.

## Real-time testbed on your own hardware
```bash
python scripts/realtime_testbed.py --threads 4 1 --label my-device
```
Writes `results_real/H_testbed_<label>_detection.csv` (latency p50/p95/p99, sustained flows/s, FP32 vs INT8) and
`_explanation.csv` (alerts/s that can be explained within 1 s: full, CER alpha 0.10/0.20, fast only).

## Repository layout
| Path | What |
|---|---|
| `src/rxids/` | library: loaders, splits, leakage audit, Semantic Bridge, models (GTT and baselines), training, calibration, explainers, reliability metrics, novel components (`novel/`: FWC, CDER test, AIR, ERP, CER), statistics, deployment testbed |
| `src/rxids/realexp.py`, `seeds10.py` | the experiment: resumable stages A, B, B2, C, D, E, F, G, G2, G3, H and ten-seed stages S10* |
| `results_real/` | every result of the article (CSV/JSON) from the Colab T4 run; `RESULTS_PROVENANCE.md` describes the run |
| `figures_real/` | the figures of the article (PDF and PNG) |
| `notebooks/` | `COLAB_T4_full_run.ipynb` (executed, produced every result) and `COLAB_T4_rerun.ipynb` (same notebook, outputs cleared, for a new run) |
| `scripts/` | `run_pipeline.py` (command line), data download (SHA-256 checked), real-time testbed, figure and LaTeX-table generator, Fig. 1 drawing, synthetic fixture for the tests |
| `configuration/` | YAML settings |
| `tests/` | 17 tests (smoke tests and tests of the novel components, incl. an empirical check of the CER guarantee) |
| `docs/` | architecture and pipeline, datasets and provenance |
| `.github/workflows/` | continuous integration: tests on Linux and Windows and regeneration of the tables |

## Not in the repository
Raw data (`data/raw/`, downloaded by `scripts/download_public_mirrors.py`), trained models and caches
(`results_real/cache/`, about 270 MB) and per-flow predictions (`results_real/preds/`, about 130 MB).
The paper run re-creates them; the real-time testbed and the explanation stages need them.

## Integrity rules built into the code
Split before fitting; de-duplication and host-disjoint splits audited; resampling only on training rows;
thresholds, temperatures, FWC weights, ERP coefficients and CER thresholds fitted on validation data;
identifiers excluded and shortcut fields ablated explicitly; every explainer configuration and runtime
logged; hardware read from the machine; data files pinned by SHA-256; figures, tables and every number of the
article generated from the result files.

## Citation
See `CITATION.cff`. Please also cite UNSW-NB15 and TON_IoT (references in `docs/DATASETS.md`).

## Licence
MIT (code). The datasets keep their own terms of use.
