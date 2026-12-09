# Provenance of the result files

Every file in this folder was written by one execution of `notebooks/COLAB_T4_full_run.ipynb` (profile `paper`).
The copy in `notebooks/` is the executed notebook itself, with all its outputs. No file was edited afterwards, and no file
comes from another run.

| Item | Value (from `H_environment.json` and the notebook outputs) |
|---|---|
| Platform | Google Colab, Linux x86-64 |
| Hardware | NVIDIA Tesla T4 GPU (15.6 GB), 8 virtual CPUs, 54.8 GB RAM |
| Software | Python 3.13.16, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, SHAP 0.54.1, Captum 0.9.0 |
| Settings | `BUDGET.json` (seeds, epochs, explainer budgets); XGBoost on the CPU; CNN-LSTM on a 30,000-flow subsample |
| Stages | A, B, C, D, E, F, G, H, B2, G2, G3, then the ten-seed stages S10D, S10B, S10C, S10B2, S10F and G, G2, G3 again (markers `.done_*`) |
| Duration | 318.6 min for all stages |
| Real-time testbed | `H_testbed_colab-t4_*.csv`, CPU of the same runtime (8 threads and 1 thread); the GPU was not used |

Not included because of their size: trained models and caches (`cache/`) and per-flow predictions (`preds/`).
A new run of the notebook re-creates them.

`PROVENANCE.txt` contains `real`. The figure and table generator refuses to run without it.
