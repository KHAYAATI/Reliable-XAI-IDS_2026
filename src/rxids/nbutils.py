"""Helpers shared by the notebooks: setup, paths, cached data preparation, model training/evaluation.

SMOKE mode (environment variable RXIDS_SMOKE=1) runs every notebook on the synthetic fixture with tiny
budgets and writes ONLY to results_smoke/, figures_smoke/, tables_smoke/, checkpoints_smoke/ with
provenance 'synthetic'. Real runs write to results/, figures/, tables/, checkpoints/ with provenance 'real'.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ROOT, get_device, get_logger, load_config, set_seed
from .evaluation.metrics import detection_metrics, select_threshold
from .evaluation.uncertainty import TemperatureScaler, sigmoid
from .models.deep import build
from .pipeline import load_netflow_corpora, prepare, write_provenance
from .training.trainer import predict_logits, resample_train, train_model

NETFLOW = ["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-CICIDS2018-v3"]


@dataclass
class Ctx:
    cfg: dict
    smoke: bool
    device: torch.device
    RES: Path
    FIG: Path
    TAB: Path
    CKPT: Path
    seeds: list
    log: object

    def p(self, *parts) -> Path:
        q = self.RES.joinpath(*parts)
        q.parent.mkdir(parents=True, exist_ok=True)
        return q


def setup(notebook: str) -> Ctx:
    os.chdir(ROOT)
    cfg = load_config()
    smoke = os.environ.get("RXIDS_SMOKE", "0") == "1"
    suf = "_smoke" if smoke else ""
    if smoke:
        fx = ROOT / "tests" / "fixture_raw"
        if not fx.exists():
            subprocess.check_call([sys.executable, str(ROOT / "scripts" / "make_synthetic_fixture.py"), "--out", str(fx), "--rows", "1500"])
        cfg["datasets"]["root_dir"] = str(fx)
        cfg["splits"]["min_attack_per_split"] = 5
        cfg["xai"].update({"n_explain": 8, "background_size": 30, "shap_nsamples": 64, "lime_num_samples": 100, "deletion_steps": 5})
        cfg["deep_override"] = {"epochs": 2, "batch_size": 128}
        cfg["statistics"]["n_bootstrap"] = 100
    RES, FIG, TAB, CKPT = (ROOT / f"{d}{suf}" for d in ("results", "figures", "tables", "checkpoints"))
    for d in (RES, FIG, TAB, CKPT):
        d.mkdir(parents=True, exist_ok=True)
    write_provenance("synthetic" if smoke else "real", str(RES))
    seeds = cfg["quick_seeds"][:2] if smoke else cfg["seeds"]
    log = get_logger(f"nb.{notebook}", RES / "logs" / f"{notebook}.log")
    log.info("notebook %s | smoke=%s | device=%s", notebook, smoke, get_device(cfg["device"]))
    return Ctx(cfg, smoke, get_device(cfg["device"]), RES, FIG, TAB, CKPT, seeds, log)


def available(ctx: Ctx, names) -> list:
    from .data.loaders import files_for

    out = [n for n in names if files_for(n, ctx.cfg)]
    missing = [n for n in names if n not in out]
    if missing:
        ctx.log.warning("datasets not found locally (see notebook 02): %s", missing)
    return out


def prepared(ctx: Ctx, names, protocol=None, T=None, seed=0, drop_shortcuts=True, max_rows=None):
    """Cached data preparation (pickle in results/cache)."""
    protocol = protocol or ctx.cfg["splits"]["primary"]
    T = T or ctx.cfg["windowing"]["length"]
    key = f"{'+'.join(names)}_{protocol}_T{T}_s{seed}_sc{int(drop_shortcuts)}"
    f = ctx.p("cache", key + ".pkl")
    if f.exists():
        with open(f, "rb") as h:
            return pickle.load(h)
    df = load_netflow_corpora(names, ctx.cfg, max_rows or ctx.cfg["sampling"]["max_rows_per_dataset"])
    P = prepare(df, ctx.cfg, protocol=protocol, T=T, seed=seed, drop_shortcuts=drop_shortcuts)
    with open(f, "wb") as h:
        pickle.dump(P, h)
    return P


def deep_hparams(ctx: Ctx, name: str) -> tuple[dict, dict]:
    m = ctx.cfg["models"]["deep"]
    common = dict(m["common"])
    common.update(ctx.cfg.get("deep_override", {}))
    arch = {k: v for k, v in m.get(name.replace("_temporal", ""), {}).items()}
    if name in ("cnn_lstm", "cnn_gru") and "channels" in arch:
        arch["channels"] = tuple(arch["channels"])
    arch.pop("fusion", None) if name != "gtt" else None
    return common, arch


def fit_deep(ctx: Ctx, name: str, P, seed: int, imbalance: str = "class_weight", tag: str = "", **arch_over):
    """Train one deep model, calibrate on validation, choose threshold on validation, evaluate on test."""
    set_seed(seed)
    common, arch = deep_hparams(ctx, name)
    arch.update(arch_over)
    d, T = P.X["train"].shape[2], P.X["train"].shape[1]
    doms = None
    if name == "gtt":
        uniq = sorted(set(P.domain["train"]))
        arch.setdefault("n_domains", len(uniq))
        arch.setdefault("domain_adversarial", ctx.cfg["models"]["deep"]["gtt"].get("domain_adversarial", False))
        doms = np.searchsorted(uniq, P.domain["train"])
    for k in ("epochs", "batch_size", "lr", "weight_decay", "patience"):
        arch.pop(k, None)
    model = build(name, d, T, dropout=common.get("dropout", 0.2), **{k: v for k, v in arch.items() if k != "dropout"})
    Xtr, ytr = resample_train(P.X["train"], P.y["train"], imbalance, seed)
    if doms is not None and len(Xtr) != len(P.y["train"]):
        doms = None  # resampling breaks the alignment; domain loss disabled for resampled runs (logged)
    ck = ctx.CKPT / f"{name}{tag}_s{seed}.pt"
    model, hist, ttime = train_model(model, Xtr, ytr, P.X["val"], P.y["val"], ctx.device,
                                     epochs=common["epochs"], batch_size=common["batch_size"], lr=common["lr"],
                                     weight_decay=common["weight_decay"], patience=common["patience"],
                                     class_weight=(imbalance == "class_weight"), domains_tr=doms, ckpt=ck, seed=seed)
    lv = predict_logits(model, P.X["val"], ctx.device)
    lt = predict_logits(model, P.X["test"], ctx.device)
    ts = TemperatureScaler().fit(lv, P.y["val"])
    pv, pt = ts.transform(lv), ts.transform(lt)
    thr = select_threshold(P.y["val"], pv, "f1")
    m = detection_metrics(P.y["test"], pt, thr)
    m_uncal = detection_metrics(P.y["test"], sigmoid(lt), select_threshold(P.y["val"], sigmoid(lv), "f1"))
    m.update({"model": name + tag, "seed": seed, "train_time_s": ttime, "epochs_run": int(len(hist)),
              "temperature": ts.T, "imbalance": imbalance, "f1_uncalibrated": m_uncal["f1"]})
    return model, {"p_val": pv, "p_test": pt, "thr": thr, "hist": hist, "metrics": m, "logits_test": lt}


def append_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def save_preds(ctx: Ctx, name: str, seed: int, P, out: dict) -> None:
    pd.DataFrame({"y": P.y["test"], "p": out["p_test"], "group": P.groups["test"], "domain": P.domain["test"],
                  "family": P.family["test"]}).to_csv(ctx.p("predictions", f"{name}_s{seed}.csv"), index=False)
