"""High-level, leakage-safe data preparation shared by the notebooks.

load -> feature selection -> split (row level) -> preprocessing fitted on train -> windowing per split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import get_logger
from .data.loaders import clean_numeric, feature_frame, load_dataset
from .data.preprocessing import Preprocessor, build_windows
from .data.splits import make_split
from .feature_mapping.semantic_map import NETFLOW_CATEGORICAL, netflow_feature_columns

log = get_logger("rxids.pipeline")

PROVENANCE_FILE = "results/PROVENANCE.txt"


@dataclass
class Prepared:
    X: dict          # split -> (m,T,d) float32
    y: dict          # split -> (m,)
    groups: dict     # split -> (m,) cluster ids (host) for clustered CIs
    domain: dict     # split -> (m,) dataset name
    family: dict     # split -> (m,) attack family of the last flow
    feature_names: list
    split_report: dict
    pre: Preprocessor
    meta: pd.DataFrame
    parts: dict
    n_padded: dict


def load_netflow_corpora(names, cfg, max_rows=None) -> pd.DataFrame:
    frames = [load_dataset(n, cfg, max_rows=max_rows) for n in names]
    return pd.concat(frames, ignore_index=True)


def prepare(df: pd.DataFrame, cfg: dict, protocol: str | None = None, T: int | None = None, seed: int = 0,
            drop_shortcuts: bool = True, feature_cols: list | None = None, categorical: list | None = None,
            fit_on: str = "train") -> Prepared:
    protocol = protocol or cfg["splits"]["primary"]
    T = T or cfg["windowing"]["length"]
    F = clean_numeric(feature_frame(df))
    if feature_cols is None:
        feature_cols = netflow_feature_columns(F, drop_shortcuts=drop_shortcuts)
    F = F[feature_cols]
    meta = df[["dataset", "label", "attack", "src_ip", "dst_ip", "src_port", "dst_port", "proto", "ts"]].reset_index(drop=True)
    parts, rep = make_split(protocol, meta, F.reset_index(drop=True), cfg, seed)
    cats = [c for c in (categorical if categorical is not None else NETFLOW_CATEGORICAL) if c in F.columns]
    pre = Preprocessor(categorical=cats, log1p=cfg["features"]["log1p_heavy_tails"]).fit(F.iloc[parts[fit_on]])
    X, y, g, dom, fam, padded = {}, {}, {}, {}, {}, {}
    gcol = cfg["windowing"]["group_key"]
    for k, idx in parts.items():
        Z = pre.transform(F.iloc[idx])
        m = meta.iloc[idx].reset_index(drop=True)
        Xw, yw, gw, last, npad = build_windows(Z, m, T, cfg["windowing"].get("stride", T), gcol, cfg["windowing"]["label_rule"])
        X[k], y[k], g[k], padded[k] = Xw, yw, gw, npad
        dom[k] = m["dataset"].values[last]
        fam[k] = np.where(m["label"].values[last] == 1, m["attack"].values[last], "Benign")
        # family of an "any"-labelled window: the first attack label inside it
        log.info("%s windows=%d attack=%.3f padded_groups=%d", k, len(yw), yw.mean() if len(yw) else 0, npad)
    return Prepared(X, y, g, dom, fam, pre.feature_names, rep, pre, meta, parts, padded)


def write_provenance(kind: str, results_dir="results") -> None:
    """kind = 'real' or 'synthetic'. Manuscript export refuses to run on synthetic results."""
    import os

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "PROVENANCE.txt"), "w") as f:
        f.write(kind)


def read_provenance(results_dir="results") -> str:
    import os

    p = os.path.join(results_dir, "PROVENANCE.txt")
    return open(p).read().strip() if os.path.exists(p) else "unknown"
