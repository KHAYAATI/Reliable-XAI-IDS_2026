"""Dataset loading, label harmonisation and inventory.

The functions read the CSV files you downloaded into ``data/raw/<dataset>/``. They never download
silently: notebook 02 prints the official page and the exact manual steps for every dataset.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT, get_logger, sha256_file
from ..feature_mapping.semantic_map import norm

log = get_logger("rxids.data")

CANON_META = ["dataset", "label", "attack", "src_ip", "dst_ip", "src_port", "dst_port", "proto", "ts"]

NETFLOW_META = {
    "src_ip": "IPV4_SRC_ADDR", "dst_ip": "IPV4_DST_ADDR", "src_port": "L4_SRC_PORT",
    "dst_port": "L4_DST_PORT", "proto": "PROTOCOL", "ts": "FLOW_START_MILLISECONDS",
}


def files_for(name: str, cfg: dict, glob_key: str = "path_glob") -> list[Path]:
    dcfg = cfg["datasets"]["datasets"][name]
    pattern = str(ROOT / cfg["datasets"].get("root_dir", "data/raw") / dcfg[glob_key])
    return sorted(Path(p) for p in glob.glob(pattern))


def _read_csvs(files: list[Path], max_rows: int | None, seed: int = 0) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError("No CSV file found. See notebook 02 for download instructions.")
    parts = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df["_source_file"] = f.name
        parts.append(df)
        log.info("read %s rows=%d cols=%d", f.name, len(df), df.shape[1])
    df = pd.concat(parts, ignore_index=True)
    # Some CIC files repeat the header line inside the CSV: drop those rows.
    first = df.columns[0]
    df = df[df[first].astype(str) != first]
    if max_rows and len(df) > max_rows:
        log.warning("capping %d -> %d rows (uniform, before any split; documented in inventory)", len(df), max_rows)
        df = df.sample(n=max_rows, random_state=seed).sort_index()
    return df.reset_index(drop=True)


def _parse_ts(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return (t.astype("int64") // 1_000_000).where(t.notna(), np.nan).astype(float)


def load_dataset(name: str, cfg: dict, max_rows: int | None = None, glob_key: str = "path_glob") -> pd.DataFrame:
    """Return a dataframe with canonical metadata columns + native feature columns."""
    dcfg = cfg["datasets"]["datasets"][name]
    df = _read_csvs(files_for(name, cfg, glob_key), max_rows)
    lab = dcfg["label_col"]
    lookup = {norm(c): c for c in df.columns}
    lab = lookup.get(norm(lab), lab)
    raw_label = df[lab]
    meta = pd.DataFrame(index=df.index)
    meta["dataset"] = name
    if pd.api.types.is_numeric_dtype(raw_label) and set(pd.unique(raw_label.dropna())) <= {0, 1}:
        meta["label"] = raw_label.astype(int)
        acol = dcfg.get("attack_col")
        acol = lookup.get(norm(acol), acol) if acol else None
        meta["attack"] = df[acol].astype(str) if acol in df else np.where(meta["label"] == 1, "attack", "Benign")
    else:
        benign = {str(b).lower() for b in dcfg.get("benign_values", ["benign"])}
        meta["attack"] = raw_label.astype(str).str.strip()
        meta["label"] = (~meta["attack"].str.lower().isin(benign)).astype(int)
    if dcfg["family"] == "netflow":
        for k, c in NETFLOW_META.items():
            meta[k] = df[c] if c in df else np.nan
        meta["ts"] = pd.to_numeric(meta["ts"], errors="coerce")
    else:
        for k in ("src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"):
            c = dcfg.get(f"{k}_col")
            c = lookup.get(norm(c), c) if c else None
            key = {"protocol": "proto", "timestamp": "ts"}.get(k, k)
            meta[key] = df[c] if c in df else np.nan
        meta["ts"] = _parse_ts(meta["ts"]) if meta["ts"].notna().any() else np.nan
    drop = {lab} | ({dcfg.get("attack_col")} if dcfg.get("attack_col") else set())
    feats = df[[c for c in df.columns if c not in drop]]
    out = pd.concat([meta, feats.add_prefix("f::")], axis=1)
    log.info("%s: %d rows, %d attack (%.2f%%)", name, len(out), out.label.sum(), 100 * out.label.mean())
    return out


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    f = df[[c for c in df.columns if c.startswith("f::")]].copy()
    f.columns = [c[3:] for c in f.columns]
    return f


def clean_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """Coerce to float, map +/-inf to NaN. Imputation is fitted on train only (preprocessing.py)."""
    X = X.apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)


def inventory(name: str, cfg: dict, df: pd.DataFrame | None = None, checksums: bool = True) -> dict:
    files = files_for(name, cfg)
    rec = {"dataset": name, "n_files": len(files),
           "official_page": cfg["datasets"]["datasets"][name].get("official_page")}
    if checksums:
        rec["sha256"] = {f.name: sha256_file(f) for f in files}
    if df is not None:
        rec.update({
            "n_records": int(len(df)),
            "n_native_features": int(sum(c.startswith("f::") for c in df.columns)),
            "attack_fraction": float(df.label.mean()),
            "n_attack_categories": int(df.loc[df.label == 1, "attack"].nunique()),
            "attack_categories": df.loc[df.label == 1, "attack"].value_counts().to_dict(),
            "has_timestamps": bool(df.ts.notna().any()),
            "has_host_ids": bool(df.src_ip.notna().any()),
            "n_src_hosts": int(df.src_ip.nunique()) if df.src_ip.notna().any() else 0,
        })
    return rec
