"""Semantic feature spaces.

Two spaces are defined:

* ``CIC52`` - the 52-feature harmonised space of the original manuscript (Table A1), used only for
  Level-A reproduction. Each canonical feature has a list of aliases covering CICIDS2017 and
  CSE-CIC-IDS2018 CICFlowMeter exports. Missing features are *derived* only when a documented formula
  exists; otherwise they are reported as missing. Nothing is zero-filled silently.
* ``NETFLOW_COMMON`` - the nProbe NetFlow-v3 schema shared by the UQ NF-* corpora (same extractor and
  same definitions), used for Level-B/C cross-corpus experiments. Identifier and shortcut-prone fields
  are listed separately so that they can be ablated explicitly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# ---------------------------------------------------------------- CIC 52 (original manuscript, Table A1)
CIC52_ALIASES: dict[str, list[str]] = {
    "flow_duration": ["Flow Duration"],
    "flow_iat_mean": ["Flow IAT Mean"],
    "flow_iat_std": ["Flow IAT Std"],
    "tot_fwd_pkts": ["Total Fwd Packets", "Tot Fwd Pkts"],
    "tot_bwd_pkts": ["Total Backward Packets", "Tot Bwd Pkts"],
    "subflow_fwd_bytes": ["Subflow Fwd Bytes", "Subflow Fwd Byts"],
    "subflow_bwd_pkts": ["Subflow Bwd Packets", "Subflow Bwd Pkts"],
    "fwd_pkt_len_mean": ["Fwd Packet Length Mean", "Fwd Pkt Len Mean"],
    "fwd_pkt_len_std": ["Fwd Packet Length Std", "Fwd Pkt Len Std"],
    "bwd_pkt_len_mean": ["Bwd Packet Length Mean", "Bwd Pkt Len Mean"],
    "bwd_pkt_len_std": ["Bwd Packet Length Std", "Bwd Pkt Len Std"],
    "fwd_pkt_len_max": ["Fwd Packet Length Max", "Fwd Pkt Len Max"],
    "fwd_pkt_len_min": ["Fwd Packet Length Min", "Fwd Pkt Len Min"],
    "bwd_pkt_len_max": ["Bwd Packet Length Max", "Bwd Pkt Len Max"],
    "bwd_pkt_len_min": ["Bwd Packet Length Min", "Bwd Pkt Len Min"],
    "totlen_fwd_bytes": ["Total Length of Fwd Packets", "TotLen Fwd Pkts"],
    "totlen_bwd_bytes": ["Total Length of Bwd Packets", "TotLen Bwd Pkts"],
    "fwd_header_len": ["Fwd Header Length", "Fwd Header Len"],
    "bwd_header_len": ["Bwd Header Length", "Bwd Header Len"],
    "fwd_seg_size_avg": ["Avg Fwd Segment Size", "Fwd Seg Size Avg"],
    "bwd_seg_size_avg": ["Avg Bwd Segment Size", "Bwd Seg Size Avg"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "fwd_iat_std": ["Fwd IAT Std"],
    "fwd_iat_max": ["Fwd IAT Max"],
    "fwd_iat_min": ["Fwd IAT Min"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "bwd_iat_std": ["Bwd IAT Std"],
    "bwd_iat_max": ["Bwd IAT Max"],
    "bwd_iat_min": ["Bwd IAT Min"],
    "fin_flag_cnt": ["FIN Flag Count", "FIN Flag Cnt"],
    "syn_flag_cnt": ["SYN Flag Count", "SYN Flag Cnt"],
    "rst_flag_cnt": ["RST Flag Count", "RST Flag Cnt"],
    "psh_flag_cnt": ["PSH Flag Count", "PSH Flag Cnt"],
    "ack_flag_cnt": ["ACK Flag Count", "ACK Flag Cnt"],
    "urg_flag_cnt": ["URG Flag Count", "URG Flag Cnt"],
    "flow_byts_per_s": ["Flow Bytes/s", "Flow Byts/s"],
    "flow_pkts_per_s": ["Flow Packets/s", "Flow Pkts/s"],
    "fwd_pkts_per_s": ["Fwd Packets/s", "Fwd Pkts/s"],
    "bwd_pkts_per_s": ["Bwd Packets/s", "Bwd Pkts/s"],
    "fwd_byts_per_s": ["Fwd Bytes/s", "Fwd Byts/s"],
    "bwd_byts_per_s": ["Bwd Bytes/s", "Bwd Byts/s"],
    "down_up_ratio": ["Down/Up Ratio"],
    "pkt_size_avg": ["Average Packet Size", "Pkt Size Avg"],
    "active_mean": ["Active Mean"],
    "active_std": ["Active Std"],
    "idle_mean": ["Idle Mean"],
    "idle_std": ["Idle Std"],
    "subflow_fwd_pkts": ["Subflow Fwd Packets", "Subflow Fwd Pkts"],
    "protocol": ["Protocol"],
    "dst_port_class": ["Destination Port", "Dst Port"],
    "src_port_class": ["Source Port", "Src Port"],
    "init_win_bytes_fwd": ["Init_Win_bytes_forward", "Init Fwd Win Byts"],
}
CIC52 = list(CIC52_ALIASES)
CIC52_CATEGORICAL = ["protocol", "dst_port_class", "src_port_class"]

# Documented derivations (used only if the native column is absent; every use is logged).
CIC52_DERIVATIONS = {
    "fwd_byts_per_s": ("totlen_fwd_bytes", "flow_duration"),  # bytes / (duration[us] / 1e6)
    "bwd_byts_per_s": ("totlen_bwd_bytes", "flow_duration"),
}


def port_class(p: pd.Series) -> pd.Series:
    p = pd.to_numeric(p, errors="coerce")
    return pd.Series(np.select([p < 1024, p < 49152], [0, 1], default=2), index=p.index).where(p.notna(), -1)


@dataclass
class MappingReport:
    found: dict[str, str] = field(default_factory=dict)
    derived: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def map_cic52(df: pd.DataFrame) -> tuple[pd.DataFrame, MappingReport]:
    """Map a CICFlowMeter dataframe onto the 52-feature space. Missing features are NOT filled."""
    lookup = {norm(c): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    rep = MappingReport()
    for feat, aliases in CIC52_ALIASES.items():
        col = next((lookup[norm(a)] for a in aliases if norm(a) in lookup), None)
        if col is None:
            continue
        rep.found[feat] = col
        if feat in ("dst_port_class", "src_port_class"):
            out[feat] = port_class(df[col])
        else:
            out[feat] = pd.to_numeric(df[col], errors="coerce")
    for feat, (num, dur) in CIC52_DERIVATIONS.items():
        if feat not in out and num in out and dur in out:
            out[feat] = out[num] / (out[dur].clip(lower=1) / 1e6)
            rep.derived.append(feat)
    rep.missing = [f for f in CIC52 if f not in out]
    ordered = [f for f in CIC52 if f in out]
    return out[ordered], rep


# ---------------------------------------------------------------- NetFlow-v3 common space
NETFLOW_IDENTIFIERS = [
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID",
]
# Fields frequently reported as testbed artefacts / shortcuts. Kept out by default, ablated in nb 03/16.
NETFLOW_SHORTCUT_CANDIDATES = ["MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "L4_SRC_PORT", "L4_DST_PORT"]
NETFLOW_CATEGORICAL = ["PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"]
NETFLOW_LABELS = ["Label", "Attack"]


def netflow_feature_columns(df: pd.DataFrame, drop_shortcuts: bool = True) -> list[str]:
    drop = set(NETFLOW_IDENTIFIERS) | set(NETFLOW_LABELS) | {"Dataset"}
    if drop_shortcuts:
        drop |= set(NETFLOW_SHORTCUT_CANDIDATES)
    cols = [c for c in df.columns if c not in drop and not c.startswith("_")]
    return [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]


def compatibility_matrix(columns_by_dataset: dict[str, list[str]], canonical: list[str]) -> pd.DataFrame:
    """Boolean matrix canonical feature x dataset: is the feature natively present?"""
    rows = {}
    for ds, cols in columns_by_dataset.items():
        ncols = {norm(c) for c in cols}
        rows[ds] = [norm(f) in ncols for f in canonical]
    return pd.DataFrame(rows, index=canonical)


def common_feature_set(columns_by_dataset: dict[str, list[str]]) -> list[str]:
    """Intersection by exact canonical name (NetFlow corpora share one extractor, so names are semantic)."""
    sets = [set(c) for c in columns_by_dataset.values()]
    common = set.intersection(*sets) if sets else set()
    first = next(iter(columns_by_dataset.values()))
    return [c for c in first if c in common]
