"""Semantic Bridge: a documented common feature space between flow exporters with different semantics
(Argus/Bro for UNSW-NB15, Zeek for TON_IoT; extensible to CICFlowMeter and nProbe).

Every bridged feature carries a mapping-confidence level:
  exact       - same quantity and unit in both exporters
  converted   - same quantity after a unit conversion
  approximate - closest available quantity; the choice is a modelling assumption that the
                mapping-sensitivity analysis (``ALTERNATIVES``) perturbs explicitly.
Derived features are computed with ONE formula from bridged primitives, so they share semantics by
construction. Identifier fields (IPs, ports), TTLs and history-window counters (ct_*) have no
counterpart and are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRIMITIVES = ["duration_s", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts"]
DERIVED = ["src_bytes_per_pkt", "dst_bytes_per_pkt", "pkts_per_s", "bytes_per_s", "dst_byte_share",
           "dst_pkt_share", "zero_duration", "no_reply"]
CATEGORICAL = ["proto", "service", "state"]
BRIDGE_FEATURES = PRIMITIVES + DERIVED + CATEGORICAL

MAPPING_TABLE = [
    # feature, UNSW-NB15 (Argus/Bro), TON_IoT (Zeek), confidence, note
    ("duration_s", "dur", "duration", "exact", "seconds in both"),
    ("src_bytes", "sbytes", "src_ip_bytes", "approximate", "Argus transaction bytes vs Zeek IP-level bytes; alternative: Zeek payload bytes (src_bytes)"),
    ("dst_bytes", "dbytes", "dst_ip_bytes", "approximate", "as above"),
    ("src_pkts", "spkts", "src_pkts", "exact", "packets originator->responder"),
    ("dst_pkts", "dpkts", "dst_pkts", "exact", "packets responder->originator"),
    ("proto", "xProt (4=tcp, 2=udp)", "proto", "exact", "{tcp, udp, other}"),
    ("service", "xServ (coded, 999='-')", "service", "converted", "{none, dns, http, ftp, ssl, other}"),
    ("state", "xState (Argus state)", "conn_state (Zeek)", "approximate",
     "coarse {complete, no_reply, rejected, partial}: FIN/SF=complete; INT,REQ/S0=no_reply; RST/REJ,RST*=rejected; rest=partial"),
]

# alternatives used by the mapping-sensitivity analysis
ALTERNATIVES = {"ton_bytes": {"src_bytes": "src_bytes", "dst_bytes": "dst_bytes"}}

UNSW_PROTO = {4: "tcp", 2: "udp"}
UNSW_SERVICE = {999: "none", 7: "dns", 2: "http", 3: "ftp", 4: "ftp", 9: "ssl"}
UNSW_STATE = {2: "complete", 1: "no_reply", 3: "no_reply", 6: "rejected"}
ZEEK_SERVICE = {"-": "none", "dns": "dns", "http": "http", "ftp": "ftp", "ftp-data": "ftp", "ssl": "ssl"}
ZEEK_STATE = {"SF": "complete", "S0": "no_reply", "REJ": "rejected", "RSTO": "rejected", "RSTR": "rejected",
              "RSTOS0": "rejected", "RSTRH": "rejected"}


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["src_bytes_per_pkt"] = d.src_bytes / d.src_pkts.clip(lower=1)
    d["dst_bytes_per_pkt"] = d.dst_bytes / d.dst_pkts.clip(lower=1)
    dur = d.duration_s.clip(lower=1e-6)
    d["pkts_per_s"] = (d.src_pkts + d.dst_pkts) / dur
    d["bytes_per_s"] = (d.src_bytes + d.dst_bytes) / dur
    d["dst_byte_share"] = d.dst_bytes / (d.src_bytes + d.dst_bytes).clip(lower=1)
    d["dst_pkt_share"] = d.dst_pkts / (d.src_pkts + d.dst_pkts).clip(lower=1)
    d["zero_duration"] = (d.duration_s <= 0).astype(float)
    d["no_reply"] = (d.dst_pkts <= 0).astype(float)
    return d


def bridge_unsw(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"duration_s": df["dur"].astype(float), "src_bytes": df["sbytes"].astype(float),
                        "dst_bytes": df["dbytes"].astype(float), "src_pkts": df["spkts"].astype(float),
                        "dst_pkts": df["dpkts"].astype(float)})
    out["proto"] = df["xProt"].map(UNSW_PROTO).fillna("other")
    out["service"] = df["xServ"].map(UNSW_SERVICE).fillna("other")
    out["state"] = df["xState"].map(UNSW_STATE).fillna("partial")
    return _derive(out)


def bridge_ton(df: pd.DataFrame, variant: str | None = None) -> pd.DataFrame:
    bsrc, bdst = ("src_bytes", "dst_bytes") if variant == "ton_bytes" else ("src_ip_bytes", "dst_ip_bytes")
    out = pd.DataFrame({"duration_s": pd.to_numeric(df["duration"], errors="coerce").fillna(0).astype(float),
                        "src_bytes": pd.to_numeric(df[bsrc], errors="coerce").fillna(0).astype(float),
                        "dst_bytes": pd.to_numeric(df[bdst], errors="coerce").fillna(0).astype(float),
                        "src_pkts": df["src_pkts"].astype(float), "dst_pkts": df["dst_pkts"].astype(float)})
    out["proto"] = df["proto"].where(df["proto"].isin(["tcp", "udp"]), "other")
    out["service"] = df["service"].map(ZEEK_SERVICE).fillna("other")
    out["state"] = df["conn_state"].map(ZEEK_STATE).fillna("partial")
    return _derive(out)


def mapping_table() -> pd.DataFrame:
    return pd.DataFrame(MAPPING_TABLE, columns=["bridge_feature", "UNSW-NB15 (Argus/Bro)", "TON_IoT (Zeek)", "confidence", "note"])
