"""SYNTHETIC smoke-test fixture - NOT DATA, NOT RESULTS.

Writes three tiny CSV files that follow the NetFlow-v3 column schema so that the notebooks and tests can
be executed end to end without the real corpora. Values are random draws; nothing computed on them is a
finding. The pipeline marks every run on this fixture with provenance 'synthetic', and the manuscript
exporter refuses to use such results.

Usage:  python scripts/make_synthetic_fixture.py --out tests/fixture_raw --rows 3000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
        "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
        "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
        "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
        "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
        "SRC_TO_DST_IAT_AVG", "DST_TO_SRC_IAT_AVG"]


def make(name: str, rows: int, shift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hosts = [f"10.0.{seed}.{i}" for i in range(40)]
    attackers = hosts[:6]
    src = rng.choice(hosts, rows)
    y = np.isin(src, attackers) & (rng.random(rows) < 0.8)
    base = rng.lognormal(3 + shift, 1.0, (rows, len(COLS)))
    base[y] *= rng.lognormal(0.6, 0.3, (y.sum(), len(COLS)))
    df = pd.DataFrame(base.round(2), columns=COLS)
    df["IPV4_SRC_ADDR"] = src
    df["IPV4_DST_ADDR"] = rng.choice([f"192.168.1.{i}" for i in range(20)], rows)
    df["L4_SRC_PORT"] = rng.integers(1024, 65535, rows)
    df["L4_DST_PORT"] = rng.choice([22, 53, 80, 443, 1883, 8080], rows)
    df["PROTOCOL"] = rng.choice([6, 17], rows)
    df["L7_PROTO"] = rng.choice([7.0, 91.0, 5.0], rows)
    df["FLOW_START_MILLISECONDS"] = np.sort(rng.integers(1_600_000_000_000, 1_600_000_000_000 + 86_400_000 * 3, rows))
    df["FLOW_END_MILLISECONDS"] = df["FLOW_START_MILLISECONDS"] + df["FLOW_DURATION_MILLISECONDS"].astype(int)
    df["Label"] = y.astype(int)
    df["Attack"] = np.where(y, rng.choice(["DoS", "Scanning", "Brute Force"], rows), "Benign")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixture_raw")
    ap.add_argument("--rows", type=int, default=3000)
    a = ap.parse_args()
    for i, name in enumerate(["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-CICIDS2018-v3"]):
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        make(name, a.rows, shift=0.4 * i, seed=i).to_csv(d / f"{name}_SYNTHETIC.csv", index=False)
    print("synthetic fixture written to", a.out)
