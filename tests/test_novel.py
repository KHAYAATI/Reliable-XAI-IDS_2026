"""Unit tests of the novel components (random inputs; checks correctness properties, not findings)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rxids.novel import cer, fwc, erp  # noqa: E402
from rxids.novel.air import train_air, air_penalty  # noqa: E402
from rxids.novel.cder_test import permutation_test  # noqa: E402
from rxids.models.deep import build  # noqa: E402
from rxids.feature_mapping.semantic_bridge import bridge_ton, bridge_unsw, BRIDGE_FEATURES  # noqa: E402


def test_fwc_weights_and_fallback():
    w, fb = fwc.fit_weights({"ig": 0.2, "lime": -0.1, "shap_kernel": 0.2})
    assert not fb and abs(sum(w.values()) - 1) < 1e-9 and w["lime"] == 0
    w, fb = fwc.fit_weights({"ig": -0.2, "lime": -0.1})
    assert fb and np.isclose(w["ig"], 0.5)
    S = {"ig": np.random.rand(4, 6), "lime": np.random.rand(4, 6)}
    assert fwc.consensus(S, {"ig": 1.0, "lime": 0.0}).shape == (4, 6)


def test_cer_guarantee_empirically():
    rng = np.random.default_rng(0)
    s = rng.random(4000)
    z = (rng.random(4000) < 0.15 + 0.6 * s).astype(int)   # unreliability increases with the score
    for a in [0.05, 0.1]:
        rv = cer.repeated_validity(s, z, a, n_rep=200)
        assert rv["mean_test_risk"] <= a + 0.01           # CRC guarantee in expectation
    c = cer.calibrate(s[:100], z[:100], 0.0001)
    assert c["lambda"] == -np.inf                          # infeasible alpha -> everything to the full tier


def test_permutation_test_detects_shift():
    rng = np.random.default_rng(1)
    A = rng.random((100, 8)) * np.arange(1, 9)
    B = rng.random((100, 8)) * np.arange(8, 0, -1)
    assert permutation_test(A, B, B=200)["p_value"] < 0.05
    assert permutation_test(A, A[rng.permutation(100)], B=200)["p_value"] > 0.05


def test_air_penalty_and_training():
    m = build("gtt", 6, 1, n_domains=1)
    x = torch.randn(64, 1, 6); y = (torch.rand(64) > .5).float(); d = (torch.rand(64) > .5).long()
    pen, out = air_penalty(m, x, y, d, 2)
    pen.backward()
    X = np.random.randn(300, 1, 6).astype(np.float32); Y = (np.random.rand(300) > .5).astype(int); D = (np.random.rand(300) > .5).astype(int)
    m, h, _ = train_air(m, X, Y, D, X[:50], Y[:50], torch.device("cpu"), lam=1.0, epochs=2, batch_size=64)
    assert "air_penalty" in h


def test_semantic_bridge_columns():
    u = pd.DataFrame({"dur": [0.1, 0], "sbytes": [100, 50], "dbytes": [0, 20], "spkts": [2, 1], "dpkts": [0, 1],
                      "xProt": [4, 2], "xServ": [999, 7], "xState": [2, 1]})
    t = pd.DataFrame({"duration": [0.1, 0], "src_ip_bytes": [100, 50], "dst_ip_bytes": [0, 20], "src_bytes": [60, 10], "dst_bytes": [0, 5],
                      "src_pkts": [2, 1], "dst_pkts": [0, 1], "proto": ["tcp", "icmp"], "service": ["-", "dns"], "conn_state": ["SF", "S0"]})
    a, b = bridge_unsw(u), bridge_ton(t)
    assert list(a.columns) == list(b.columns) and set(BRIDGE_FEATURES) == set(a.columns)
    assert a.state.tolist() == ["complete", "no_reply"] and b.state.tolist() == ["complete", "no_reply"]
    assert b.proto.tolist() == ["tcp", "other"]


def test_erp_features():
    F = erp.build_features(np.array([.9, .6]), np.array([.01, .2]), .5, np.array([1., 2.]), np.random.rand(2, 5), np.random.rand(2, 5), np.array([.9, .6]), .1)
    assert F.shape == (2, len(erp.FEATURES))
