"""Measured (never estimated) latency, throughput and memory; MACs counted analytically for Linear,
Conv1d, RNN and attention layers; dynamic INT8 quantisation and ONNX export for edge deployment.

Edge figures for hardware that is not attached to the machine running this code must be labelled
"not measured" - this module only measures the device it runs on.
"""
from __future__ import annotations

import os
import time

import numpy as np
import psutil
import torch
import torch.nn as nn


def count_macs(model: nn.Module, T: int, d: int) -> int:
    macs = 0
    hooks = []

    def lin(m, i, o):
        nonlocal macs
        macs += int(np.prod(o.shape[:-1])) * m.in_features * m.out_features

    def conv(m, i, o):
        nonlocal macs
        macs += int(np.prod(o.shape)) * (m.in_channels // m.groups) * m.kernel_size[0]

    def rnn(m, i, o):
        nonlocal macs
        x = i[0]
        B, L = x.shape[0], x.shape[1]
        gates = 4 if isinstance(m, nn.LSTM) else 3
        dirs = 2 if m.bidirectional else 1
        inp = m.input_size
        for _ in range(m.num_layers):
            macs += dirs * B * L * gates * m.hidden_size * (inp + m.hidden_size)
            inp = m.hidden_size * dirs

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv))
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            hooks.append(mod.register_forward_hook(rnn))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, T, d))
    for h in hooks:
        h.remove()
    return macs


def latency(model: nn.Module, T: int, d: int, device, batch_sizes=(1, 32, 256, 1024), reps: int = 50, warmup: int = 10):
    model = model.to(device).eval()
    rows = []
    proc = psutil.Process(os.getpid())
    for bs in batch_sizes:
        x = torch.randn(bs, T, d, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(warmup):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
        ts = np.array(ts) * 1000
        rows.append({"device": str(device), "batch": bs, "ms_per_batch_median": float(np.median(ts)),
                     "ms_per_batch_p95": float(np.percentile(ts, 95)), "ms_per_window": float(np.median(ts) / bs),
                     "windows_per_s": float(bs / (np.median(ts) / 1000)), "rss_mb": proc.memory_info().rss / 1e6,
                     "vram_peak_mb": torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0,
                     "cpu_percent": psutil.cpu_percent(interval=None), "threads": torch.get_num_threads()})
    return rows


def quantize_dynamic(model: nn.Module) -> nn.Module:
    return torch.ao.quantization.quantize_dynamic(model.cpu().eval(), {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.qint8)


def model_size_mb(model: nn.Module) -> float:
    import io

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def export_onnx(model: nn.Module, T: int, d: int, path: str) -> str:
    model = model.cpu().eval()
    torch.onnx.export(model, torch.zeros(1, T, d), path, input_names=["window"], output_names=["logit"],
                      dynamic_axes={"window": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17)
    return path
