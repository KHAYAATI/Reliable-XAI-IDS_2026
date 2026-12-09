"""Configuration, reproducibility and device helpers for Reliable-XAI-IDS."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str, logfile: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(h)
        if logfile is not None:
            Path(logfile).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(logfile)
            fh.setFormatter(logging.Formatter(LOG_FORMAT))
            logger.addHandler(fh)
    return logger


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration.yaml (and nested dataset/model/experiment files)."""
    path = Path(path) if path else ROOT / "configuration" / "configuration.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("datasets", "models", "experiments"):
        sub = ROOT / "configuration" / f"{key}.yaml"
        if sub.exists():
            with open(sub, encoding="utf-8") as f:
                cfg[key] = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch optional for classical-only runs
        pass


def get_device(prefer: str = "auto"):
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def environment_report() -> dict[str, Any]:
    """Record software and hardware versions. Never invented: read from the running system."""
    rep: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import psutil

        rep["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except ImportError:
        pass
    for mod in ["numpy", "pandas", "sklearn", "torch", "captum", "shap", "lime", "xgboost", "lightgbm", "scipy"]:
        try:
            m = __import__(mod)
            rep[f"v_{mod}"] = getattr(m, "__version__", "unknown")
        except Exception:
            rep[f"v_{mod}"] = "not installed"
    try:
        import torch

        rep["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            rep["gpu_name"] = torch.cuda.get_device_name(0)
            rep["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            rep["cuda_version"] = torch.version.cuda
    except Exception:
        pass
    return rep


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


@dataclass
class Timer:
    name: str = "block"
    elapsed: float = 0.0

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t
