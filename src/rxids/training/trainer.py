"""Training loop with validation-based early stopping, checkpointing, timing and optional
domain-adversarial loss. Resampling happens inside the training partition only."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ..config import get_logger

log = get_logger("rxids.train")


def resample_train(X: np.ndarray, y: np.ndarray, method: str, seed: int = 0):
    """Imbalance treatments applied to the TRAINING windows only.
    none | class_weight (handled in the loss) | random_oversample | smote (on flattened windows)."""
    if method in ("none", "class_weight"):
        return X, y
    rng = np.random.default_rng(seed)
    if method == "random_oversample":
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        extra = rng.choice(minority, len(majority) - len(minority), replace=True)
        idx = np.r_[np.arange(len(y)), extra]
        return X[idx], y[idx]
    if method == "smote":
        from imblearn.over_sampling import SMOTE

        shp = X.shape
        Xf, yf = SMOTE(random_state=seed).fit_resample(X.reshape(len(X), -1), y)
        return Xf.reshape(-1, *shp[1:]).astype(np.float32), yf
    raise ValueError(method)


def predict_logits(model: nn.Module, X: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], device=device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_model(model: nn.Module, Xtr, ytr, Xva, yva, device, epochs=60, batch_size=512, lr=1e-3,
                weight_decay=1e-4, patience=8, class_weight=True, domains_tr=None, dom_weight=0.1,
                ckpt: str | Path | None = None, seed: int = 0, max_minutes: float | None = None):
    torch.manual_seed(seed)
    model = model.to(device)
    pos = float(ytr.mean())
    pos_weight = torch.tensor((1 - pos) / max(pos, 1e-6) if class_weight else 1.0, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dcrit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 2))
    tensors = [torch.as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32)]
    use_dom = domains_tr is not None and getattr(model, "dann", False)
    if use_dom:
        tensors.append(torch.as_tensor(domains_tr, dtype=torch.long))
    dl = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(seed), drop_last=False)
    Xva_t = torch.as_tensor(Xva, device=device)
    yva_t = torch.as_tensor(yva, dtype=torch.float32, device=device)
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tl, n = 0.0, 0
        for b in dl:
            xb, yb = b[0].to(device), b[1].to(device)
            opt.zero_grad()
            if use_dom:
                logit, dlog = model(xb, return_domain=True)
                loss = crit(logit, yb) + dom_weight * dcrit(dlog, b[2].to(device))
            else:
                loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += loss.item() * len(xb)
            n += len(xb)
        model.eval()
        with torch.no_grad():
            vlog = torch.cat([model(Xva_t[i:i + 8192]) for i in range(0, len(Xva_t), 8192)])
            vl = crit(vlog, yva_t).item()
            vacc = ((vlog > 0).float() == yva_t).float().mean().item()
        sched.step(vl)
        hist.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vl, "val_acc": vacc,
                     "lr": opt.param_groups[0]["lr"], "elapsed_s": time.perf_counter() - t0})
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            log.info("early stop at epoch %d (best val_loss %.4f)", ep, best)
            break
        if max_minutes and (time.perf_counter() - t0) / 60 > max_minutes:
            log.warning("time budget reached at epoch %d", ep)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if ckpt:
        Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "history": hist}, ckpt)
    return model, pd.DataFrame(hist), time.perf_counter() - t0
