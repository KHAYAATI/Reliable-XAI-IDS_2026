"""Attribution-Invariance Regularisation (AIR).

When one detector serves several networks (domains), analysts expect the same kind of evidence to drive
its alerts everywhere. AIR adds to the classification loss a penalty on the discrepancy between the
domain-conditioned mean input-gradient profiles of the batch:

    L = BCE_w(f(x), y) + lambda * sum_{a<b} || gbar_a - gbar_b ||_2^2 ,
    gbar_d = mean_{i in batch, dom(i)=d, y_i=1} | d f(x_i) / d x_i | / || . ||_1   (summed over time steps)

The profiles are L1-normalised, so the penalty acts on the *shape* of the attribution profile, not on
its scale. Only attack windows enter the profiles (explanations are produced for alerts). Gradients of
the penalty use double back-propagation (create_graph=True). lambda = 0 recovers ordinary training.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def air_penalty(model, xb, yb, db, n_domains):
    x = xb.clone().requires_grad_(True)
    out = model(x)
    g = torch.autograd.grad(out.sum(), x, create_graph=True)[0].abs()
    g = g.sum(1) if g.dim() == 3 else g                     # (B, d)
    profiles = []
    for d in range(n_domains):
        m = (db == d) & (yb > 0.5)
        if m.sum() >= 2:
            p = g[m].mean(0)
            profiles.append(p / (p.sum() + 1e-8))
    pen = torch.zeros((), device=xb.device)
    for i in range(len(profiles)):
        for j in range(i + 1, len(profiles)):
            pen = pen + ((profiles[i] - profiles[j]) ** 2).sum()
    return pen, out


def train_air(model, Xtr, ytr, dtr, Xva, yva, device, lam=1.0, epochs=30, batch_size=512, lr=1e-3,
              weight_decay=1e-4, patience=5, seed=0):
    torch.manual_seed(seed)
    model = model.to(device)
    nd = int(dtr.max()) + 1
    pos = float(ytr.mean())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    dl = DataLoader(TensorDataset(torch.as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32), torch.as_tensor(dtr)),
                    batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv, yv = torch.as_tensor(Xva, device=device), torch.as_tensor(yva, dtype=torch.float32, device=device)
    best, state, wait, hist, t0 = np.inf, None, 0, [], time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tl = tp = 0.0
        for xb, yb, db in dl:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            opt.zero_grad()
            if lam > 0:
                pen, out = air_penalty(model, xb, yb, db, nd)
                loss = crit(out, yb) + lam * pen
                tp += pen.item() * len(xb)
            else:
                loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            tl += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = crit(torch.cat([model(Xv[i:i + 8192]) for i in range(0, len(Xv), 8192)]), yv).item()
        hist.append({"epoch": ep, "train_loss": tl / len(Xtr), "air_penalty": tp / len(Xtr), "val_loss": vl})
        if vl < best - 1e-5:
            best, wait, state = vl, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model, pd.DataFrame(hist), time.perf_counter() - t0
