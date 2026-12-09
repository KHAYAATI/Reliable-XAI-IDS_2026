"""Publication figures, always drawn from result CSV files (rule 15). Saved as PNG (300 dpi), PDF and SVG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "figure.dpi": 110, "axes.titlesize": 9, "legend.frameon": False})
PALETTE = ["#1f4e79", "#c55a11", "#548235", "#7030a0", "#bf9000", "#2e75b6", "#7f7f7f", "#a50021"]


def save(fig, name: str, outdir: str = "figures", formats=("png", "pdf", "svg")):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(Path(outdir) / f"{name}.{f}", bbox_inches="tight")
    plt.close(fig)


def bar_with_ci(df: pd.DataFrame, x: str, y: str, lo: str | None = None, hi: str | None = None, title="", ylabel=""):
    fig, ax = plt.subplots(figsize=(6, 3))
    err = None if lo is None else np.vstack([df[y] - df[lo], df[hi] - df[y]])
    ax.bar(df[x].astype(str), df[y], yerr=err, color=PALETTE[0], capsize=3)
    ax.set_ylabel(ylabel or y); ax.set_title(title); ax.tick_params(axis="x", rotation=45)
    return fig


def curves(curve_df: pd.DataFrame, x: str, y: str, hue: str, title="", xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for i, (k, g) in enumerate(curve_df.groupby(hue)):
        ax.plot(g[x], g[y], label=str(k), color=PALETTE[i % len(PALETTE)], lw=1.5)
    ax.set_xlabel(xlabel or x); ax.set_ylabel(ylabel or y); ax.set_title(title); ax.legend(fontsize=7)
    return fig


def heatmap(M: pd.DataFrame, title="", fmt="{:.2f}", cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(0.6 * M.shape[1] + 2, 0.45 * M.shape[0] + 1.5))
    im = ax.imshow(M.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right"); ax.set_yticks(range(M.shape[0]), M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="white" if (vmax is not None and v < (vmin + vmax) / 2) else "black")
    fig.colorbar(im, ax=ax, fraction=0.03); ax.set_title(title)
    return fig


def confusion(cm: np.ndarray, labels=("Benign", "Attack"), title=""):
    fig, ax = plt.subplots(figsize=(3, 2.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    return fig
