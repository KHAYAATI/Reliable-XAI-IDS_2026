"""Figure 1: architecture and pipeline of the study (drawn from the code structure; numbers from results_real/).
Numbered badges mark the nine novel components (Supplementary Table S0)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures_real"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2})
fig, ax = plt.subplots(figsize=(7.1, 5.4), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 78); ax.axis("off")

LANES = [  # y0, height, label, face colour
    (59.0, 17.5, "A  Data", "#E8EEF7"),
    (40.0, 17.0, "B  Detection", "#FBEDE3"),
    (20.5, 17.5, "C  Explanation", "#E7F2E6"),
    (1.0, 17.5, "D  Real time", "#EFE8F5"),
]
for y0, h, lab, col in LANES:
    ax.add_patch(FancyBboxPatch((0.3, y0), 99.4, h, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec="none", zorder=0))
    ax.text(2.1, y0 + h / 2, lab, fontsize=6.6, fontweight="bold", va="center", ha="center", rotation=90, color="#222222")


def box(x, y, w, h, title, body="", badge=None, fc="white", ec="#4D4D4D"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=0.8, zorder=2))
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=6.1, fontweight="bold", zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 4.3, body, ha="center", va="top", fontsize=5.15, linespacing=1.3, zorder=3, color="#222222")
    if badge is not None:
        ax.add_patch(plt.Circle((x + 0.9, y + h + 0.1), 1.35, fc="#B2182B", ec="white", lw=0.6, zorder=4))
        ax.text(x + 0.9, y + h + 0.1, str(badge), ha="center", va="center", fontsize=5.8, color="white", fontweight="bold", zorder=5)
    return (x, y, w, h)


def arrow(p, q, rad=0.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=0.9, color="#333333",
                                 connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=1))

R_ = lambda b: (b[0] + b[2] + 0.25, b[1] + b[3] / 2)
L_ = lambda b: (b[0] - 0.25, b[1] + b[3] / 2)
T_ = lambda b, dx=0: (b[0] + b[2] / 2 + dx, b[1] + b[3] + 0.4)
B_ = lambda b, dx=0: (b[0] + b[2] / 2 + dx, b[1] - 0.4)
W, H = 16.3, 12.0
X = [5.2 + i * 19.0 for i in range(5)]
# ---- lane A (left to right)
a1 = box(X[0], 61.5, W, H, "Public corpora", "UNSW-NB15 (Argus/Bro)\n257,673 flows\nTON_IoT (Zeek)\n211,043 flows, SHA-256")
a2 = box(X[1], 61.5, W, H, "Leakage audit", "duplicates, test copies,\nhost overlap, depth-2\nshortcuts, corpus\nseparability", badge=1)
a3 = box(X[2], 61.5, W, H, "Split protocols", "official, de-duplicated,\nrandom, host-disjoint;\nsplit before any fit")
a4 = box(X[3], 61.5, W, H, "Semantic Bridge", "Argus/Bro <-> Zeek,\n16 features, confidence:\nexact / converted /\napproximate", badge=2)
a5 = box(X[4], 61.5, W, H, "Pre-processing", "fitted on train only:\nimpute, log1p,\nscale, one-hot")
for p, q in [(a1, a2), (a2, a3), (a3, a4), (a4, a5)]:
    arrow(R_(p), L_(q))
# ---- lane B
b1 = box(X[0], 42.2, W, H, "Baselines", "LR, RF, XGBoost,\nLightGBM, MLP,\nearlier CNN-LSTM")
b2 = box(X[1], 42.2, W, H, "Statistics", "10 seeds, McNemar,\nFriedman/Nemenyi,\nDeLong, host bootstrap")
b3 = box(X[2], 42.2, W, H, "AIR training", "attribution-invariance\npenalty between\ndomains (negative\nresult)", badge=7)
b4 = box(X[3], 42.2, W, H, "Cross-corpus", "train on one corpus,\ntest on the other,\nboth byte mappings")
b5 = box(X[4], 42.2, W, H, "GTT (tabular)", "no column-adjacency\nassumption; tabular\nconfiguration (T = 1);\n5 calibrated members", badge=3)
arrow(B_(a5), T_(b5))
arrow(B_(a4), T_(b4))
arrow(L_(b5), R_(b4))
arrow(R_(b1), L_(b2)); arrow(L_(b3), R_(b2))
# ---- lane C (right to left)
c1 = box(X[4], 22.7, W, H, "Explainers", "IG, DeepLIFT,\nKernel SHAP, LIME\n(+ random control)")
c2 = box(X[3], 22.7, W, H, "Faithfulness", "deletion / insertion;\nmean, marginal and\nkNN-conditional\nreplacement", badge=4)
c3 = box(X[2], 22.7, W, H, "FWC consensus", "weights = measured\nvalidation faithfulness;\nunfaithful -> ~0")
c4 = box(X[1], 22.7, W, H, "CDER test", "domain profiles,\nKendall tau,\npermutation p,\nsplit-half reference", badge=6)
c5 = box(X[0], 22.7, W, H, "Robustness", "stability, infidelity,\ncounterfactual validity,\n10 detector seeds")
ax.add_patch(plt.Circle((c3[0] + 0.9, c3[1] + c3[3] + 0.1), 1.35, fc="#B2182B", ec="white", lw=0.6, zorder=4))
ax.text(c3[0] + 0.9, c3[1] + c3[3] + 0.1, "5", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold", zorder=5)
arrow(B_(b5), T_(c1))
for p, q in [(c1, c2), (c2, c3), (c3, c4), (c4, c5)]:
    arrow(L_(p), R_(q))
# ---- lane D (right to left)
d1 = box(X[4], 3.2, W, H, "Alert stream", "Poisson replay;\nmicro-batches of\n<= 256 flows")
d2 = box(X[3], 3.2, W, H, "ERP + CER", "unreliability score s(x);\nfast if s(x) < lambda;\nE[fast & unreliable]\n<= alpha (marginal)", badge=8)
d3 = box(X[2], 3.2, W, H, "Fast | full tier", "fast: IG\nfull: IG + DeepLIFT +\nSHAP + LIME -> FWC")
d4 = box(X[1], 3.2, W, H, "Replay testbed", "latency p50/p95/p99,\nexplanation capacity\n(alerts per second)", badge=9)
d5 = box(X[0], 3.2, W, H, "Edge profile", "emulated: 1 CPU thread,\nFP32 vs dynamic INT8;\nno physical edge board")
for p, q in [(d1, d2), (d2, d3), (d3, d4), (d4, d5)]:
    arrow(L_(p), R_(q))
arrow(B_(c3), T_(d3), ls="--")
arrow(B_(c1), T_(d1), ls="--")

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig1_framework.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig1_framework.png", bbox_inches="tight", dpi=300)
print("ok")
