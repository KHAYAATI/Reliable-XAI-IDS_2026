"""Deep models. Every model maps a window tensor (B, T, d) to one attack logit per window (B,).

* ``OriginalCNNLSTM`` / ``OriginalCNNGRU`` reproduce the manuscript backbone (convolution over the
  feature axis of each flow, then a recurrent layer over the T flows).
* Comparison set: MLP, TemporalCNN, LSTM, GRU, BiLSTM, TemporalTransformer.
* ``GTT`` (proposed): Gated Temporal-Tabular network. A residual tabular encoder reads the most recent
  flow, a GRU reads the whole window, a learned gate fuses the two, and an optional domain-adversarial
  head (gradient reversal) discourages corpus-specific representations. The encoder is invariant to the
  order of the input columns (no convolution over the feature axis), which removes the feature-order
  dependence measured in the original study.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class MLP(nn.Module):
    def __init__(self, d, T=1, hidden=(128, 64), dropout=0.2, **_):
        super().__init__()
        layers, inp = [], d * T
        for h in hidden:
            layers += [nn.Linear(inp, h), nn.ReLU(), nn.Dropout(dropout)]
            inp = h
        self.net = nn.Sequential(*layers, nn.Linear(inp, 1))

    def forward(self, x):
        return self.net(x.flatten(1)).squeeze(-1)


class _FlowConvEncoder(nn.Module):
    """Original manuscript encoder: 1-D convolutions over the feature axis of a single flow."""

    def __init__(self, channels=(64, 128, 256), kernel=3):
        super().__init__()
        layers, cin = [], 1
        for i, c in enumerate(channels):
            layers += [nn.Conv1d(cin, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c, eps=1e-3), nn.ReLU()]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool1d(2, 2))
            cin = c
        self.net = nn.Sequential(*layers)
        self.out_dim = channels[-1]

    def forward(self, x):  # x (B*T, d)
        return self.net(x.unsqueeze(1)).mean(-1)  # global average pooling


class OriginalCNNRNN(nn.Module):
    def __init__(self, d, T=10, channels=(64, 128, 256), kernel=3, hidden=128, layers=2, dropout=0.3, cell="lstm", **_):
        super().__init__()
        self.enc = _FlowConvEncoder(channels, kernel)
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(self.enc.out_dim, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        B, T, d = x.shape
        z = self.enc(x.reshape(B * T, d)).reshape(B, T, -1)
        h, _ = self.rnn(z)
        return self.head(h[:, -1]).squeeze(-1)


def OriginalCNNLSTM(d, T=10, **kw):
    return OriginalCNNRNN(d, T, cell="lstm", **kw)


def OriginalCNNGRU(d, T=10, **kw):
    return OriginalCNNRNN(d, T, cell="gru", **kw)


class TemporalCNN(nn.Module):
    """Convolution over the time axis (features as channels): permutation-invariant w.r.t. column order."""

    def __init__(self, d, T=8, channels=(32, 64), kernel=3, dropout=0.2, **_):
        super().__init__()
        layers, cin = [], d
        for c in channels:
            layers += [nn.Conv1d(cin, c, kernel, padding=kernel // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(dropout)]
            cin = c
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(cin, 1)

    def forward(self, x):
        return self.head(self.net(x.transpose(1, 2)).mean(-1)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, d, T=8, hidden=128, layers=2, dropout=0.2, cell="lstm", bidirectional=False, **_):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(d, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0, bidirectional=bidirectional)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).squeeze(-1)


class TemporalCNNRNN(nn.Module):
    """Generic CNN-LSTM / CNN-GRU with temporal convolution (comparison family)."""

    def __init__(self, d, T=8, channels=(64,), kernel=3, hidden=128, layers=1, dropout=0.2, cell="lstm", **_):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(d, channels[0], kernel, padding=kernel // 2), nn.BatchNorm1d(channels[0]), nn.ReLU())
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(channels[0], hidden, layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(z)
        return self.head(self.drop(h[:, -1])).squeeze(-1)


class TemporalTransformer(nn.Module):
    def __init__(self, d, T=8, d_model=64, nhead=4, layers=2, ff=128, dropout=0.1, **_):
        super().__init__()
        self.proj = nn.Linear(d, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max(T, 1), d_model))
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        z = self.proj(x) + self.pos[:, : x.shape[1]]
        return self.head(self.enc(z).mean(1)).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, h, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, h))

    def forward(self, x):
        return x + self.f(x)


class GTT(nn.Module):
    """Proposed Gated Temporal-Tabular network (see module docstring).

    Ablation switches: ``use_tabular``, ``use_temporal``, ``fusion`` in {gated, concat},
    ``domain_adversarial`` with ``n_domains`` > 1.
    """

    def __init__(self, d, T=8, tab_hidden=128, tab_blocks=2, rnn_hidden=128, dropout=0.2, fusion="gated",
                 use_tabular=True, use_temporal=True, domain_adversarial=False, n_domains=1, grl_lambda=0.3, **_):
        super().__init__()
        assert use_tabular or use_temporal
        self.use_tab, self.use_tmp, self.fusion = use_tabular, use_temporal and T > 1, fusion
        h = tab_hidden
        if self.use_tab:
            self.tab = nn.Sequential(nn.Linear(d, h), *[ResidualBlock(h, dropout) for _ in range(tab_blocks)], nn.LayerNorm(h))
        if self.use_tmp:
            self.inp = nn.Linear(d, h)
            self.gru = nn.GRU(h, rnn_hidden, 1, batch_first=True)
            self.tproj = nn.Linear(rnn_hidden, h)
        if self.use_tab and self.use_tmp:
            self.gate = nn.Sequential(nn.Linear(2 * h, h), nn.Sigmoid()) if fusion == "gated" else None
            self.cat = nn.Linear(2 * h, h) if fusion == "concat" else None
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(h, 64), nn.GELU(), nn.Linear(64, 1))
        self.dann = domain_adversarial and n_domains > 1
        if self.dann:
            self.lam = grl_lambda
            self.dom = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, n_domains))
        self.last_gate = None

    def embed(self, x):
        parts = []
        if self.use_tab:
            parts.append(self.tab(x[:, -1]))
        if self.use_tmp:
            hseq, _ = self.gru(torch.relu(self.inp(x)))
            parts.append(self.tproj(hseq[:, -1]))
        if len(parts) == 1:
            return parts[0]
        a, b = parts
        if self.fusion == "gated":
            g = self.gate(torch.cat([a, b], -1))
            self.last_gate = g.detach()
            return g * a + (1 - g) * b
        return torch.relu(self.cat(torch.cat([a, b], -1)))

    def forward(self, x, return_domain: bool = False):
        z = self.drop(self.embed(x))
        logit = self.head(z).squeeze(-1)
        if return_domain and self.dann:
            return logit, self.dom(GradReverse.apply(z, self.lam))
        return logit


REGISTRY = {
    "mlp": MLP,
    "cnn": TemporalCNN,
    "lstm": lambda d, T, **k: RNN(d, T, cell="lstm", **k),
    "gru": lambda d, T, **k: RNN(d, T, cell="gru", **k),
    "bilstm": lambda d, T, **k: RNN(d, T, cell="lstm", bidirectional=True, **k),
    "cnn_lstm_temporal": lambda d, T, **k: TemporalCNNRNN(d, T, cell="lstm", **k),
    "cnn_gru_temporal": lambda d, T, **k: TemporalCNNRNN(d, T, cell="gru", **k),
    "cnn_lstm": OriginalCNNLSTM,
    "cnn_gru": OriginalCNNGRU,
    "transformer": TemporalTransformer,
    "gtt": GTT,
}


def build(name: str, d: int, T: int, **kw) -> nn.Module:
    return REGISTRY[name](d, T, **kw)


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for n, b in model.named_buffers() if "num_batches_tracked" not in n)
    # Keras LSTM/GRU keep one bias vector per gate; PyTorch keeps two (bias_ih, bias_hh).
    bias_hh = sum(p.numel() for n, p in model.named_parameters() if "bias_hh" in n)
    return {"trainable": trainable, "non_trainable_buffers": buffers, "total": trainable + buffers,
            "trainable_keras_equivalent": trainable - bias_hh}
