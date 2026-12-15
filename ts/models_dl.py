"""Derin öğrenme modelleri (PyTorch). GPU varsa otomatik kullanılır.

Eğitim: Adam + MSE, mini-batch. Eğitim pencerelerinin son %15'i doğrulama (validation)
kümesi olarak ayrılır; erken durdurma (early stopping) ile en iyi doğrulama kaybındaki
ağırlıklar geri yüklenir.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from .features import WindowedTarget

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ Mimariler
class MLP(nn.Module):
    def __init__(self, w, hidden=64, dropout=0.1, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(w, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):  # x: (B, w)
        return self.net(x).squeeze(-1)


class RNNModel(nn.Module):
    def __init__(self, w, hidden=64, layers=2, dropout=0.1, cell="lstm", **_):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(1, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(-1))
        return self.head(out[:, -1]).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, w, hidden=64, dropout=0.1, **_):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1))).squeeze(-1)


class CNNLSTM(nn.Module):
    def __init__(self, w, hidden=64, dropout=0.1, **_):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, hidden, kernel_size=3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)  # (B, w, hidden)
        out, _ = self.lstm(h)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerModel(nn.Module):
    def __init__(self, w, hidden=64, layers=2, dropout=0.1, heads=4, **_):
        super().__init__()
        self.inp = nn.Linear(1, hidden)
        self.pos = PositionalEncoding(hidden)
        enc = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=hidden * 2, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.pos(self.inp(x.unsqueeze(-1)))
        return self.head(self.enc(h)[:, -1]).squeeze(-1)


ARCHS = {
    "mlp": MLP,
    "lstm": lambda w, **k: RNNModel(w, cell="lstm", **k),
    "gru": lambda w, **k: RNNModel(w, cell="gru", **k),
    "cnn": CNN1D,
    "cnnlstm": CNNLSTM,
    "transformer": TransformerModel,
}


# ------------------------------------------------------------------ Eğitim
def _train(model, X, y, epochs, lr, batch, patience, progress=None):
    n_val = max(int(len(X) * 0.15), 1)
    Xtr, ytr = torch.tensor(X[:-n_val]), torch.tensor(y[:-n_val])
    Xva, yva = torch.tensor(X[-n_val:]).to(DEVICE), torch.tensor(y[-n_val:]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot = 0.0
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]
            xb, yb = Xtr[b].to(DEVICE), ytr[b].to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva), yva).item()
        hist["train"].append(tot / len(Xtr))
        hist["val"].append(vl)
        if progress:
            progress(ep + 1, epochs)
        if vl < best - 1e-6:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def run_dl(arch: str, y, n_test, horizon, window=30, target="return", seed=42,
           epochs=100, lr=1e-3, batch=64, patience=15, hidden=64, layers=2, dropout=0.1,
           progress=None, **_):
    torch.manual_seed(seed)
    np.random.seed(seed)
    wt = WindowedTarget(y, n_test, window, target)
    X, t = wt.train_xy()
    model = ARCHS[arch](window, hidden=hidden, layers=layers, dropout=dropout).to(DEVICE)
    hist = _train(model, X, t, epochs, lr, batch, patience, progress)

    model.eval()

    def predict(x):
        with torch.no_grad():
            return model(torch.tensor(np.asarray(x, np.float32)).to(DEVICE)).cpu().numpy()

    test = wt.to_price_test(predict(wt.test_x()))
    fut = wt.recursive_future(predict, horizon)
    n_params = sum(p.numel() for p in model.parameters())
    info = {"parametre sayısı": int(n_params), "eğitilen epoch": len(hist["train"]),
            "en iyi doğrulama kaybı": float(min(hist["val"])), "cihaz": str(DEVICE),
            "pencere": window, "hedef": target}
    return {"test_pred": test, "future_pred": fut, "info": info, "loss_history": hist}
