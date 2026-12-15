"""ML/DL modelleri için ortak hedef dönüşümü ve kayan pencere (sliding window) oluşturma.

Hedef modu:
  - "return": günlük log-getiri  r_t = log(P_t) - log(P_{t-1})   (durağan, önerilen)
  - "level" : log(fiyat) seviyesi (durağan değil; ağaç modelleri eğitim aralığı dışına çıkamaz)

Ölçekleme (z-score) yalnızca EĞİTİM bölümünün istatistikleriyle yapılır (veri sızıntısı yok).
"""
from __future__ import annotations

import numpy as np


class WindowedTarget:
    def __init__(self, prices, n_test: int, window: int, mode: str = "return"):
        self.p = np.asarray(prices, float)
        self.n = len(self.p)
        self.n_tr = self.n - n_test          # ilk test fiyat indeksi
        self.w = window
        self.mode = mode
        lp = np.log(self.p)
        if mode == "return":
            s = np.diff(lp)                  # s[k] <-> fiyat indeksi k+1
            self.off = 1
        else:
            s = lp
            self.off = 0
        tr = s[: self.n_tr - self.off]
        self.mu, self.sd = tr.mean(), tr.std() + 1e-12
        self.s = (s - self.mu) / self.sd

    # -- eğitim örnekleri: hedefi eğitim dönemine düşen tüm pencereler
    def train_xy(self):
        last = self.n_tr - self.off          # s içinde ilk test hedef indeksi
        idx = np.arange(self.w, last)
        X = np.stack([self.s[j - self.w:j] for j in idx])
        y = self.s[idx]
        return X.astype(np.float32), y.astype(np.float32)

    # -- test girdileri: her test fiyatı t için, t-1'e kadar bilinen gerçek veriler
    def test_x(self):
        idx = np.arange(self.n_tr - self.off, self.n - self.off)
        return np.stack([self.s[j - self.w:j] for j in idx]).astype(np.float32)

    def to_price_test(self, pred_scaled):
        v = np.asarray(pred_scaled, float) * self.sd + self.mu
        if self.mode == "return":
            return self.p[self.n_tr - 1:-1] * np.exp(v)
        return np.exp(v)

    # -- geleceğe yinelemeli (recursive) çok adımlı tahmin
    def recursive_future(self, predict_fn, horizon: int):
        hist = list(self.s[-self.w:])
        out = []
        for _ in range(horizon):
            x = np.asarray(hist[-self.w:], np.float32)[None, :]
            v = float(np.asarray(predict_fn(x)).ravel()[0])
            out.append(v)
            hist.append(v)
        v = np.array(out) * self.sd + self.mu
        if self.mode == "return":
            return self.p[-1] * np.exp(np.cumsum(v))
        return np.exp(v)
