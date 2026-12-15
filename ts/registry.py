"""Tüm modellerin tek bir kayıt defteri: ad -> kategori, fonksiyon, ayarlanabilir parametreler."""
from __future__ import annotations

import time
from functools import partial

import numpy as np

from . import models_stat as S
from .models_ml import run_ml
from .models_dl import run_dl

STAT, ML, DL = "İstatistiksel", "Makine Öğrenmesi", "Derin Öğrenme"
CATEGORIES = [STAT, ML, DL]

# Parametre tanımı: (anahtar, etiket, tip, varsayılan, min, max, adım)
#   tip: "int" | "float" | "bool"
MODELS: dict[str, dict] = {
    # ---------------- İstatistiksel
    "Naive (Rastgele Yürüyüş)": {"cat": STAT, "fn": S.naive, "params": [],
                                 "desc": "ŷ(t) = y(t-1). Etkin piyasa hipotezine göre finansal serilerde yenmesi zor kıyas modeli."},
    "Drift": {"cat": STAT, "fn": S.drift, "params": [],
              "desc": "Rastgele yürüyüş + eğitim dönemindeki ortalama getiri kadar sürüklenme."},
    "Hareketli Ortalama (SMA)": {"cat": STAT, "fn": S.moving_average,
                                 "params": [("window", "Pencere (gün)", "int", 20, 2, 200, 1)],
                                 "desc": "Son N gözlemin aritmetik ortalaması."},
    "Üstel Düzleştirme (SES)": {"cat": STAT, "fn": partial(S.exp_smoothing, trend=False), "params": [],
                                "desc": "Basit üstel düzleştirme: geçmiş gözlemlere üstel azalan ağırlık."},
    "Holt (Trendli ÜD)": {"cat": STAT, "fn": S.exp_smoothing,
                          "params": [("trend", "Trend", "bool", True, None, None, None),
                                     ("damped", "Sönümlü trend", "bool", True, None, None, None)],
                          "desc": "Holt doğrusal trend yöntemi (isteğe bağlı sönümleme)."},
    "ARIMA": {"cat": STAT, "fn": S.arima,
              "params": [("p", "p (AR derecesi)", "int", 1, 0, 5, 1),
                         ("d", "d (fark derecesi)", "int", 1, 0, 2, 1),
                         ("q", "q (MA derecesi)", "int", 1, 0, 5, 1),
                         ("drift_term", "Sabit/drift terimi", "bool", False, None, None, None)],
              "desc": "Box-Jenkins ARIMA(p,d,q) — log fiyat üzerinde."},
    "Auto-ARIMA (AIC)": {"cat": STAT, "fn": S.auto_arima,
                         "params": [("max_p", "maks. p", "int", 3, 0, 5, 1),
                                    ("max_q", "maks. q", "int", 3, 0, 5, 1),
                                    ("d", "d", "int", 1, 0, 2, 1)],
                         "desc": "(p,q) ızgarasında AIC'yi en küçükleyen ARIMA modelini seçer."},
    "SARIMA": {"cat": STAT, "fn": S.sarima,
               "params": [("p", "p", "int", 1, 0, 3, 1), ("d", "d", "int", 1, 0, 2, 1), ("q", "q", "int", 1, 0, 3, 1),
                          ("P", "P (mevsimsel AR)", "int", 1, 0, 2, 1), ("D", "D", "int", 0, 0, 1, 1),
                          ("Q", "Q (mevsimsel MA)", "int", 1, 0, 2, 1), ("s", "s (mevsim periyodu)", "int", 7, 2, 52, 1)],
               "desc": "Mevsimsel ARIMA. Kripto için s=7 (haftalık), borsa için s=5."},
    "Theta": {"cat": STAT, "fn": S.theta, "params": [],
              "desc": "Theta yöntemi: SES + yarım eğimli doğrusal trend. M3 yarışması kazananı."},
}

_ML_COMMON = [("window", "Pencere / gecikme sayısı", "int", 20, 3, 120, 1)]
_ML = {
    "Lineer Regresyon (Ridge)": ("linear", [("alpha", "alpha (L2)", "float", 1.0, 0.0, 100.0, 0.1)],
                                 "Gecikmeli değerler üzerinde L2 düzenlemeli doğrusal regresyon (≈ AR(p))."),
    "K-En Yakın Komşu (KNN)": ("knn", [("k", "k (komşu sayısı)", "int", 15, 1, 100, 1)],
                               "Geçmişteki en benzer pencerelerin devamlarının ağırlıklı ortalaması."),
    "Destek Vektör Regresyonu (SVR)": ("svr", [("C", "C", "float", 1.0, 0.01, 100.0, 0.1),
                                              ("epsilon", "epsilon", "float", 0.1, 0.0, 1.0, 0.01)],
                                       "RBF çekirdekli destek vektör regresyonu."),
    "Rastgele Orman (Random Forest)": ("rf", [("n_estimators", "Ağaç sayısı", "int", 300, 10, 1000, 10),
                                              ("max_depth", "Maks. derinlik", "int", 8, 2, 30, 1)],
                                       "Bagging ile eğitilmiş karar ağaçları topluluğu."),
    "Gradient Boosting (HistGB)": ("gbr", [("n_estimators", "İterasyon", "int", 300, 10, 2000, 10),
                                           ("lr", "Öğrenme oranı", "float", 0.05, 0.001, 1.0, 0.005),
                                           ("max_depth", "Maks. derinlik", "int", 4, 2, 16, 1)],
                                   "Histogram tabanlı gradyan artırmalı ağaçlar (sklearn)."),
    "XGBoost": ("xgb", [("n_estimators", "Ağaç sayısı", "int", 400, 10, 2000, 10),
                        ("lr", "Öğrenme oranı", "float", 0.03, 0.001, 1.0, 0.005),
                        ("max_depth", "Maks. derinlik", "int", 4, 2, 16, 1)],
                "Düzenlemeli gradyan artırma (Chen & Guestrin, 2016)."),
}
for _name, (_key, _p, _d) in _ML.items():
    MODELS[_name] = {"cat": ML, "fn": partial(run_ml, _key), "params": _ML_COMMON + _p, "desc": _d}

_DL_COMMON = [("window", "Pencere uzunluğu", "int", 30, 5, 180, 1),
              ("epochs", "Maks. epoch", "int", 100, 5, 1000, 5),
              ("hidden", "Gizli birim sayısı", "int", 64, 8, 512, 8),
              ("lr", "Öğrenme oranı", "float", 0.001, 0.00001, 0.1, 0.0001),
              ("dropout", "Dropout", "float", 0.1, 0.0, 0.8, 0.05),
              ("patience", "Erken durdurma sabrı", "int", 15, 3, 100, 1)]
_LAYERS = [("layers", "Katman sayısı", "int", 2, 1, 6, 1)]
_DL = {
    "MLP (Çok Katmanlı Algılayıcı)": ("mlp", [], "İleri beslemeli tam bağlı sinir ağı."),
    "LSTM": ("lstm", _LAYERS, "Uzun Kısa-Süreli Bellek ağı (Hochreiter & Schmidhuber, 1997)."),
    "GRU": ("gru", _LAYERS, "Kapılı Tekrarlayan Birim (Cho vd., 2014) — LSTM'in sadeleştirilmiş hali."),
    "1D-CNN (Genişletilmiş Evrişim)": ("cnn", [], "Dilated 1B evrişim katmanları (TCN benzeri)."),
    "CNN-LSTM": ("cnnlstm", [], "Evrişimle yerel örüntü çıkarımı + LSTM ile zamansal modelleme."),
    "Transformer": ("transformer", _LAYERS, "Öz-dikkat (self-attention) tabanlı kodlayıcı (Vaswani vd., 2017)."),
}
for _name, (_key, _p, _d) in _DL.items():
    MODELS[_name] = {"cat": DL, "fn": partial(run_dl, _key), "params": _DL_COMMON + _p, "desc": _d}


def models_in(cat: str) -> list[str]:
    return [k for k, v in MODELS.items() if v["cat"] == cat]


def default_params(name: str) -> dict:
    return {p[0]: p[3] for p in MODELS[name]["params"]}


def run(name: str, y, n_test: int, horizon: int, params: dict | None = None,
        target: str = "return", seed: int = 42, progress=None) -> dict:
    spec = MODELS[name]
    kw = default_params(name)
    kw.update(params or {})
    if spec["cat"] in (ML, DL):
        kw.update(target=target, seed=seed)
    if spec["cat"] == DL and progress is not None:
        kw["progress"] = progress
    t0 = time.perf_counter()
    out = spec["fn"](np.asarray(y, float), n_test, horizon, **kw)
    out["time"] = time.perf_counter() - t0
    out["category"] = spec["cat"]
    out["params"] = {k: v for k, v in kw.items() if k != "progress"}
    out["test_pred"] = np.asarray(out["test_pred"], float)
    out["future_pred"] = np.asarray(out["future_pred"], float)
    assert len(out["test_pred"]) == n_test, f"{name}: test tahmin uzunluğu hatalı"
    return out
