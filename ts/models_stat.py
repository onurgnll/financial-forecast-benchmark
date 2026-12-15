"""İstatistiksel zaman serisi modelleri.

Tüm modeller log(fiyat) üzerinde çalışır, tahminler fiyata geri çevrilir.
Değerlendirme: test dönemindeki her gün için "bir adım ileri" (one-step-ahead) tahmin.
Model parametreleri yalnızca eğitim verisiyle kestirilir; test dönemi boyunca
parametreler sabit tutulur, sadece gerçekleşen gözlemler modele "beslenir"
(statsmodels `apply` ile — veri sızıntısı yoktur).

Her fonksiyonun imzası: f(y, n_test, horizon, **params) -> dict
    y        : fiyat dizisi (np.ndarray, tamamı)
    n_test   : sondaki test gözlem sayısı
    horizon  : test sonrası (geleceğe) kaç adım tahmin
    dönüş    : {"test_pred": ..., "future_pred": ..., "info": {...}}
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def _split(y, n_test):
    ly = np.log(np.asarray(y, float))
    return ly, ly[:-n_test], len(ly) - n_test


# ---------------------------------------------------------------- Basit modeller
def naive(y, n_test, horizon, **_):
    """Rastgele yürüyüş: yarın = bugün. Finansal serilerde güçlü bir kıyas (baseline) modelidir."""
    y = np.asarray(y, float)
    n_tr = len(y) - n_test
    return {"test_pred": y[n_tr - 1:-1], "future_pred": np.repeat(y[-1], horizon), "info": {}}


def drift(y, n_test, horizon, **_):
    """Sürüklenmeli rastgele yürüyüş: yarın = bugün × exp(eğitimdeki ortalama log-getiri)."""
    ly, ly_tr, n_tr = _split(y, n_test)
    mu = np.mean(np.diff(ly_tr))
    test = np.exp(ly[n_tr - 1:-1] + mu)
    fut = np.exp(ly[-1] + mu * np.arange(1, horizon + 1))
    return {"test_pred": test, "future_pred": fut, "info": {"ortalama günlük log-getiri": mu}}


def moving_average(y, n_test, horizon, window=20, **_):
    """Basit hareketli ortalama: yarın = son `window` günün ortalaması."""
    y = np.asarray(y, float)
    n_tr = len(y) - n_test
    test = np.array([y[t - window:t].mean() for t in range(n_tr, len(y))])
    hist = list(y[-window:])
    fut = []
    for _ in range(horizon):
        v = np.mean(hist[-window:])
        fut.append(v)
        hist.append(v)
    return {"test_pred": test, "future_pred": np.array(fut), "info": {"pencere": window}}


# ---------------------------------------------------------------- Durum-uzay modelleri
def _statespace_one_step(model_cls, ly, ly_tr, n_tr, horizon, fit_kwargs=None, **model_kwargs):
    mod = model_cls(ly_tr, **model_kwargs)
    res = mod.fit(disp=False, **(fit_kwargs or {}))
    res_full = res.apply(ly)
    pred = res_full.get_prediction(start=n_tr).predicted_mean
    fut = res_full.forecast(horizon)
    info = {"AIC": float(res.aic), "BIC": float(res.bic)}
    try:
        info["parametreler"] = {k: round(float(v), 5) for k, v in zip(res.model.param_names, res.params)}
    except Exception:  # noqa: BLE001
        pass
    return np.exp(np.asarray(pred)), np.exp(np.asarray(fut)), info, res


def exp_smoothing(y, n_test, horizon, trend=False, damped=False, **_):
    """Üstel düzleştirme (SES) / Holt doğrusal trend (trend=True) / sönümlü trend."""
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing

    ly, ly_tr, n_tr = _split(y, n_test)
    test, fut, info, _ = _statespace_one_step(
        ExponentialSmoothing, ly, ly_tr, n_tr, horizon,
        trend=trend, damped_trend=damped and trend,
    )
    return {"test_pred": test, "future_pred": fut, "info": info}


def arima(y, n_test, horizon, p=1, d=1, q=1, drift_term=False, **_):
    """ARIMA(p,d,q) — log fiyat üzerinde."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ly, ly_tr, n_tr = _split(y, n_test)
    trend = "c" if (drift_term and d >= 1) else ("c" if d == 0 else "n")
    test, fut, info, _ = _statespace_one_step(
        SARIMAX, ly, ly_tr, n_tr, horizon, order=(p, d, q), trend=trend
    )
    info["order"] = (p, d, q)
    return {"test_pred": test, "future_pred": fut, "info": info}


def auto_arima(y, n_test, horizon, max_p=3, max_q=3, d=1, **_):
    """Eğitim verisinde AIC'yi en küçükleyen (p,d,q) derecelerini ızgara araması ile seçer."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ly, ly_tr, n_tr = _split(y, n_test)
    best, grid = None, []
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        try:
            res = SARIMAX(ly_tr, order=(p, d, q), trend="n").fit(disp=False)
            grid.append({"p": p, "d": d, "q": q, "AIC": float(res.aic)})
            if best is None or res.aic < best[1]:
                best = ((p, d, q), res.aic)
        except Exception:  # noqa: BLE001
            continue
    order = best[0]
    test, fut, info, _ = _statespace_one_step(SARIMAX, ly, ly_tr, n_tr, horizon, order=order, trend="n")
    info["seçilen order"] = order
    info["AIC ızgarası"] = sorted(grid, key=lambda g: g["AIC"])[:8]
    return {"test_pred": test, "future_pred": fut, "info": info}


def sarima(y, n_test, horizon, p=1, d=1, q=1, P=1, D=0, Q=1, s=7, **_):
    """Mevsimsel ARIMA — SARIMA(p,d,q)(P,D,Q)s."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    ly, ly_tr, n_tr = _split(y, n_test)
    test, fut, info, _ = _statespace_one_step(
        SARIMAX, ly, ly_tr, n_tr, horizon,
        fit_kwargs={"maxiter": 200},
        order=(p, d, q), seasonal_order=(P, D, Q, s), trend="n",
    )
    info["order"] = (p, d, q, P, D, Q, s)
    return {"test_pred": test, "future_pred": fut, "info": info}


def theta(y, n_test, horizon, **_):
    """Theta yöntemi (Assimakopoulos & Nikolopoulos, 2000). M3 yarışmasının kazananı.

    Theta modeli `apply` desteklemediği için her test adımında genişleyen pencereyle yeniden kurulur.
    """
    from statsmodels.tsa.forecasting.theta import ThetaModel

    ly, ly_tr, n_tr = _split(y, n_test)
    preds = []
    for t in range(n_tr, len(ly)):
        res = ThetaModel(ly[:t], period=1, deseasonalize=False).fit()
        preds.append(float(np.asarray(res.forecast(1))[0]))
    res_full = ThetaModel(ly, period=1, deseasonalize=False).fit()
    fut = np.asarray(res_full.forecast(horizon))
    return {"test_pred": np.exp(np.array(preds)), "future_pred": np.exp(fut),
            "info": {"parametreler": {k: float(v) for k, v in res_full.params.items()}}}
