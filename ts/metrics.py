"""Tahmin doğruluğu metrikleri ve istatistiksel karşılaştırma testleri."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

METRIC_INFO = {
    "MAE": ("Ortalama Mutlak Hata", "düşük iyi"),
    "RMSE": ("Kök Ortalama Kare Hata", "düşük iyi"),
    "MAPE (%)": ("Ortalama Mutlak Yüzde Hata", "düşük iyi"),
    "sMAPE (%)": ("Simetrik MAPE", "düşük iyi"),
    "R²": ("Belirleme katsayısı (fiyat seviyesinde)", "yüksek iyi"),
    "Yön Doğruluğu (%)": ("Yükseliş/düşüş yönünü doğru bilme oranı", "yüksek iyi"),
    "Theil U": ("RMSE / Naive RMSE  (<1 ise naive modeli geçiyor)", "düşük iyi"),
    "MASE": ("MAE / Naive MAE", "düşük iyi"),
}
LOWER_IS_BETTER = {k: v[1] == "düşük iyi" for k, v in METRIC_INFO.items()}


def compute(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray) -> dict:
    """y_prev: her test noktası için bir önceki GERÇEK değer (naive tahmin)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    y_prev = np.asarray(y_prev, float)
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err / y_true)) * 100
    smape = np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred))) * 100
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    true_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    mask = true_dir != 0
    # Hiç yön tahmini yapmayan modeller (ör. Naive: tahmin = dünkü değer) için tanımsız
    if not mask.any() or np.all(pred_dir == 0):
        dir_acc = np.nan
    else:
        dir_acc = np.mean(true_dir[mask] == pred_dir[mask]) * 100

    naive_err = y_true - y_prev
    naive_rmse = np.sqrt(np.mean(naive_err ** 2))
    naive_mae = np.mean(np.abs(naive_err))
    theil = rmse / naive_rmse if naive_rmse > 0 else np.nan
    mase = mae / naive_mae if naive_mae > 0 else np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "R²": r2,
        "Yön Doğruluğu (%)": dir_acc,
        "Theil U": theil,
        "MASE": mase,
    }


def diebold_mariano(y_true, pred_a, pred_b, power: int = 2) -> tuple[float, float]:
    """Diebold-Mariano testi (h=1). H0: iki modelin tahmin doğruluğu eşit.

    Negatif istatistik -> A modelinin hatası daha küçük.
    Harvey-Leybourne-Newbold küçük örnek düzeltmesi uygulanır.
    """
    y_true = np.asarray(y_true, float)
    e1 = np.abs(y_true - np.asarray(pred_a, float)) ** power
    e2 = np.abs(y_true - np.asarray(pred_b, float)) ** power
    d = e1 - e2
    n = len(d)
    var = np.var(d, ddof=0)
    if var == 0 or n < 3:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / n)
    dm *= np.sqrt((n - 1) / n)  # HLN düzeltmesi (h=1)
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return float(dm), float(p)


def binomial_direction_test(dir_acc_pct: float, n: int) -> float:
    """Yön doğruluğunun %50'den (yazı-tura) anlamlı farklı olup olmadığı (p-değeri)."""
    if np.isnan(dir_acc_pct) or n == 0:
        return np.nan
    k = int(round(dir_acc_pct / 100 * n))
    return float(stats.binomtest(k, n, 0.5).pvalue)


def metrics_table(results: dict, y_true, y_prev) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        m = compute(y_true, r["test_pred"], y_prev)
        m["Model"] = name
        m["Kategori"] = r["category"]
        m["Süre (sn)"] = r.get("time", np.nan)
        rows.append(m)
    df = pd.DataFrame(rows).set_index("Model")
    cols = ["Kategori"] + list(METRIC_INFO.keys()) + ["Süre (sn)"]
    return df[cols]
