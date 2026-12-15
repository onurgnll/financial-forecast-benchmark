"""Veri katmanı: finansal zaman serilerini internetten indirir ve yerelde önbellekler.

Birincil kaynak Yahoo Finance (yfinance). İndirme başarısız olursa Stooq denenir,
o da başarısız olursa data/ klasöründeki son önbellek dosyası kullanılır.
"""
from __future__ import annotations

import io
import os
from datetime import date

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Varlık adı -> (Yahoo sembolü, Stooq sembolü, açıklama)
ASSETS: dict[str, dict] = {
    "Altın (XAU/USD - Gold Futures)": {"yf": "GC=F", "stooq": "xauusd", "unit": "USD/ons"},
    "Bitcoin (BTC/USD)": {"yf": "BTC-USD", "stooq": "btcusd", "unit": "USD"},
    "Ethereum (ETH/USD)": {"yf": "ETH-USD", "stooq": "ethusd", "unit": "USD"},
    "Gümüş (XAG/USD - Silver Futures)": {"yf": "SI=F", "stooq": "xagusd", "unit": "USD/ons"},
    "Brent Petrol": {"yf": "BZ=F", "stooq": None, "unit": "USD/varil"},
    "S&P 500 Endeksi": {"yf": "^GSPC", "stooq": "^spx", "unit": "puan"},
    "BIST 100 Endeksi": {"yf": "XU100.IS", "stooq": None, "unit": "puan"},
    "USD/TRY Kuru": {"yf": "TRY=X", "stooq": "usdtry", "unit": "TRY"},
    "EUR/USD Kuru": {"yf": "EURUSD=X", "stooq": "eurusd", "unit": "USD"},
}


def _cache_path(symbol: str) -> str:
    safe = "".join(c if c.isalnum() else "_" for c in symbol)
    return os.path.join(DATA_DIR, f"{safe}.csv")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "Date"
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    return df


def _from_yahoo(symbol: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(start=start, auto_adjust=True, interval="1d")
    if df is None or df.empty:
        raise RuntimeError("Yahoo Finance boş veri döndürdü")
    return _clean(df)


def _from_stooq(symbol: str) -> pd.DataFrame:
    import urllib.request

    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    with urllib.request.urlopen(url, timeout=20) as r:
        text = r.read().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(text))
    if "Date" not in df.columns or "Close" not in df.columns:
        raise RuntimeError("Stooq beklenen formatta veri döndürmedi")
    df = df.rename(columns=str.title).set_index("Date")
    return _clean(df)


def download(asset: str, start: str = "2015-01-01", force: bool = False) -> tuple[pd.DataFrame, str]:
    """Varlık verisini indirir. (DataFrame, kaynak açıklaması) döndürür."""
    os.makedirs(DATA_DIR, exist_ok=True)
    info = ASSETS[asset]
    cache = _cache_path(info["yf"])

    # Aynı gün içinde indirilmiş önbellek varsa onu kullan
    if not force and os.path.exists(cache):
        mtime = date.fromtimestamp(os.path.getmtime(cache))
        if mtime == date.today():
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
            return df[df.index >= pd.Timestamp(start)], f"Yerel önbellek ({os.path.basename(cache)}, bugün indirildi)"

    errors = []
    try:
        df = _from_yahoo(info["yf"], "2010-01-01")
        df.to_csv(cache)
        return df[df.index >= pd.Timestamp(start)], f"Yahoo Finance ({info['yf']})"
    except Exception as e:  # noqa: BLE001
        errors.append(f"Yahoo: {e}")

    if info.get("stooq"):
        try:
            df = _from_stooq(info["stooq"])
            df.to_csv(cache)
            return df[df.index >= pd.Timestamp(start)], f"Stooq ({info['stooq']})"
        except Exception as e:  # noqa: BLE001
            errors.append(f"Stooq: {e}")

    if os.path.exists(cache):
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df[df.index >= pd.Timestamp(start)], "Yerel önbellek (internetten indirilemedi: " + "; ".join(errors) + ")"

    raise RuntimeError("Veri indirilemedi. " + " | ".join(errors))


def from_upload(file, date_col: str | None = None, value_col: str | None = None) -> pd.DataFrame:
    """Kullanıcının yüklediği CSV dosyasını Close sütunlu DataFrame'e çevirir."""
    df = pd.read_csv(file)
    date_col = date_col or df.columns[0]
    value_col = value_col or ("Close" if "Close" in df.columns else df.columns[-1])
    out = pd.DataFrame({"Close": pd.to_numeric(df[value_col], errors="coerce").values},
                       index=pd.to_datetime(df[date_col], errors="coerce"))
    out = out[out.index.notna()]
    return _clean(out)


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Günlük veriyi haftalık ('W') veya aylık ('ME') frekansa çevirir."""
    if rule == "D":
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    agg = {k: v for k, v in agg.items() if k in df.columns}
    return df.resample(rule).agg(agg).dropna(subset=["Close"])


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()
