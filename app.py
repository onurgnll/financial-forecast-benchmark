"""Zaman Serisi Tahmin Laboratuvarı — Örüntü Tanıma dersi uygulaması.

Çalıştırma:  streamlit run app.py
"""
from __future__ import annotations

import json
import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ts import data as D
from ts.metrics import METRIC_INFO, LOWER_IS_BETTER, binomial_direction_test, diebold_mariano, metrics_table
from ts.registry import CATEGORIES, DL, ML, MODELS, STAT, default_params, models_in, run

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Zaman Serisi Tahmin Laboratuvarı", page_icon="📈", layout="wide")

# ------------------------------------------------------------------ Renkler (sabit sıra, kategoriye bağlı)
CAT_COLOR = {STAT: "#257de0", ML: "#f47230", DL: "#00b894", "Topluluk": "#6a4ce2"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL = "#191919"
MUTED = "#8a8a8a"
TEMPLATE = "plotly_white"


def style(fig, h=420, legend=True):
    fig.update_layout(template=TEMPLATE, height=h, margin=dict(l=10, r=10, t=40, b=10),
                      hovermode="x unified", showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      font=dict(size=13))
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


# ------------------------------------------------------------------ Veri
@st.cache_data(show_spinner="Veri internetten indiriliyor...", ttl=3600)
def load_asset(asset: str, start: str, force_token: int):
    return D.download(asset, start, force=force_token > 0)


st.sidebar.title("📈 Tahmin Laboratuvarı")
st.sidebar.caption("Örüntü Tanıma — Zaman Serisi Algoritmaları")

src_mode = st.sidebar.radio("Veri kaynağı", ["İnternetten indir", "CSV yükle"], horizontal=True)
if "force" not in st.session_state:
    st.session_state.force = 0

if src_mode == "İnternetten indir":
    asset = st.sidebar.selectbox("Varlık", list(D.ASSETS.keys()), index=0)
    start = st.sidebar.date_input("Başlangıç tarihi", value=date(2018, 1, 1),
                                  min_value=date(2010, 1, 1), max_value=date.today())
    if st.sidebar.button("🔄 Veriyi yeniden indir", width="stretch"):
        st.session_state.force += 1
    try:
        raw, source = load_asset(asset, str(start), st.session_state.force)
    except Exception as e:  # noqa: BLE001
        st.error(f"Veri indirilemedi: {e}")
        st.stop()
    unit = D.ASSETS[asset]["unit"]
else:
    up = st.sidebar.file_uploader("CSV dosyası (tarih + değer sütunu)", type=["csv"])
    if up is None:
        st.info("Soldan bir CSV dosyası yükleyin. İlk sütun tarih, 'Close' (yoksa son sütun) değer olarak alınır.")
        st.stop()
    raw = D.from_upload(up)
    asset, source, unit = up.name, "Kullanıcı CSV dosyası", ""

freq_label = st.sidebar.selectbox("Frekans", ["Günlük", "Haftalık", "Aylık"])
rule = {"Günlük": "D", "Haftalık": "W", "Aylık": "ME"}[freq_label]
df = D.resample(raw, rule)
close = df["Close"]

st.sidebar.divider()
st.sidebar.subheader("Deney ayarları")
max_test = max(10, len(df) // 3)
n_test = st.sidebar.slider("Test seti uzunluğu (gözlem)", 10, max_test, min(90 if rule == "D" else 26, max_test),
                           help="Serinin son N gözlemi test için ayrılır. Modeller yalnızca öncesiyle eğitilir.")
horizon = st.sidebar.slider("Gelecek tahmin ufku (adım)", 1, 120, 30 if rule == "D" else 12)
target_label = st.sidebar.radio("ML/DL hedef değişkeni", ["Log-getiri (durağan, önerilen)", "Log-fiyat seviyesi"],
                                help="Ağaç tabanlı modeller eğitimde görmedikleri fiyat seviyelerini tahmin edemez; "
                                     "getiri üzerinde çalışmak bu sorunu çözer.")
target = "return" if target_label.startswith("Log-getiri") else "level"
seed = st.sidebar.number_input("Rastgele tohum (seed)", 0, 10_000, 42)

st.sidebar.divider()
st.sidebar.caption(f"Kaynak: {source}")

y = close.values.astype(float)
dates = close.index
train_end = dates[-n_test - 1]
signature = (asset, str(dates[0]), str(dates[-1]), rule, n_test, horizon, target, int(seed))
if st.session_state.get("signature") != signature:
    st.session_state.signature = signature
    st.session_state.results = {}

results: dict = st.session_state.results


def future_dates(idx: pd.DatetimeIndex, h: int) -> pd.DatetimeIndex:
    if rule == "W":
        f = "W"
    elif rule == "ME":
        f = "ME"
    else:
        f = "D" if (idx[-200:].dayofweek >= 5).any() else "B"
    return pd.date_range(idx[-1], periods=h + 1, freq=f)[1:]


# ------------------------------------------------------------------ Başlık
st.title(f"{asset}")
st.caption(f"{freq_label} kapanış fiyatları · {dates[0]:%d.%m.%Y} – {dates[-1]:%d.%m.%Y} · "
           f"Eğitim: {len(y) - n_test} gözlem · Test: {n_test} gözlem ({dates[-n_test]:%d.%m.%Y} sonrası)")

tab_data, tab_run, tab_cmp, tab_fut, tab_doc = st.tabs(
    ["📊 Veri Keşfi", "⚙️ Modelleri Çalıştır", "🏆 Karşılaştırma", "🔮 Gelecek Tahmini", "📚 Yöntem"])

# ================================================================== 1) VERİ KEŞFİ
with tab_data:
    ret = D.log_returns(close)
    ann = {"D": 365 if (dates[-200:].dayofweek >= 5).any() else 252, "W": 52, "ME": 12}[rule]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Son fiyat", f"{y[-1]:,.2f} {unit}", f"{(y[-1] / y[-2] - 1) * 100:+.2f}%")
    c2.metric("Gözlem sayısı", f"{len(y):,}")
    c3.metric("Dönem getirisi", f"{(y[-1] / y[0] - 1) * 100:+,.1f}%")
    c4.metric("Yıllık volatilite", f"{ret.std() * np.sqrt(ann) * 100:.1f}%")
    c5.metric("Maks. düşüş (drawdown)", f"{((close / close.cummax()) - 1).min() * 100:.1f}%")

    log_scale = st.toggle("Logaritmik eksen", value=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[:-n_test], y=y[:-n_test], name="Eğitim", line=dict(color=ACTUAL, width=1.5)))
    fig.add_trace(go.Scatter(x=dates[-n_test - 1:], y=y[-n_test - 1:], name="Test",
                             line=dict(color=SERIES[1], width=1.5)))
    fig.add_vrect(x0=dates[-n_test], x1=dates[-1], fillcolor="#f47230", opacity=0.06, line_width=0)
    fig.update_layout(title="Fiyat serisi ve eğitim/test ayrımı")
    if log_scale:
        fig.update_yaxes(type="log")
    st.plotly_chart(style(fig, 430), width="stretch")

    a, b = st.columns(2)
    with a:
        from scipy import stats as sps
        xs = np.linspace(ret.min(), ret.max(), 200)
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=ret, nbinsx=120, histnorm="probability density", name="Log-getiri",
                                   marker=dict(color=SERIES[0], line=dict(color="white", width=1))))
        fig.add_trace(go.Scatter(x=xs, y=sps.norm.pdf(xs, ret.mean(), ret.std()), name="Normal dağılım",
                                 line=dict(color=ACTUAL, width=2, dash="dot")))
        fig.update_layout(title=f"Getiri dağılımı · çarpıklık {ret.skew():.2f} · basıklık {ret.kurt():.2f}",
                          hovermode="closest")
        st.plotly_chart(style(fig, 360), width="stretch")
    with b:
        win = {"D": 30, "W": 8, "ME": 6}[rule]
        vol = ret.rolling(win).std() * np.sqrt(ann) * 100
        fig = go.Figure(go.Scatter(x=vol.index, y=vol, name="Volatilite", line=dict(color=SERIES[0], width=1.5)))
        fig.update_layout(title=f"{win} dönemlik kayan yıllık volatilite (%) — oynaklık kümelenmesi")
        st.plotly_chart(style(fig, 360, legend=False), width="stretch")

    st.subheader("Durağanlık testleri")
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = []
    for nm, s in [("Fiyat", close), ("Log-fiyat", np.log(close)), ("Log-getiri", ret)]:
        s = pd.Series(s).dropna()
        adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
        try:
            k_stat, k_p, *_ = kpss(s, regression="c", nlags="auto")
        except Exception:  # noqa: BLE001
            k_stat, k_p = np.nan, np.nan
        rows.append({"Seri": nm, "ADF istatistiği": adf_stat, "ADF p-değeri": adf_p,
                     "KPSS istatistiği": k_stat, "KPSS p-değeri": k_p,
                     "Sonuç": "Durağan ✅" if (adf_p < 0.05 and k_p > 0.05) else
                     ("Durağan değil ❌" if (adf_p >= 0.05 and k_p <= 0.05) else "Belirsiz ⚠️")})
    st.dataframe(pd.DataFrame(rows).set_index("Seri").style.format(precision=4), width="stretch")
    st.caption("ADF: H0 = birim kök var (durağan değil). KPSS: H0 = durağan. "
               "KPSS p-değerleri [0.01, 0.10] aralığına kırpılır.")

    st.subheader("Otokorelasyon (ACF) ve kısmi otokorelasyon (PACF)")
    from statsmodels.tsa.stattools import acf, pacf

    acf_on = st.radio("Seri", ["Log-getiri", "Mutlak log-getiri (volatilite)", "Log-fiyat"], horizontal=True)
    s = {"Log-getiri": ret, "Mutlak log-getiri (volatilite)": ret.abs(), "Log-fiyat": np.log(close)}[acf_on]
    nl = 40
    ci = 1.96 / np.sqrt(len(s))
    a, b = st.columns(2)
    for col, fn, ttl in [(a, acf, "ACF"), (b, pacf, "PACF")]:
        vals = fn(s, nlags=nl)[1:]
        lags = np.arange(1, nl + 1)
        fig = go.Figure(go.Bar(x=lags, y=vals, marker_color=SERIES[0], name=ttl, width=0.5))
        fig.add_hrect(y0=-ci, y1=ci, fillcolor="#8a8a8a", opacity=0.12, line_width=0)
        fig.update_layout(title=f"{ttl} — gri bant %95 güven aralığı", hovermode="closest")
        col.plotly_chart(style(fig, 320, legend=False), width="stretch")

    st.subheader("STL ayrıştırması (trend + mevsimsellik + kalıntı)")
    from statsmodels.tsa.seasonal import STL

    default_period = {"D": 7, "W": 52, "ME": 12}[rule]
    period = st.number_input("Mevsim periyodu", 2, 365, default_period)
    stl_s = np.log(close).iloc[-min(len(close), 1500):]
    stl = STL(stl_s.values, period=int(period), robust=True).fit()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=["Log-fiyat", "Trend", "Mevsimsel", "Kalıntı"])
    for i, (comp, c) in enumerate([(stl_s.values, ACTUAL), (stl.trend, SERIES[0]),
                                   (stl.seasonal, SERIES[1]), (stl.resid, MUTED)], start=1):
        fig.add_trace(go.Scatter(x=stl_s.index, y=comp, line=dict(color=c, width=1.2)), row=i, col=1)
    st.plotly_chart(style(fig, 650, legend=False), width="stretch")

    with st.expander("Ham veri tablosu"):
        st.dataframe(df, width="stretch")
        st.download_button("CSV indir", df.to_csv().encode("utf-8"), file_name="veri.csv")

# ================================================================== 2) MODELLERİ ÇALIŞTIR
with tab_run:
    st.markdown("Kategorilerden modelleri seçin, gerekirse hiperparametrelerini ayarlayın ve **Çalıştır**'a basın. "
                "Her model test dönemindeki her gün için **bir adım ileri** tahmin üretir; geçmiş sonuçlar "
                "karşılaştırma sekmesinde birikir.")
    presets = st.columns([1, 1, 1, 4])
    if presets[0].button("Hızlı set"):
        st.session_state.sel = {STAT: ["Naive (Rastgele Yürüyüş)", "ARIMA", "Holt (Trendli ÜD)"],
                                ML: ["Lineer Regresyon (Ridge)", "XGBoost"], DL: ["LSTM", "GRU"]}
    if presets[1].button("Tümünü seç"):
        st.session_state.sel = {c: models_in(c) for c in CATEGORIES}
    if presets[2].button("Temizle"):
        st.session_state.sel = {c: [] for c in CATEGORIES}
    if "sel" not in st.session_state:
        st.session_state.sel = {STAT: ["Naive (Rastgele Yürüyüş)", "ARIMA", "Holt (Trendli ÜD)"],
                                ML: ["Lineer Regresyon (Ridge)", "XGBoost"], DL: ["LSTM", "GRU"]}

    cols = st.columns(3)
    chosen: list[str] = []
    for col, cat in zip(cols, CATEGORIES):
        with col:
            st.markdown(f"#### <span style='color:{CAT_COLOR[cat]}'>●</span> {cat}", unsafe_allow_html=True)
            sel = st.multiselect(cat, models_in(cat), default=st.session_state.sel.get(cat, []),
                                 label_visibility="collapsed", key=f"ms_{cat}_{hash(tuple(st.session_state.sel.get(cat, [])))}")
            chosen += sel

    params: dict[str, dict] = {}
    if chosen:
        st.markdown("##### Hiperparametreler")
        pcols = st.columns(3)
        for i, name in enumerate(chosen):
            spec = MODELS[name]
            with pcols[CATEGORIES.index(spec["cat"])].expander(name, expanded=False):
                st.caption(spec["desc"])
                p = {}
                for key, label, typ, dflt, lo, hi, step in spec["params"]:
                    wkey = f"p_{name}_{key}"
                    if typ == "bool":
                        p[key] = st.checkbox(label, value=dflt, key=wkey)
                    elif typ == "int":
                        p[key] = int(st.number_input(label, int(lo), int(hi), int(dflt), int(step), key=wkey))
                    else:
                        p[key] = float(st.number_input(label, float(lo), float(hi), float(dflt), float(step),
                                                       key=wkey, format="%.5f" if dflt < 0.01 else "%.3f"))
                if not spec["params"]:
                    st.write("Ayarlanabilir parametre yok.")
                params[name] = p

    go_btn = st.button(f"▶ Çalıştır ({len(chosen)} model)", type="primary", disabled=not chosen)
    if go_btn:
        bar = st.progress(0.0, text="Başlıyor...")
        log = st.empty()
        msgs = []
        for i, name in enumerate(chosen):
            base = i / len(chosen)

            def prog(ep, total, _b=base, _n=name):
                bar.progress(min(_b + (ep / total) / len(chosen), 1.0), text=f"{_n} — epoch {ep}/{total}")

            bar.progress(base, text=f"{name} eğitiliyor...")
            try:
                r = run(name, y, n_test, horizon, params.get(name), target=target, seed=int(seed), progress=prog)
                results[name] = r
                msgs.append(f"✅ **{name}** — {r['time']:.1f} sn")
            except Exception as e:  # noqa: BLE001
                msgs.append(f"❌ **{name}** — hata: {e}")
            log.markdown("  \n".join(msgs))
        bar.progress(1.0, text="Tamamlandı. Sonuçlar için 🏆 Karşılaştırma sekmesine geçin.")

    if results:
        st.success(f"Hafızada {len(results)} modelin sonucu var: " + ", ".join(results.keys()))
        if st.button("Tüm sonuçları sil"):
            st.session_state.results = {}
            st.rerun()

# ================================================================== 3) KARŞILAŞTIRMA
y_test = y[-n_test:]
y_prev = y[-n_test - 1:-1]
test_dates = dates[-n_test:]

with tab_cmp:
    if not results:
        st.info("Henüz çalıştırılmış model yok. ⚙️ Modelleri Çalıştır sekmesinden başlayın.")
    else:
        res = dict(results)
        if len(res) >= 2 and st.toggle("Ensemble (tüm modellerin ortalaması) ekle", value=True):
            res["Ensemble (Ortalama)"] = {
                "category": "Topluluk",
                "test_pred": np.mean([r["test_pred"] for r in results.values()], axis=0),
                "future_pred": np.mean([r["future_pred"] for r in results.values()], axis=0),
                "time": sum(r["time"] for r in results.values()), "info": {}, "params": {}}
        mt = metrics_table(res, y_test, y_prev)

        primary = st.selectbox("Sıralama metriği", list(METRIC_INFO.keys()), index=1,
                               format_func=lambda k: f"{k} — {METRIC_INFO[k][0]} ({METRIC_INFO[k][1]})")
        asc = LOWER_IS_BETTER[primary]
        mt = mt.sort_values(primary, ascending=asc)
        best = mt.index[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"En iyi model ({primary})", best)
        k2.metric("RMSE", f"{mt.loc[best, 'RMSE']:,.2f}")
        k3.metric("MAPE", f"{mt.loc[best, 'MAPE (%)']:.3f}%")
        _da = mt.loc[best, "Yön Doğruluğu (%)"]
        k4.metric("Yön doğruluğu", "—" if pd.isna(_da) else f"{_da:.1f}%")

        def hl(col):
            if col.name not in LOWER_IS_BETTER:
                return [""] * len(col)
            tgt = col.min() if LOWER_IS_BETTER[col.name] else col.max()
            return ["font-weight:700; background-color:#e6f0fc" if v == tgt else "" for v in col]

        st.dataframe(mt.style.apply(hl).format(precision=4, subset=mt.columns[1:]), width="stretch")
        st.caption("Theil U ve MASE < 1 ise model, 'yarın = bugün' diyen Naive modelden daha iyidir. "
                   "Kalın hücreler her metrikte en iyi değeri gösterir.")
        st.download_button("Metrik tablosunu CSV indir", mt.to_csv().encode("utf-8"), file_name="metrikler.csv")

        # --- Metrik çubuk grafiği
        a, b = st.columns([3, 2])
        with a:
            plot_m = st.selectbox("Grafikte gösterilecek metrik", list(METRIC_INFO.keys()), index=6)
            d = mt.sort_values(plot_m, ascending=LOWER_IS_BETTER[plot_m])
            fig = go.Figure()
            for cat in d["Kategori"].unique():
                sub = d[d["Kategori"] == cat]
                fig.add_trace(go.Bar(y=sub.index, x=sub[plot_m], orientation="h", name=cat,
                                     marker=dict(color=CAT_COLOR.get(cat, MUTED), cornerradius=4),
                                     hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            if plot_m in ("Theil U", "MASE"):
                fig.add_vline(x=1, line=dict(color=ACTUAL, dash="dot", width=1),
                              annotation_text="Naive", annotation_position="top")
            if plot_m == "Yön Doğruluğu (%)":
                fig.add_vline(x=50, line=dict(color=ACTUAL, dash="dot", width=1),
                              annotation_text="Yazı-tura", annotation_position="top")
            fig.update_yaxes(categoryorder="array", categoryarray=list(d.index[::-1]))
            fig.update_layout(title=f"{plot_m} — {METRIC_INFO[plot_m][1]}", hovermode="closest", bargap=0.25)
            st.plotly_chart(style(fig, max(320, 34 * len(d) + 80)), width="stretch")
        with b:
            st.markdown("**Kategori bazında en iyi model**")
            cb = mt.reset_index().sort_values(primary, ascending=asc).groupby("Kategori").first()
            st.dataframe(cb[["Model", primary, "Yön Doğruluğu (%)"]].style.format(precision=4),
                         width="stretch")

            st.markdown("**Diebold-Mariano testi (Naive'e karşı)**")
            st.caption("H0: modelin tahmin doğruluğu Naive ile aynı. DM < 0 ve p < 0.05 → model anlamlı biçimde daha iyi.")
            naive_pred = y_prev
            dm_rows = []
            for nm, r in res.items():
                if nm.startswith("Naive"):
                    continue
                dm, p = diebold_mariano(y_test, r["test_pred"], naive_pred)
                bp = binomial_direction_test(mt.loc[nm, "Yön Doğruluğu (%)"], n_test)
                dm_rows.append({"Model": nm, "DM": dm, "p (DM)": p,
                                "Sonuç": "Daha iyi ✅" if (p < 0.05 and dm < 0) else
                                ("Daha kötü ❌" if (p < 0.05 and dm > 0) else "Fark yok"),
                                "Yön p (binom, %50'ye karşı)": bp})
            if dm_rows:
                st.dataframe(pd.DataFrame(dm_rows).set_index("Model").style.format(precision=4),
                             width="stretch")

        # --- Tahmin vs gerçek
        st.subheader("Test dönemi: gerçek değer ve tahminler")
        show = st.multiselect("Grafikte gösterilecek modeller (en fazla 8)", list(res.keys()),
                              default=list(mt.index[:min(4, len(mt))]), max_selections=8)
        hist_n = st.slider("Grafikte test öncesi gösterilecek geçmiş", 0, 500, min(120, len(y) - n_test))
        fig = go.Figure()
        hs = max(0, len(y) - n_test - hist_n)
        fig.add_trace(go.Scatter(x=dates[hs:], y=y[hs:], name="Gerçek", line=dict(color=ACTUAL, width=2)))
        for i, nm in enumerate(show):
            fig.add_trace(go.Scatter(x=test_dates, y=res[nm]["test_pred"], name=nm,
                                     line=dict(color=SERIES[i % 8], width=2)))
        fig.add_vline(x=test_dates[0], line=dict(color=MUTED, dash="dot", width=1))
        st.plotly_chart(style(fig, 480), width="stretch")

        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            for i, nm in enumerate(show):
                fig.add_trace(go.Scatter(x=test_dates, y=y_test - res[nm]["test_pred"], name=nm,
                                         line=dict(color=SERIES[i % 8], width=1.5)))
            fig.add_hline(y=0, line=dict(color=ACTUAL, width=1))
            fig.update_layout(title="Kalıntılar (gerçek − tahmin)")
            st.plotly_chart(style(fig, 380), width="stretch")
        with b:
            fig = go.Figure()
            for i, nm in enumerate(show):
                fig.add_trace(go.Box(y=np.abs(y_test - res[nm]["test_pred"]) / y_test * 100, name=nm,
                                     marker_color=SERIES[i % 8], boxmean=True))
            fig.update_layout(title="Mutlak yüzde hata dağılımı (%)", hovermode="closest")
            st.plotly_chart(style(fig, 380, legend=False), width="stretch")

        # --- Gerçek vs tahmin saçılım
        if show:
            pick = st.selectbox("Saçılım grafiği ve detaylar için model", show)
            r = res[pick]
            a, b = st.columns(2)
            with a:
                tr = np.diff(np.log(np.r_[y_prev[0], y_test]))
                pr = np.log(r["test_pred"] / y_prev)
                fig = go.Figure(go.Scatter(x=tr * 100, y=pr * 100, mode="markers",
                                           marker=dict(color=CAT_COLOR.get(r["category"], MUTED), size=8,
                                                       line=dict(color="white", width=1)),
                                           hovertemplate="gerçek %{x:.2f}% · tahmin %{y:.2f}%<extra></extra>"))
                fig.add_hline(y=0, line=dict(color=MUTED, width=1))
                fig.add_vline(x=0, line=dict(color=MUTED, width=1))
                fig.update_layout(title=f"{pick}: gerçek vs tahmin edilen getiri (%)", hovermode="closest",
                                  xaxis_title="Gerçek getiri (%)", yaxis_title="Tahmin edilen getiri (%)")
                st.plotly_chart(style(fig, 400, legend=False), width="stretch")
                st.caption("Sağ üst ve sol alt çeyrekler doğru yön tahminidir.")
            with b:
                if "loss_history" in r:
                    h = r["loss_history"]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(y=h["train"], name="Eğitim kaybı", line=dict(color=SERIES[0], width=2)))
                    fig.add_trace(go.Scatter(y=h["val"], name="Doğrulama kaybı", line=dict(color=SERIES[1], width=2)))
                    fig.update_layout(title="Öğrenme eğrisi (MSE, ölçeklenmiş)", xaxis_title="Epoch")
                    st.plotly_chart(style(fig, 400), width="stretch")
                elif "öznitelik önemi" in r.get("info", {}):
                    fi = pd.Series(r["info"]["öznitelik önemi"]).sort_values()
                    fig = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h",
                                           marker=dict(color=CAT_COLOR[ML], cornerradius=4)))
                    fig.update_layout(title="Öznitelik (gecikme) önemi", hovermode="closest")
                    st.plotly_chart(style(fig, max(400, 18 * len(fi)), legend=False), width="stretch")
            with st.expander(f"{pick} — model detayları ve parametreler", expanded=True):
                st.json(json.loads(json.dumps({"parametreler": r.get("params", {}), **r.get("info", {})},
                                              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))

        pred_df = pd.DataFrame({"Gerçek": y_test, **{k: v["test_pred"] for k, v in res.items()}}, index=test_dates)
        st.download_button("Tüm test tahminlerini CSV indir", pred_df.to_csv().encode("utf-8"),
                           file_name="test_tahminleri.csv")

# ================================================================== 4) GELECEK
with tab_fut:
    if not results:
        st.info("Önce model çalıştırın.")
    else:
        st.warning("Gelecek tahminleri **yinelemeli** (recursive) üretilir: her adımın tahmini bir sonraki adımın "
                   "girdisi olur. Ufuk uzadıkça belirsizlik hızla artar; yatırım tavsiyesi değildir.", icon="⚠️")
        fd = future_dates(dates, horizon)
        sel = st.multiselect("Modeller (en fazla 8)", list(results.keys()),
                             default=list(results.keys())[:min(4, len(results))], max_selections=8, key="fut_sel")
        hist_n = st.slider("Gösterilecek geçmiş", 30, 1000, 180, key="fut_hist")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates[-hist_n:], y=y[-hist_n:], name="Gerçek", line=dict(color=ACTUAL, width=2)))
        for i, nm in enumerate(sel):
            fp = results[nm]["future_pred"]
            fig.add_trace(go.Scatter(x=[dates[-1], *fd], y=[y[-1], *fp], name=nm,
                                     line=dict(color=SERIES[i % 8], width=2, dash="dash")))
        # Naive (rastgele yürüyüş) için tarihsel volatiliteden %95 belirsizlik konisi
        sig = np.log(close).diff().iloc[-250:].std()
        steps = np.arange(1, horizon + 1)
        fig.add_trace(go.Scatter(x=[*fd, *fd[::-1]],
                                 y=[*(y[-1] * np.exp(1.96 * sig * np.sqrt(steps))),
                                    *(y[-1] * np.exp(-1.96 * sig * np.sqrt(steps)))[::-1]],
                                 fill="toself", fillcolor="rgba(138,138,138,0.15)", line=dict(width=0),
                                 name="%95 rastgele yürüyüş konisi", hoverinfo="skip"))
        fig.add_vline(x=dates[-1], line=dict(color=MUTED, dash="dot", width=1))
        st.plotly_chart(style(fig, 520), width="stretch")
        tbl = pd.DataFrame({nm: results[nm]["future_pred"] for nm in sel}, index=fd)
        tbl.index.name = "Tarih"
        st.dataframe(tbl.style.format("{:,.2f}"), width="stretch")
        st.download_button("Gelecek tahminlerini CSV indir", tbl.to_csv().encode("utf-8"), file_name="gelecek.csv")

# ================================================================== 5) YÖNTEM
with tab_doc:
    import os
    st.markdown(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "YONTEM.md"), encoding="utf-8").read())
