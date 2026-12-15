# Zaman Serisi Tahmin Laboratuvarı

Örüntü Tanıma dersi — zaman serisi algoritmaları ödevi. Altın, Bitcoin ve diğer finansal varlıkların fiyatlarını
**istatistiksel**, **makine öğrenmesi** ve **derin öğrenme** modelleriyle tahmin eden, sonuçları bir web arayüzünde
karşılaştıran uygulama.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

Windows'ta `calistir.bat` dosyasına çift tıklamak da yeterli. Tarayıcıda http://localhost:8501 açılır.

## Özellikler

- **Veri:** Yahoo Finance'ten otomatik indirme (Altın, Bitcoin, Ethereum, Gümüş, Brent, S&P 500, BIST 100, USD/TRY, EUR/USD) veya kendi CSV dosyanız. Günlük/haftalık/aylık frekans.
- **Veri keşfi:** fiyat grafiği, getiri dağılımı, kayan volatilite, ADF/KPSS durağanlık testleri, ACF/PACF, STL ayrıştırması.
- **21 model:**
  - İstatistiksel: Naive, Drift, SMA, SES, Holt, ARIMA, Auto-ARIMA, SARIMA, Theta
  - Makine öğrenmesi: Ridge, KNN, SVR, Random Forest, HistGradientBoosting, XGBoost
  - Derin öğrenme (PyTorch, GPU destekli): MLP, LSTM, GRU, 1D-CNN, CNN-LSTM, Transformer
  - Ensemble (ortalama)
- **Karşılaştırma:** MAE, RMSE, MAPE, sMAPE, R², yön doğruluğu, Theil U, MASE; Diebold-Mariano testi; tahmin/kalıntı/hata grafikleri; DL öğrenme eğrileri; öznitelik önemleri; CSV dışa aktarma.
- **Gelecek tahmini:** seçilen modellerle N adım ileri tahmin + rastgele yürüyüş belirsizlik konisi.

Yöntemin ayrıntılı açıklaması uygulamadaki **📚 Yöntem** sekmesinde ve [YONTEM.md](YONTEM.md) dosyasındadır.

## Dosya yapısı

```
app.py              Streamlit web arayüzü
ts/data.py          Veri indirme / önbellekleme / CSV yükleme
ts/features.py      ML/DL için hedef dönüşümü ve kayan pencere
ts/models_stat.py   İstatistiksel modeller (statsmodels)
ts/models_ml.py     Makine öğrenmesi modelleri (scikit-learn, XGBoost)
ts/models_dl.py     Derin öğrenme modelleri (PyTorch)
ts/registry.py      Model kayıt defteri ve hiperparametre tanımları
ts/metrics.py       Doğruluk metrikleri ve istatistiksel testler
data/               İndirilen veri önbelleği (CSV)
```
