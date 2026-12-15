## Yöntem

### 1. Veri
- **Kaynak:** Yahoo Finance (`yfinance` kütüphanesi). Erişilemezse Stooq, o da olmazsa `data/` klasöründeki son indirilen CSV kullanılır.
- **Varlıklar:** Altın (GC=F), Bitcoin (BTC-USD), Ethereum, Gümüş, Brent petrol, S&P 500, BIST 100, USD/TRY, EUR/USD. Kendi CSV dosyanızı da yükleyebilirsiniz.
- **Kullanılan değişken:** Günlük (veya haftalık/aylık yeniden örneklenmiş) **kapanış fiyatı** $P_t$.

### 2. Ön işleme
- Fiyat serileri durağan değildir (ADF testi birim kökü reddedemez). Bu yüzden:
  - **İstatistiksel modeller** $\log P_t$ üzerinde çalışır (ARIMA'da $d=1$ fark alınır).
  - **ML/DL modelleri** varsayılan olarak **log-getiri** $r_t = \log P_t - \log P_{t-1}$ üzerinde çalışır. Tahmin edilen getiri fiyata $\hat P_t = P_{t-1}\, e^{\hat r_t}$ ile çevrilir.
- **Kayan pencere:** ML/DL için son $w$ gözlem girdi, bir sonraki gözlem hedef olur: $X_t = (r_{t-w}, \dots, r_{t-1}) \rightarrow r_t$.
- **Ölçekleme:** z-skor, ortalama ve standart sapma **yalnızca eğitim kümesinden** hesaplanır.

### 3. Eğitim / test ayrımı ve değerlendirme
- Zaman sırası korunur: ilk $N - n_{test}$ gözlem eğitim, son $n_{test}$ gözlem test. Karıştırma (shuffle) yapılmaz.
- **Bir adım ileri (one-step-ahead) değerlendirme:** Test dönemindeki her $t$ günü için model yalnızca $t-1$'e kadar gerçekleşmiş verileri görerek $\hat P_t$ tahmini yapar. Model parametreleri test boyunca **sabittir** (yeniden eğitim yok); istatistiksel modellerde statsmodels `apply()` ile yeni gözlemler filtreye beslenir.
- **DL modellerinde** eğitim pencerelerinin son %15'i doğrulama kümesidir; doğrulama kaybı `patience` epoch boyunca iyileşmezse **erken durdurma** uygulanır ve en iyi ağırlıklar geri yüklenir.
- **Gelecek tahmini:** Serinin sonundan itibaren **yinelemeli (recursive)** çok adımlı tahmin.

### 4. Modeller

| Kategori | Model | Kısa açıklama |
|---|---|---|
| İstatistiksel | Naive | $\hat P_t = P_{t-1}$ — rastgele yürüyüş, temel kıyas |
| | Drift | Naive + ortalama getiri |
| | SMA | Son $k$ gözlemin ortalaması |
| | SES / Holt | Üstel düzleştirme; Holt trend (sönümlü) ekler |
| | ARIMA(p,d,q) | $\phi(B)(1-B)^d y_t = \theta(B)\varepsilon_t$ |
| | Auto-ARIMA | (p,q) ızgarasında en düşük AIC |
| | SARIMA | Mevsimsel bileşenli ARIMA |
| | Theta | SES + yarım eğimli doğrusal trend |
| Makine Öğrenmesi | Ridge | Gecikmeler üzerinde L2 düzenlemeli doğrusal regresyon (≈AR) |
| | KNN | En benzer geçmiş pencerelerin devamı |
| | SVR | RBF çekirdekli destek vektör regresyonu |
| | Random Forest | Karar ağaçları topluluğu (bagging) |
| | HistGB / XGBoost | Gradyan artırmalı ağaçlar (boosting) |
| Derin Öğrenme | MLP | Tam bağlı ileri beslemeli ağ |
| | LSTM / GRU | Kapılı tekrarlayan sinir ağları |
| | 1D-CNN | Genişletilmiş (dilated) evrişimler |
| | CNN-LSTM | Evrişim + LSTM hibrit |
| | Transformer | Konumsal kodlama + öz-dikkat kodlayıcı |
| Topluluk | Ensemble | Çalıştırılan tüm modellerin tahminlerinin ortalaması |

### 5. Doğruluk metrikleri
$e_t = P_t - \hat P_t$, test uzunluğu $n$:

- $\text{MAE} = \frac{1}{n}\sum |e_t|$, $\quad \text{RMSE} = \sqrt{\frac{1}{n}\sum e_t^2}$
- $\text{MAPE} = \frac{100}{n}\sum \left|\frac{e_t}{P_t}\right|$, $\quad \text{sMAPE} = \frac{100}{n}\sum \frac{2|e_t|}{|P_t| + |\hat P_t|}$
- $R^2 = 1 - \frac{\sum e_t^2}{\sum (P_t - \bar P)^2}$ (fiyat seviyesinde olduğu için naive model bile yüksek $R^2$ alır — yanıltıcı olabilir!)
- **Yön doğruluğu:** $\text{sign}(\hat P_t - P_{t-1}) = \text{sign}(P_t - P_{t-1})$ olan günlerin oranı. %50 yazı-tura seviyesidir; binom testi ile anlamlılığı sınanır.
- **Theil U** $= \text{RMSE}_{model} / \text{RMSE}_{naive}$ ve **MASE** $= \text{MAE}_{model} / \text{MAE}_{naive}$. **1'den küçükse model naive tahminden iyidir.**
- **Diebold-Mariano testi:** İki modelin kare hata farkı $d_t = e_{1,t}^2 - e_{2,t}^2$ için $H_0: E[d_t]=0$. Harvey-Leybourne-Newbold küçük örneklem düzeltmesi uygulanır.

### 6. Yorumlama notları
- **Etkin Piyasa Hipotezi:** Likit varlıklarda (altın, BTC) fiyatlar büyük ölçüde rastgele yürüyüş gibi davranır. Bu nedenle karmaşık modellerin Naive'i belirgin şekilde geçememesi **beklenen ve öğretici bir sonuçtur**; Theil U ≈ 1 ve yön doğruluğu ≈ %50 civarında çıkar.
- Getiriler ACF'de neredeyse ilişkisizdir, ancak **mutlak getiriler** güçlü otokorelasyon gösterir (oynaklık kümelenmesi) — yani *yön* değil *oynaklık* daha tahmin edilebilirdir.
- Ağaç tabanlı modeller "Log-fiyat seviyesi" hedefiyle eğitilirse, test dönemi fiyatları eğitimdekilerden yüksekse tahminler tavanda kalır (ekstrapolasyon yapamazlar). Bu farkı kenar çubuktan hedefi değiştirerek gözlemleyebilirsiniz.
- Sonuçların farklı test uzunluklarında ve farklı varlıklarda tutarlı olup olmadığını kontrol edin; tek bir test dönemi şansa bağlı olabilir.
