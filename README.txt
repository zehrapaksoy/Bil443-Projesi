# BİL 443/564 — Hisse Senedi Kapanış Fiyatlarının Makine Öğrenmesi ile Tahmini

**Fatma Zehra Nur Paksoy — 2114010009**

Makine öğrenmesi algoritmaları kullanılarak Apple Inc. (AAPL) hisse senedinin günlük getiri yönünün karşılaştırmalı olarak tahmin edildiği dönem projesi.

---

## Proje Özeti

Bu çalışmada Kaggle üzerindeki Apple hisse senedi tarihsel verisi kullanılarak beş farklı makine öğrenmesi modeli eğitilmiş ve karşılaştırılmıştır. Modeller yalnızca fiyat tahmini değil, **yönsel doğruluk (ACC)** metriği üzerinden değerlendirilmiştir; yani "yarın fiyat yükselir mi, düşer mi?" sorusu yanıtlanmaya çalışılmıştır.

---

## Kullanılan Algoritmalar

| Model | Açıklama |
|---|---|
| Linear Regression | Temel regresyon modeli |
| SVR (Optimized) | RBF çekirdekli Destek Vektör Regresyonu |
| Random Forest (Optimized) | 300 ağaçlı rassal orman |
| Gradient Boosting | 200 tur artırmalı ağaç regresyonu |
| Ensemble (Voting) | SVR + GB + RF ağırlıklı oylama ensemblesi |

---

## Öznitelik Mühendisliği

Fiyat ve hacim verisinden türetilen 19 öznitelik:

- **Hareketli Ortalamalar:** SMA_Ratio_20, SMA_Ratio_50
- **Momentum:** RSI, MACD, MACD_Signal
- **Volatilite:** Volatility (21g), ATR (14g, normalize), BB_Width, BB_Position
- **Hacim:** Volume_Ratio (20g hareketli ortalamaya göre)
- **Değişim Oranları:** ROC_5, ROC_10
- **Gecikme Öznitelikleri:** Lag_1, Lag_2, Lag_3, Lag_5
- **Kısa Dönem İstatistik:** Rolling_Mean_5, Rolling_Std_5
- **Hedef Değişken:** Bir sonraki günün getirisi (`Returns.shift(-1)`)

---

## Değerlendirme Metrikleri

- **MAE** — Ortalama Mutlak Hata
- **RMSE** — Kök Ortalama Kare Hata
- **R²** — Determinasyon Katsayısı
- **ACC** — Yönsel Doğruluk (birincil metrik)
- **MAPE** — Ortalama Mutlak Yüzde Hata

Doğrulama yöntemi olarak **5-Fold TimeSeriesSplit çapraz doğrulama** ve **GridSearchCV** ile hiper-parametre optimizasyonu uygulanmıştır.

---

## Kurulum ve Çalıştırma

### Gereksinimler

```bash
pip install pandas numpy scikit-learn matplotlib seaborn kagglehub
```

### Çalıştırma

```bash
python main_final.py
```

> Kaggle API kimlik bilgileri (`~/.kaggle/kaggle.json`) gereklidir. Veri seti ilk çalıştırmada otomatik indirilir.

---

## Üretilen Çıktılar

| Dosya | İçerik |
|---|---|
| `ek1_fiyat_trendi.png` | Kapanış fiyatı ve SMA 20/50 trendi |
| `ek2_getiri_dagilimi.png` | Günlük getiri dağılımı (histogram + KDE) |
| `ek3_model_karsilastirma.png` | Gerçek getiri vs. Ensemble ve LR tahminleri |
| `ek4_korelasyon_heatmap.png` | Öznitelik korelasyon matrisi |
| `ek5_confusion_matrix.png` | En iyi modelin yönsel tahmin confusion matrix'i |
| `ek6_model_bar_karsilastirma.png` | MAE / RMSE / ACC bar grafikleri (5 model karşılaştırması) |

---

## Veri Seti

- **Kaynak:** [Kaggle — Apple Stock Data (Updated till 22 Jun 2021)](https://www.kaggle.com/datasets/varpit94/apple-stock-data-updated-till-22jun2021)
- **Kullanılan Dönem:** 2015-01-01 ve sonrası
- **Bölme:** %80 eğitim / %20 test (zaman sırası korunarak, `shuffle=False`)

---

## Proje Yapısı

```
yap443/
├── main_final.py                     # Ana kod dosyası
├── README.txt                        # Bu dosya
├── ek1_fiyat_trendi.png
├── ek2_getiri_dagilimi.png
├── ek3_model_karsilastirma.png
├── ek4_korelasyon_heatmap.png
├── ek5_confusion_matrix.png
└── ek6_model_bar_karsilastirma.png
```
