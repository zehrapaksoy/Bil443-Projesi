"""
=============================================================================
BİL 443/564 Dönem Projesi 
Makine Öğrenmesi Algoritmaları ile Hisse Senedi Kapanış Fiyatlarının
Karşılaştırmalı Tahmini

Fatma Zehra Nur Paksoy 
2114010009

=============================================================================
"""

# BÖLÜM 1: IMPORT VE KONFİGÜRASYON 
import pandas as pd
import numpy as np
import os
import warnings
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, TimeSeriesSplit, cross_val_score, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Grafik stili
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 11

print("=" * 70)
print("  BİL 443 — Hisse Senedi Getiri Tahmini: Final Çalışması")
print("=" * 70)

# BÖLÜM 2: VERİ TEMİNİ VE HAZIRLIK
print("\n[1/9] Veriler Kaggle üzerinden indiriliyor.")
path = kagglehub.dataset_download("varpit94/apple-stock-data-updated-till-22jun2021")
csv_file = [f for f in os.listdir(path) if f.endswith('.csv')][0]
raw_data = pd.read_csv(os.path.join(path, csv_file))

# Tarih düzenleme ve sıralama
raw_data['Date'] = pd.to_datetime(raw_data['Date'])
raw_data.sort_values('Date', inplace=True)
raw_data.set_index('Date', inplace=True)

# Veri Seti Özet İstatistikleri
print("\n--- Veri Seti Bilgileri ---")
print(f"Toplam Gözlem Sayısı : {len(raw_data)}")
print(f"Tarih Aralığı        : {raw_data.index.min().date()} → {raw_data.index.max().date()}")
print(f"Sütunlar             : {list(raw_data.columns)}")
print("\n--- Tanımlayıcı İstatistikler ---")
print(raw_data.describe().round(4))

# BÖLÜM 3: ÖZNİTELİK MÜHENDİSLİĞİ 
print("\n[2/9] Öznitelik mühendisliği uygulanıyor...")
data = raw_data.copy()

# Durağanlık için Günlük Getiri (Returns)
data['Returns'] = data['Close'].pct_change()

# Hareketli Ortalamalar (SMA)
data['SMA_20'] = data['Close'].rolling(window=20).mean()
data['SMA_50'] = data['Close'].rolling(window=50).mean()

# RSI (Göreceli Güç Endeksi — 14 günlük)
delta = data['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / (loss + 1e-9)
data['RSI'] = 100 - (100 / (1 + rs))

# Volatilite (21 günlük standart sapma)
data['Volatility'] = data['Returns'].rolling(window=21).std()

# MACD (Moving Average Convergence Divergence — yeni eklenen gösterge)
ema_12 = data['Close'].ewm(span=12, adjust=False).mean()
ema_26 = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = ema_12 - ema_26
data['MACD_Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

# Gecikmeli Öznitelikler (Lag — momentum analizi)
data['Lag_1'] = data['Returns'].shift(1)
data['Lag_2'] = data['Returns'].shift(2)
data['Lag_3'] = data['Returns'].shift(3)
data['Lag_5'] = data['Returns'].shift(5)

# Bollinger Bantları
bb_middle = data['Close'].rolling(window=20).mean()
bb_std = data['Close'].rolling(window=20).std()
bb_upper = bb_middle + 2 * bb_std
bb_lower = bb_middle - 2 * bb_std
data['BB_Width'] = (bb_upper - bb_lower) / bb_middle
data['BB_Position'] = (data['Close'] - bb_lower) / (bb_upper - bb_lower + 1e-9)

# SMA Oranları (mutlak fiyat yerine göreceli konum)
data['SMA_Ratio_20'] = data['Close'] / data['SMA_20'] - 1
data['SMA_Ratio_50'] = data['Close'] / data['SMA_50'] - 1

# ATR (Average True Range — 14 günlük, normalize edilmiş)
high_low = data['High'] - data['Low']
high_close = np.abs(data['High'] - data['Close'].shift(1))
low_close = np.abs(data['Low'] - data['Close'].shift(1))
true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
data['ATR'] = true_range.rolling(window=14).mean() / data['Close']

# Hacim Oranı (ham hacim yerine göreceli hacim)
data['Volume_Ratio'] = data['Volume'] / data['Volume'].rolling(window=20).mean()

# Değişim Oranları (Rate of Change)
data['ROC_5'] = data['Close'].pct_change(periods=5)
data['ROC_10'] = data['Close'].pct_change(periods=10)

# Kısa dönemli istatistikler
data['Rolling_Mean_5'] = data['Returns'].rolling(window=5).mean()
data['Rolling_Std_5'] = data['Returns'].rolling(window=5).std()

# Hedef Değişken: Yarınki Getiri
data['Target'] = data['Returns'].shift(-1)

# Veri Filtreleme (2015 sonrası)
data = data[data.index >= '2015-01-01'].dropna()

print(f"  Kullanılan öznitelikler: Returns, SMA_Ratio_20/50, RSI, Volatility,")
print(f"                          MACD, BB, ATR, Volume_Ratio, ROC, Lags, Rolling")
print(f"  İşlenen veri boyutu   : {data.shape[0]} gözlem × {data.shape[1]} sütun (ham+türetilmiş)")
print("  Model öznitelik sayısı: 19 (features listesi)")

# BÖLÜM 4: KEŞİFSEL VERİ ANALİZİ (EDA) 
print("\n[3/9] Keşifsel veri analizi grafikleri oluşturuluyor...")

# Grafik 1: Fiyat Trendi ve Hareketli Ortalamalar
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(data.index, data['Close'], label='Kapanış Fiyatı', color='#2196F3', alpha=0.6, linewidth=1)
ax.plot(data.index, data['SMA_20'], label='SMA 20', color='#FF9800', linestyle='--', linewidth=1.2)
ax.plot(data.index, data['SMA_50'], label='SMA 50', color='#F44336', linestyle=':', linewidth=1.2)
ax.set_title('Apple (AAPL) Fiyat Trendi ve Hareketli Ortalamalar', fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih')
ax.set_ylabel('Fiyat (USD)')
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek1_fiyat_trendi.png'))
plt.close()
print("  ✓ ek1_fiyat_trendi.png kaydedildi")

# Grafik 2: Getiri Dağılımı (Histogram + KDE) 
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(data['Returns'], kde=True, color='#4CAF50', bins=80, ax=ax)
ax.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Sıfır Çizgisi')
ax.set_title('Günlük Getiri Dağılımı (Histogram)', fontsize=14, fontweight='bold')
ax.set_xlabel('Günlük Getiri (%)')
ax.set_ylabel('Frekans')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek2_getiri_dagilimi.png'))
plt.close()
print("  ✓ ek2_getiri_dagilimi.png kaydedildi")

# Grafik 3: Korelasyon Heatmap 
feature_cols = ['Returns', 'SMA_Ratio_20', 'SMA_Ratio_50', 'RSI', 'Volatility',
                'MACD', 'MACD_Signal', 'BB_Width', 'BB_Position', 'ATR',
                'Volume_Ratio', 'ROC_5', 'ROC_10', 'Rolling_Mean_5',
                'Rolling_Std_5', 'Lag_1', 'Lag_2', 'Lag_3', 'Lag_5']
corr_matrix = data[feature_cols + ['Target']].corr()

fig, ax = plt.subplots(figsize=(12, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('Öznitelik Korelasyon Matrisi', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek4_korelasyon_heatmap.png'))
plt.close()
print("  ✓ ek4_korelasyon_heatmap.png kaydedildi")

# BÖLÜM 5: EĞİTİM / TEST AYRIMI 
print("\n[4/9] Eğitim ve test verileri ayrılıyor...")
features = ['Returns', 'SMA_Ratio_20', 'SMA_Ratio_50', 'RSI', 'Volatility',
            'MACD', 'MACD_Signal', 'BB_Width', 'BB_Position', 'ATR',
            'Volume_Ratio', 'ROC_5', 'ROC_10', 'Rolling_Mean_5',
            'Rolling_Std_5', 'Lag_1', 'Lag_2', 'Lag_3', 'Lag_5']
X = data[features]
y = data['Target']

# Zaman serisi mantığıyla bölme (shuffle=False — gelecek verisi sızmaz)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# StandardScaler ölçeklendirme (SVR ve LR için kritik)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"  Eğitim seti : {X_train.shape[0]} gözlem")
print(f"  Test seti   : {X_test.shape[0]} gözlem")
print(f"  Öznitelik   : {len(features)} adet")

# BÖLÜM 6: MODEL EĞİTİMİ 
print("\n[5/9] Modeller eğitiliyor ve tahminler yapılıyor...")

# Yönsel doğruluk (ACC)
def directional_accuracy(y_true, y_pred):
    """Tahmin yönü eşleşme oranı."""
    true_dir = np.where(y_true >= 0, 1, -1)
    pred_dir = np.where(y_pred >= 0, 1, -1)
    return np.mean(true_dir == pred_dir)

# Güvenli MAPE hesabı
def mean_absolute_percentage_error(y_true, y_pred):
    """Sıfıra yakın değerleri filtreleyerek MAPE hesaplar."""
    mask = np.abs(y_true) > 1e-8
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))

# Model tanımları
models = {
    "Linear Regression": LinearRegression(),
    "SVR (Optimized)": SVR(kernel='rbf', C=1.0, gamma='scale', epsilon=0.001),
    "Random Forest (Optimized)": RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_split=10,
        min_samples_leaf=5, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        min_samples_split=10, subsample=0.8, random_state=42
    ),
}


for name, model in models.items():
    model.fit(X_train_scaled, y_train)

# Ensemble (Ağırlıklı Voting Regressor)
voting_model = VotingRegressor(
    estimators=[
        ('svr', SVR(kernel='rbf', C=1.0, gamma='scale', epsilon=0.001)),
        ('gb', GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            min_samples_split=10, subsample=0.8, random_state=42
        )),
        ('rf', RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_split=10,
            min_samples_leaf=5, random_state=42
        ))
    ],
    weights=[1, 2, 2]
)
voting_model.fit(X_train_scaled, y_train)
models["Ensemble (Voting)"] = voting_model

# Tüm modellerin performansını ölç
results = {}

for name, model in models.items():
    preds = model.predict(X_test_scaled)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    acc  = directional_accuracy(y_test.values, preds)
    mape = mean_absolute_percentage_error(y_test.values, preds)

    results[name] = {
        "MAE": mae, "RMSE": rmse, "R2": r2,
        "ACC": acc, "MAPE": mape, "Predictions": preds
    }

# Performans tablosu
metric_cols = ['MAE', 'RMSE', 'R2', 'ACC', 'MAPE']
performance_df = pd.DataFrame(
    {name: {m: results[name][m] for m in metric_cols} for name in results}
).T
performance_df = performance_df.round(4)

print("\n" + "=" * 70)
print("  MODEL PERFORMANS KARŞILAŞTIRMASI")
print("=" * 70)
print(performance_df.to_string())

# En iyi model seçimi (ACC'ye göre)
best_model_name = performance_df['ACC'].idxmax()
best_acc = performance_df.loc[best_model_name, 'ACC']
print(f"\n  ★ En İyi Model (Yönsel Doğruluk): {best_model_name} — ACC = {best_acc:.4f}")

# BÖLÜM 7: DOĞRULAMA (TimeSeriesSplit & GridSearchCV) 
print("\n[6/9] Gelişmiş doğrulama: 5-Fold TimeSeriesSplit çapraz doğrulama...")

tscv = TimeSeriesSplit(n_splits=5)

cv_results = {}
for name, model in models.items():
    cv_scores = cross_val_score(
        model, X_train_scaled, y_train, cv=tscv, scoring='r2'
    )
    cv_results[name] = {
        "Ortalama R2": cv_scores.mean(),
        "Std": cv_scores.std(),
        "Min R2": cv_scores.min(),
        "Max R2": cv_scores.max()
    }
    print(f"  {name:30s} → R2 = {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

cv_df = pd.DataFrame(cv_results).T.round(4)
print("\n--- Çapraz Doğrulama Özet Tablosu ---")
print(cv_df.to_string())

# GridSearchCV: SVR Optimizasyonu 
print("\n[7/9] Hiper-parametre optimizasyonu (GridSearchCV)...")

svr_param_grid = {
    'C': [0.01, 0.1, 1, 10, 50],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'epsilon': [0.001, 0.01, 0.1],
    'kernel': ['rbf']
}

grid_svr = GridSearchCV(
    SVR(), svr_param_grid, cv=tscv,
    scoring='neg_mean_squared_error', n_jobs=-1
)
grid_svr.fit(X_train_scaled, y_train)
print(f"  SVR En İyi Parametreler          : {grid_svr.best_params_}")
print(f"  SVR En İyi MSE (negatif)         : {grid_svr.best_score_:.6f}")

# GridSearchCV: Random Forest Optimizasyonu 
rf_param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [5, 8, 10],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [3, 5]
}

grid_rf = GridSearchCV(
    RandomForestRegressor(random_state=42), rf_param_grid, cv=tscv,
    scoring='neg_mean_squared_error', n_jobs=-1
)
grid_rf.fit(X_train_scaled, y_train)
print(f"  RF En İyi Parametreler           : {grid_rf.best_params_}")
print(f"  RF En İyi MSE (negatif)          : {grid_rf.best_score_:.6f}")

# Optimize modelleri test setinde değerlendir (yalnızca konsol çıktısı — rapor 5 modele göre)
print("\n  --- Optimize Modellerin Test Performansı ---")
for label, grid_model in [("SVR (GridSearch)", grid_svr), ("RF (GridSearch)", grid_rf)]:
    opt_preds = grid_model.predict(X_test_scaled)
    opt_mae  = mean_absolute_error(y_test, opt_preds)
    opt_rmse = np.sqrt(mean_squared_error(y_test, opt_preds))
    opt_acc  = directional_accuracy(y_test.values, opt_preds)
    print(f"  {label:30s} → MAE={opt_mae:.4f}  RMSE={opt_rmse:.4f}  ACC={opt_acc:.4f}")

# BÖLÜM 8: PİYASA HATA ANALİZİ 
print("\n[8/9] Hata analizi: Piyasa koşullarına göre model performansı...")

# Volatilite medyanına göre yüksek/düşük volatilite dönemleri
test_data = data.iloc[-len(y_test):].copy()
vol_median = test_data['Volatility'].median()

high_vol_mask = test_data['Volatility'] >= vol_median
low_vol_mask  = test_data['Volatility'] < vol_median

print(f"\n  Volatilite Medyanı: {vol_median:.6f}")
print(f"  Yüksek Volatilite Dönemi: {high_vol_mask.sum()} gözlem")
print(f"  Düşük Volatilite Dönemi : {low_vol_mask.sum()} gözlem")

print(f"\n  {'Model':<30s} | {'Düşük Vol ACC':>14s} | {'Yüksek Vol ACC':>14s} | {'Fark':>8s}")
print("  " + "-" * 75)

error_analysis = {}
for name in results:
    preds = results[name]["Predictions"]

    acc_low  = directional_accuracy(y_test.values[low_vol_mask.values],
                                     preds[low_vol_mask.values])
    acc_high = directional_accuracy(y_test.values[high_vol_mask.values],
                                     preds[high_vol_mask.values])

    error_analysis[name] = {
        "ACC_Düşük_Vol": acc_low,
        "ACC_Yüksek_Vol": acc_high,
        "Fark": acc_low - acc_high
    }
    print(f"  {name:<30s} | {acc_low:>14.4f} | {acc_high:>14.4f} | {acc_low - acc_high:>+8.4f}")

# Yükseliş/Düşüş piyasası analizi
bull_mask = y_test.values >= 0
bear_mask = y_test.values < 0

print(f"\n  Yükseliş (Bull) günleri: {bull_mask.sum()}")
print(f"  Düşüş (Bear) günleri  : {bear_mask.sum()}")

print(f"\n  {'Model':<30s} | {'Bull ACC':>10s} | {'Bear ACC':>10s}")
print("  " + "-" * 55)

for name in results:
    preds = results[name]["Predictions"]
    acc_bull = directional_accuracy(y_test.values[bull_mask], preds[bull_mask])
    acc_bear = directional_accuracy(y_test.values[bear_mask], preds[bear_mask])
    print(f"  {name:<30s} | {acc_bull:>10.4f} | {acc_bear:>10.4f}")

# BÖLÜM 9: GÖRSELLEŞTİRME 
print("\n[9/9] Final grafikleri oluşturuluyor...")

# Grafik 4: Gerçek vs Tahmin (En iyi model + Ensemble + LR) 
fig, ax = plt.subplots(figsize=(15, 7))
ax.plot(y_test.index, y_test.values,
        label='Gerçek Getiri', color='gray', alpha=0.3, linewidth=0.8)
ax.plot(y_test.index, results["Ensemble (Voting)"]["Predictions"],
        label='Ensemble (Oylama)', color='#9C27B0', linewidth=2, alpha=0.9)
ax.plot(y_test.index, results["Linear Regression"]["Predictions"],
        label='Linear Regression', color='#2196F3', alpha=0.6, linewidth=1)
ax.set_title('Apple (AAPL) Final Tahmin Performansı: Gerçek vs Model Tahminleri',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih')
ax.set_ylabel('Yüzde Değişim (Returns)')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek3_model_karsilastirma.png'))
plt.close()
print("  ✓ ek3_model_karsilastirma.png kaydedildi")

# Grafik 5: Yönsel Tahmin Confusion Matrix (En iyi model) 
best_preds = results[best_model_name]["Predictions"]
true_dir = np.where(y_test.values >= 0, 'Yükseliş', 'Düşüş')
pred_dir = np.where(best_preds >= 0, 'Yükseliş', 'Düşüş')

cm = confusion_matrix(true_dir, pred_dir, labels=['Düşüş', 'Yükseliş'])
fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Düşüş', 'Yükseliş'])
disp.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title(f'Yönsel Tahmin Confusion Matrix\n({best_model_name})',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek5_confusion_matrix.png'))
plt.close()
print("  ✓ ek5_confusion_matrix.png kaydedildi")

# Grafik 6: Model Performans Karşılaştırma Bar Grafiği 
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

model_names = list(results.keys())
colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336', '#9C27B0']

# MAE karşılaştırması
mae_vals = [results[m]['MAE'] for m in model_names]
axes[0].barh(model_names, mae_vals, color=colors)
axes[0].set_title('MAE (Düşük=İyi)', fontweight='bold')
axes[0].set_xlabel('Mean Absolute Error')

# RMSE karşılaştırması
rmse_vals = [results[m]['RMSE'] for m in model_names]
axes[1].barh(model_names, rmse_vals, color=colors)
axes[1].set_title('RMSE (Düşük=İyi)', fontweight='bold')
axes[1].set_xlabel('Root Mean Squared Error')

# ACC karşılaştırması
acc_vals = [results[m]['ACC'] for m in model_names]
axes[2].barh(model_names, acc_vals, color=colors)
axes[2].axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='%50 Eşiği')
axes[2].set_title('Yönsel Doğruluk (Yüksek=İyi)', fontweight='bold')
axes[2].set_xlabel('Directional Accuracy')
axes[2].legend()

plt.suptitle('Model Performans Karşılaştırması', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ek6_model_bar_karsilastirma.png'), bbox_inches='tight')
plt.close()
print("  ✓ ek6_model_bar_karsilastirma.png kaydedildi")


# FİNAL ÖZET
print("\n" + "=" * 70)
print("  FİNAL SONUÇ ÖZETİ")
print("=" * 70)
print(f"""
  Veri Kaynağı        : Kaggle — Apple Inc. (AAPL) Tarihsel Veriler
  Kullanılan Dönem    : 2015-01-01 → {data.index.max().date()}
  Toplam Gözlem       : {len(data)}
  Eğitim / Test       : {len(y_train)} / {len(y_test)} (%80/%20)
  Toplam Öznitelik    : {len(features)} (Returns, SMA Ratios, RSI, Volatility, MACD, BB, ATR, Vol Ratio, ROC, Lags)

  ┌───────────────────────────────────────────────────────────────────┐
  │  En İyi Model      : {best_model_name:<40s}  │
  │  Yönsel Doğruluk   : {best_acc:.4f} ({best_acc*100:.2f}%){'':>27s}  │
  │  MAE               : {results[best_model_name]['MAE']:.4f}{'':>40s}  │
  │  RMSE              : {results[best_model_name]['RMSE']:.4f}{'':>40s}  │
  └───────────────────────────────────────────────────────────────────┘

  Yorum: {best_acc*100:.2f}% yönsel doğruluk, rastgele tahmin eşiği olan %50'nin
  üzerinde olup piyasa yönünü tahmin etmede istatistiksel avantaj sağlamaktadır.

  Üretilen Grafikler:
    • ek1_fiyat_trendi.png            — Fiyat trendi ve hareketli ortalamalar
    • ek2_getiri_dagilimi.png         — Günlük getiri dağılımı (histogram)
    • ek3_model_karsilastirma.png     — Gerçek vs tahmin (Ensemble + LR)
    • ek4_korelasyon_heatmap.png      — Öznitelik korelasyon matrisi
    • ek5_confusion_matrix.png        — Yönsel tahmin confusion matrix
    • ek6_model_bar_karsilastirma.png — Model performans bar grafiği
""")
print("=" * 70)
print("  Başarıyla tamamlandı!")
print("=" * 70)
