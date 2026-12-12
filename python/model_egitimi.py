from pathlib import Path
import runpy
import sys
from time import perf_counter

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ana_klasor = Path(__file__).resolve().parent
hazirlama_sonucu = runpy.run_path(
    str(ana_klasor / "ozellik_hazirlama.py")
)

egitim_verisi = hazirlama_sonucu["egitim_verisi"]
dogrulama_verisi = hazirlama_sonucu["dogrulama_verisi"]
ozellik_sutunlari = hazirlama_sonucu["ozellik_sutunlari"]
hedef_sutunu = hazirlama_sonucu["hedef_sutunu"]

if hedef_sutunu in ozellik_sutunlari:
    raise ValueError("Hedef sütunu özellikler arasında bulunamaz.")
if "family" not in ozellik_sutunlari:
    raise ValueError("family sütunu özellikler arasında bulunamadı.")

X_egitim = egitim_verisi[ozellik_sutunlari].copy()
y_egitim = egitim_verisi[hedef_sutunu]
X_dogrulama = dogrulama_verisi[ozellik_sutunlari].copy()
y_dogrulama = dogrulama_verisi[hedef_sutunu]

aile_kategorileri = sorted(X_egitim["family"].dropna().unique().tolist())
egitimin_disinda_kategoriler = (
    set(X_dogrulama["family"].dropna().unique()) - set(aile_kategorileri)
)
if egitimin_disinda_kategoriler:
    raise ValueError(
        "Doğrulama verisinde eğitimde bulunmayan family değerleri var: "
        f"{sorted(egitimin_disinda_kategoriler)}"
    )

aile_tipi = pd.CategoricalDtype(categories=aile_kategorileri)
X_egitim["family"] = X_egitim["family"].astype(aile_tipi)
X_dogrulama["family"] = X_dogrulama["family"].astype(aile_tipi)

if not X_egitim["family"].cat.categories.equals(
    X_dogrulama["family"].cat.categories
):
    raise ValueError("Eğitim ve doğrulama family kodlamaları eşleşmiyor.")
if X_egitim.isna().any().any() or X_dogrulama.isna().any().any():
    raise ValueError("Model özelliklerinde eksik değer bulundu.")

model = HistGradientBoostingRegressor(
    categorical_features=["family"],
    early_stopping=False,
    random_state=42
)

egitim_baslangici = perf_counter()
model.fit(X_egitim, y_egitim)
egitim_suresi = perf_counter() - egitim_baslangici

tahmin_baslangici = perf_counter()
tahminler = model.predict(X_dogrulama)
tahmin_suresi = perf_counter() - tahmin_baslangici

hatalar = (y_dogrulama.to_numpy() - tahminler)
mutlak_hatalar = abs(hatalar)
mae = mutlak_hatalar.mean()
gercek_satis_toplami = y_dogrulama.abs().sum()
if gercek_satis_toplami == 0:
    raise ValueError("WAPE hesaplanamıyor: gerçek satışların toplamı sıfır.")
wape = mutlak_hatalar.sum() / gercek_satis_toplami * 100

basit_mae = 87.38
basit_wape = 18.22

print("=" * 60)
print("HISTGRADIENTBOOSTINGREGRESSOR MODEL SONUÇLARI")
print("=" * 60)
print(f"Eğitim satırı: {len(X_egitim):,}")
print(f"Doğrulama satırı: {len(X_dogrulama):,}")
print(f"Doğrulama başlangıcı: {hazirlama_sonucu['dogrulama_baslangici'].date()}")
print(f"Özellikler: {', '.join(ozellik_sutunlari)}")
print(
    f"family kategorisi: {len(aile_kategorileri)} "
    "kategori; eğitim ve doğrulamada aynı kodlar kullanıldı"
)
print("Hedef sütunu özelliklere dahil edilmedi: sales")
print(f"Eğitim süresi: {egitim_suresi:.2f} saniye")
print(f"Tahmin süresi: {tahmin_suresi:.2f} saniye")

print("\nDoğrulama metrikleri")
print(f"MAE: {mae:,.2f} (basit tahmin: {basit_mae:,.2f})")
print(f"WAPE: %{wape:,.2f} (basit tahmin: %{basit_wape:,.2f})")
print(
    "MAE karşılaştırması: "
    f"{'daha düşük' if mae < basit_mae else 'daha yüksek veya eşit'}"
)
print(
    "WAPE karşılaştırması: "
    f"{'daha düşük' if wape < basit_wape else 'daha yüksek veya eşit'}"
)
