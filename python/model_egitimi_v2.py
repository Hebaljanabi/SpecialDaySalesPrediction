from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import gc
import runpy
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ana_klasor = Path(__file__).resolve().parent

with redirect_stdout(StringIO()):
    temel_sonuc = runpy.run_path(
        str(ana_klasor / "ozellik_hazirlama.py")
    )

temel_ozellikler = temel_sonuc["ozellik_sutunlari"].copy()
hedef_sutunu = temel_sonuc["hedef_sutunu"]
veri_kaynagi = temel_sonuc["veri_kaynagi"]
dogrulama_baslangici = temel_sonuc["dogrulama_baslangici"]
temel_egitim_satiri = len(temel_sonuc["egitim_verisi"])
temel_dogrulama_satiri = len(temel_sonuc["dogrulama_verisi"])
temel_veri = temel_sonuc["ozellikli_veri"][
    ["date", *temel_ozellikler, hedef_sutunu]
].copy()
del temel_sonuc
gc.collect()

with redirect_stdout(StringIO()):
    gecikme_sonuc = runpy.run_path(
        str(ana_klasor / "gecikmeli_ozellikler.py")
    )

gecikme_baslangici = gecikme_sonuc["dogrulama_baslangici"]
gecikme_egitim_satiri = len(gecikme_sonuc["egitim_verisi"])
gecikme_dogrulama_satiri = len(gecikme_sonuc["dogrulama_verisi"])
gecikmeli_ozellikler = gecikme_sonuc[
    "gecikmeli_ozellik_sutunlari"
].copy()
gecikme_verisi = gecikme_sonuc["veri"][
    ["date", "store_nbr", "family", *gecikmeli_ozellikler]
].copy()
del gecikme_sonuc
gc.collect()

if dogrulama_baslangici != gecikme_baslangici:
    raise ValueError("Özellik dosyalarındaki doğrulama tarihleri eşleşmiyor.")
if (
    temel_egitim_satiri != gecikme_egitim_satiri
    or temel_dogrulama_satiri != gecikme_dogrulama_satiri
):
    raise ValueError("Temel ve gecikmeli özelliklerin satır bölümleri eşleşmiyor.")

birlesim_anahtarlari = ["date", "store_nbr", "family"]
veri = pd.merge(
    temel_veri,
    gecikme_verisi,
    on=birlesim_anahtarlari,
    how="left",
    validate="one_to_one"
)
if len(veri) != len(temel_veri):
    raise ValueError("Gecikmeli özellikler eklenirken satır sayısı değişti.")
del temel_veri, gecikme_verisi
gc.collect()

ozellik_sutunlari = [*temel_ozellikler, *gecikmeli_ozellikler]
if hedef_sutunu in ozellik_sutunlari:
    raise ValueError("sales hedef sütunu özelliklere dahil edilemez.")

egitim_maskesi = veri["date"] < dogrulama_baslangici
dogrulama_maskesi = veri["date"] >= dogrulama_baslangici
egitim_verisi = veri.loc[egitim_maskesi]
dogrulama_verisi = veri.loc[dogrulama_maskesi]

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
        "Doğrulama verisinde eğitimde olmayan family değerleri var: "
        f"{sorted(egitimin_disinda_kategoriler)}"
    )

aile_tipi = pd.CategoricalDtype(categories=aile_kategorileri)
X_egitim["family"] = X_egitim["family"].astype(aile_tipi)
X_dogrulama["family"] = X_dogrulama["family"].astype(aile_tipi)

if not X_egitim["family"].cat.categories.equals(
    X_dogrulama["family"].cat.categories
):
    raise ValueError("Eğitim ve doğrulama family kodlamaları eşleşmiyor.")
if X_egitim[temel_ozellikler].isna().any().any():
    raise ValueError("Temel eğitim özelliklerinde beklenmeyen eksik değer var.")
if X_dogrulama[temel_ozellikler].isna().any().any():
    raise ValueError("Temel doğrulama özelliklerinde beklenmeyen eksik değer var.")
if y_egitim.isna().any() or y_dogrulama.isna().any():
    raise ValueError("sales hedef sütununda eksik değer bulundu.")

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

mutlak_hatalar = np.abs(y_dogrulama.to_numpy() - tahminler)
mae = mutlak_hatalar.mean()
gercek_satis_toplami = y_dogrulama.abs().sum()
if gercek_satis_toplami == 0:
    raise ValueError("WAPE hesaplanamıyor: gerçek satışların toplamı sıfır.")
wape = mutlak_hatalar.sum() / gercek_satis_toplami * 100
rmse = np.sqrt(np.mean(
    (y_dogrulama.to_numpy() - tahminler) ** 2
))

baslangic_sonuclari = {
    "Baseline": (87.38, 18.22),
    "İlk HistGradientBoosting modeli": (117.18, 24.43)
}

proje_ana_klasoru = Path(__file__).resolve().parent.parent
sonuc_klasoru = proje_ana_klasoru / "sonuclar"
grafik_klasoru = proje_ana_klasoru / "grafikler"
sonuc_klasoru.mkdir(parents=True, exist_ok=True)
grafik_klasoru.mkdir(parents=True, exist_ok=True)

model_karsilastirma = pd.DataFrame([
    {
        "Model": "Baseline",
        "Doğrulama başlangıcı": dogrulama_baslangici.date(),
        "Doğrulama bitişi": dogrulama_verisi["date"].max().date(),
        "Doğrulama satırı": len(dogrulama_verisi),
        "MAE": 87.3813,
        "RMSE": 334.3590,
        "WAPE (%)": 18.2165
    },
    {
        "Model": "HistGradientBoosting V1",
        "Doğrulama başlangıcı": dogrulama_baslangici.date(),
        "Doğrulama bitişi": dogrulama_verisi["date"].max().date(),
        "Doğrulama satırı": len(dogrulama_verisi),
        "MAE": 117.1799,
        "RMSE": 340.1509,
        "WAPE (%)": 24.4286
    },
    {
        "Model": "HistGradientBoosting V2",
        "Doğrulama başlangıcı": dogrulama_baslangici.date(),
        "Doğrulama bitişi": dogrulama_verisi["date"].max().date(),
        "Doğrulama satırı": len(dogrulama_verisi),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE (%)": wape
    }
])
model_karsilastirma_yolu = sonuc_klasoru / "model_karsilastirma.csv"
model_karsilastirma.to_csv(
    model_karsilastirma_yolu,
    index=False,
    date_format="%Y-%m-%d"
)

v2_tahminler = dogrulama_verisi[
    ["date", "store_nbr", "family", "sales"]
].copy().rename(columns={
    "date": "tarih",
    "store_nbr": "magaza",
    "family": "kategori",
    "sales": "gercek_satis"
})
v2_tahminler["tahmin_edilen_satis"] = tahminler
tahmin_csv_yolu = sonuc_klasoru / "v2_tahminler.csv"
v2_tahminler.to_csv(
    tahmin_csv_yolu,
    index=False,
    date_format="%Y-%m-%d"
)

metrik_grafik_bilgileri = [
    ("MAE", "MAE"),
    ("RMSE", "RMSE"),
    ("WAPE (%)", "WAPE (%)")
]
fig, eksenler = plt.subplots(1, 3, figsize=(16, 5))
for eksen, (metrik, etiket) in zip(eksenler, metrik_grafik_bilgileri):
    eksen.bar(
        model_karsilastirma["Model"],
        model_karsilastirma[metrik],
        color=["#999999", "#E69F00", "#0072B2"]
    )
    eksen.set_title(etiket)
    eksen.set_ylabel(etiket)
    eksen.tick_params(axis="x", labelrotation=20)
    eksen.grid(axis="y", alpha=0.3)
fig.suptitle("Model Performans Karşılaştırması")
fig.tight_layout()
karsilastirma_grafik_yolu = (
    grafik_klasoru / "model_performans_karsilastirma.png"
)
fig.savefig(karsilastirma_grafik_yolu, dpi=180, bbox_inches="tight")
plt.close(fig)

print("=" * 65)
print("GECİKMELİ ÖZELLİKLİ HISTGRADIENTBOOSTING MODELİ")
print("=" * 65)
print(f"Eğitim satırı: {len(X_egitim):,}")
print(f"Doğrulama satırı: {len(X_dogrulama):,}")
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"Özellik sayısı: {len(ozellik_sutunlari)}")
print(f"Gecikmeli özellikler: {', '.join(gecikmeli_ozellikler)}")
print(f"family kategorisi: {len(aile_kategorileri)}; aynı kodlama kullanıldı")
print("sales hedefi özelliklerden ayrı tutuldu.")
print("Eksik gecikme değerleri korunarak modelin yerel desteğine bırakıldı.")
print(
    "Eğitimde eksik lag değeri:",
    int(X_egitim[gecikmeli_ozellikler].isna().sum().sum())
)
print(
    "Doğrulamada eksik lag değeri:",
    int(X_dogrulama[gecikmeli_ozellikler].isna().sum().sum())
)
print(f"Eğitim süresi: {egitim_suresi:.2f} saniye")
print(f"Tahmin süresi: {tahmin_suresi:.2f} saniye")

print("\nDoğrulama sonuçları")
print(f"Yeni model: MAE {mae:,.2f} – WAPE %{wape:,.2f}")
for model_adi, (onceki_mae, onceki_wape) in baslangic_sonuclari.items():
    mae_durumu = "daha düşük" if mae < onceki_mae else "daha yüksek veya eşit"
    wape_durumu = (
        "daha düşük" if wape < onceki_wape else "daha yüksek veya eşit"
    )
    print(
        f"{model_adi}: MAE {onceki_mae:,.2f}, WAPE %{onceki_wape:,.2f} "
        f"(yeni modelin MAE'si {mae_durumu}, WAPE'si {wape_durumu})"
    )
print(f"Model karşılaştırması kaydedildi: {model_karsilastirma_yolu}")
print(f"V2 tahminleri kaydedildi: {tahmin_csv_yolu}")
print(f"Karşılaştırma grafiği kaydedildi: {karsilastirma_grafik_yolu}")

if __name__ == "__main__" and veri_kaynagi == "postgresql":
    from uuid import uuid4

    if str(ana_klasor) not in sys.path:
        sys.path.insert(0, str(ana_klasor))
    from tahmin_kaydet import tahminleri_kaydet

    kaydetme_sonucu = tahminleri_kaydet(
        dogrulama_verisi=dogrulama_verisi,
        tahminler=tahminler,
        run_id=uuid4(),
        model_version="v2"
    )
    print("\nDoğrulama tahminleri PostgreSQL'e kaydedildi.")
    print(f"Run ID: {kaydetme_sonucu['run_id']}")
    print(f"Beklenen tahmin sayısı: {kaydetme_sonucu['expected_count']:,}")
    print(f"Yeni eklenen tahmin sayısı: {kaydetme_sonucu['inserted_count']:,}")
elif __name__ == "__main__":
    print("\nCSV kaynağı seçildi; tahminler PostgreSQL'e kaydedilmedi.")
