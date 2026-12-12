from pathlib import Path
import sys

import pandas as pd

ana_klasor = Path(__file__).resolve().parent
if str(ana_klasor) not in sys.path:
    sys.path.insert(0, str(ana_klasor))

from veri_erisim import satis_verisini_oku, veri_kaynagini_al


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

veri_kaynagi = veri_kaynagini_al()
veri = satis_verisini_oku(
    ["date", "store_nbr", "family", "sales"],
    kaynak=veri_kaynagi
)
grup_sutunlari = ["store_nbr", "family"]
anahtar_sutunlari = ["date", *grup_sutunlari]
veri = veri.sort_values(
    [*grup_sutunlari, "date"]
).reset_index(drop=True)

if veri.duplicated(anahtar_sutunlari).any():
    raise ValueError("Tarih-mağaza-kategori anahtarı yinelenen satırlar içeriyor.")

satir_sayisi = len(veri)
gecikme_gunleri = [7, 14, 28]

for gun_sayisi in gecikme_gunleri:
    ozellik_adi = f"sales_lag_{gun_sayisi}"
    gecmis_satislar = veri[
        ["date", *grup_sutunlari, "sales"]
    ].copy()
    gecmis_satislar["date"] += pd.Timedelta(days=gun_sayisi)
    gecmis_satislar = gecmis_satislar.rename(
        columns={"sales": ozellik_adi}
    )
    veri = veri.merge(
        gecmis_satislar,
        on=anahtar_sutunlari,
        how="left",
        validate="one_to_one"
    )

rolling_ortalama = (
    veri.groupby(grup_sutunlari, sort=False)
    .rolling(
        "7D",
        on="date",
        closed="left",
        min_periods=7
    )["sales"]
    .mean()
    .reset_index(name="sales_rolling_mean_7")
)
veri = veri.merge(
    rolling_ortalama,
    on=anahtar_sutunlari,
    how="left",
    validate="one_to_one"
)

if len(veri) != satir_sayisi:
    raise ValueError("Gecikmeli özellikler satır sayısını değiştirdi.")

gecikmeli_ozellik_sutunlari = [
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "sales_rolling_mean_7"
]
dogrulama_baslangici = pd.Timestamp("2017-05-16")
egitim_verisi = veri[veri["date"] < dogrulama_baslangici].copy()
dogrulama_verisi = veri[veri["date"] >= dogrulama_baslangici].copy()

print("=" * 60)
print("GECİKMELİ SATIŞ ÖZELLİKLERİ")
print("=" * 60)
print(f"Satış satırı: {satir_sayisi:,}")
print(f"Özellik sonrası satır: {len(veri):,}")
print(f"Eğitim satırı: {len(egitim_verisi):,}")
print(f"Doğrulama satırı: {len(dogrulama_verisi):,}")
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"Veri kaynağı: {veri_kaynagi}")
print("Sütunlar:", ", ".join(veri.columns))
print(
    "Gecikmeler tam takvim tarihleriyle eşleştirildi; "
    "rolling penceresi mevcut günü dışarıda bırakır."
)
print(
    "Yeterli geçmişi olmayan değerler NaN olarak korunur; "
    "gelecek verisiyle doldurulmaz."
)

for grup_adi, grup_verisi in [
    ("Tüm veri", veri),
    ("Eğitim", egitim_verisi),
    ("Doğrulama", dogrulama_verisi)
]:
    print(f"\n{grup_adi} - gecikmeli özelliklerde eksik değerler")
    for sutun in gecikmeli_ozellik_sutunlari:
        print(f"- {sutun}: {grup_verisi[sutun].isna().sum():,}")
