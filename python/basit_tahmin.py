from pathlib import Path
import sys

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ana_klasor = Path(__file__).resolve().parent.parent
veri = pd.read_csv(
    ana_klasor / "data" / "train.csv",
    usecols=["date", "store_nbr", "family", "sales"]
)
veri["date"] = pd.to_datetime(veri["date"])

dogrulama_baslangici = pd.Timestamp("2017-05-16")
egitim_verisi = veri[veri["date"] < dogrulama_baslangici].copy()
dogrulama_verisi = veri[veri["date"] >= dogrulama_baslangici].copy()

dogrulama_verisi["gecmis_tarih"] = (
    dogrulama_verisi["date"] - pd.Timedelta(days=7)
)
gecmis_satislar = veri.rename(
    columns={"date": "gecmis_tarih", "sales": "tahmin"}
)[["gecmis_tarih", "store_nbr", "family", "tahmin"]]

sonuclar = pd.merge(
    dogrulama_verisi,
    gecmis_satislar,
    on=["gecmis_tarih", "store_nbr", "family"],
    how="left",
    validate="one_to_one"
)

tahmin_var = sonuclar["tahmin"].notna()
if not (
    sonuclar.loc[tahmin_var, "gecmis_tarih"]
    < sonuclar.loc[tahmin_var, "date"]
).all():
    raise ValueError("Tahminde hedef tarih veya gelecek verisi kullanıldı.")

tahmin_yapilabilenler = sonuclar.loc[tahmin_var]
gercek = tahmin_yapilabilenler["sales"]
tahmin = tahmin_yapilabilenler["tahmin"]
mutlak_hata = (gercek - tahmin).abs()

if tahmin_yapilabilenler.empty:
    raise ValueError("Doğrulama verisinde tahmin yapılabilen kayıt bulunamadı.")

gercek_satis_toplami = gercek.abs().sum()
if gercek_satis_toplami == 0:
    raise ValueError("WAPE hesaplanamıyor: gerçek satışların toplamı sıfır.")

mae = mutlak_hata.mean()
wape = mutlak_hata.sum() / gercek_satis_toplami * 100
tahmin_yapilamayan_sayisi = int((~tahmin_var).sum())

print("=" * 55)
print("7 GÜN ÖNCEKİ SATIŞA DAYALI BASİT TAHMİN")
print("=" * 55)
print(f"Eğitim satırı sayısı: {len(egitim_verisi):,}")
print(f"Doğrulama satırı sayısı: {len(dogrulama_verisi):,}")
print("Tahmin yöntemi: Aynı mağaza ve kategorinin 7 gün önceki satışı")
print("Gelecek veri kontrolü: Yalnızca hedef tarihten önceki satışlar kullanıldı")
print(f"Tahmin yapılabilen kayıt: {len(tahmin_yapilabilenler):,}")
print(f"Tahmin yapılamayan kayıt: {tahmin_yapilamayan_sayisi:,}")
print(f"MAE: {mae:,.2f}")
print(f"WAPE: %{wape:,.2f}")
print("Metrikler tahmin yapılabilen kayıtlar üzerinden hesaplandı.")
