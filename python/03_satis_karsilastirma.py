
import pandas as pd
from pathlib import Path

# Proje klasörünü bul
ana_klasor = Path(__file__).resolve().parent.parent

# Verileri oku
satislar = pd.read_csv(ana_klasor / "data" / "train.csv")
ozel_gunler = pd.read_csv(
    ana_klasor / "data" / "holidays_events.csv"
)

satislar["date"] = pd.to_datetime(satislar["date"])
ozel_gunler["date"] = pd.to_datetime(ozel_gunler["date"])

# Günlük toplam satışları hesapla
gunluk_satis = (
    satislar.groupby("date")["sales"]
    .sum()
    .reset_index()
)

# Özel günleri belirle
ozel_gun_ozeti = (
    ozel_gunler.groupby("date")
    .size()
    .reset_index(name="ozel_gun_sayisi")
)

# Satış ve özel gün verilerini birleştir
veri = pd.merge(
    gunluk_satis,
    ozel_gun_ozeti,
    on="date",
    how="left"
)

veri["ozel_gun_var_mi"] = (
    veri["ozel_gun_sayisi"].notna()
)

# Ortalama satışları hesapla
sonuclar = veri.groupby(
    "ozel_gun_var_mi"
)["sales"].mean()

ozel_gun_ortalamasi = sonuclar[True]
normal_gun_ortalamasi = sonuclar[False]

# Fark ve yüzde değişim
fark = ozel_gun_ortalamasi - normal_gun_ortalamasi

yuzde = (
    fark / normal_gun_ortalamasi
) * 100

print("=" * 45)
print("ÖZEL GÜN VE NORMAL GÜN SATIŞ KARŞILAŞTIRMASI")
print("=" * 45)

print("\nÖzel günlerde ortalama satış:")
print(round(ozel_gun_ortalamasi, 2))

print("\nNormal günlerde ortalama satış:")
print(round(normal_gun_ortalamasi, 2))

print("\nOrtalama satış farkı:")
print(round(fark, 2))

print("\nYüzde değişim:")
print(round(yuzde, 2), "%")

if fark > 0:
    print("\nÖzel günlerde satışlar daha yüksek.")
else:
    print("\nÖzel günlerde satışlar daha düşük.")

print("\nSATIŞ KARŞILAŞTIRMASI TAMAMLANDI.")
