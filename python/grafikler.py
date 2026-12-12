import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ana_klasor = Path(__file__).resolve().parent.parent

# Yıllık satışları asıl satış verisinden oluştur
ham_veri = pd.read_csv(
    ana_klasor / "data" / "train.csv",
    usecols=["date", "store_nbr", "family", "sales"]
)
ham_veri["date"] = pd.to_datetime(ham_veri["date"])
ham_veri["yil"] = ham_veri["date"].dt.year
veri = (
    ham_veri.groupby("yil", as_index=False)["sales"]
    .sum()
    .rename(columns={"sales": "toplam_satis"})
)

# Grafik oluştur
plt.figure(figsize=(10, 5))

plt.plot(
    veri["yil"],
    veri["toplam_satis"],
    marker="o"
)

plt.title("Yıllara Göre Toplam Satış")
plt.xlabel("Yıl")
plt.ylabel("Toplam Satış")
plt.grid(True)

plt.tight_layout()
plt.show()

# Kategorilere göre toplam satışları hesapla
kategori_veri = (
    ham_veri.groupby("family", as_index=False)["sales"]
    .sum()
    .sort_values("sales", ascending=False)
    .head(10)
)

# En yüksek satış yapan 10 kategorinin yatay grafiği
plt.figure(figsize=(10, 6))

plt.barh(
    kategori_veri["family"],
    kategori_veri["sales"]
)

plt.title("En Yüksek Satış Yapan 10 Ürün Kategorisi")
plt.xlabel("Toplam Satış")
plt.ylabel("Ürün Kategorisi")
plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# Mağazalara göre toplam satışları hesapla
magaza_veri = (
    ham_veri.groupby("store_nbr", as_index=False)["sales"]
    .sum()
    .sort_values("sales", ascending=False)
    .head(10)
)

# En yüksek satış yapan 10 mağazanın grafiği
plt.figure(figsize=(10, 5))

plt.bar(
    magaza_veri["store_nbr"].astype(str),
    magaza_veri["sales"]
)

plt.title("En Yüksek Satış Yapan 10 Mağaza")
plt.xlabel("Mağaza")
plt.ylabel("Toplam Satış")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# Aylık satış toplamlarını yıl ve aya göre hesapla
aylik_veri = ham_veri.copy()
aylik_veri["ay"] = aylik_veri["date"].dt.month
aylik_veri = aylik_veri.groupby(
    ["yil", "ay"], as_index=False
)["sales"].sum()
aylik_veri["tarih"] = pd.to_datetime({
    "year": aylik_veri["yil"],
    "month": aylik_veri["ay"],
    "day": 1
})

# Aylık satış grafiği
plt.figure(figsize=(12, 5))

plt.plot(
    aylik_veri["tarih"],
    aylik_veri["sales"],
    marker="o"
)

plt.title("Aylık Toplam Satışlar")
plt.xlabel("Yıl-Ay")
plt.ylabel("Toplam Satış")
plt.grid(True)

plt.tight_layout()
plt.show()

# Özel gün ve normal gün satışlarını karşılaştır
ozel_gunler = pd.read_csv(
    ana_klasor / "data" / "holidays_events.csv",
    usecols=["date", "type"]
)
ozel_gunler["date"] = pd.to_datetime(ozel_gunler["date"])

gunluk_satis = (
    ham_veri.groupby("date", as_index=False)["sales"]
    .sum()
)
gunluk_satis["ozel_gun"] = gunluk_satis["date"].isin(
    ozel_gunler["date"]
)
ortalama_satis = gunluk_satis.groupby(
    "ozel_gun"
)["sales"].mean()

etiketler = ["Normal Gün", "Özel Gün"]
degerler = [ortalama_satis[False], ortalama_satis[True]]

plt.figure(figsize=(8, 5))
cubuklar = plt.bar(etiketler, degerler)

plt.title("Özel Gün ve Normal Günlerde Ortalama Satışlar")
plt.ylabel("Ortalama Günlük Satış")

for cubuk in cubuklar:
    yukseklik = cubuk.get_height()
    plt.text(
        cubuk.get_x() + cubuk.get_width() / 2,
        yukseklik,
        f"{yukseklik:,.0f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()

# Tarih ve tür tekrarlarını kaldırıp günlük satışlarla eşleştir
gun_turleri = ozel_gunler[["date", "type"]].drop_duplicates()
gunluk_tur_satis = pd.merge(
    gunluk_satis[["date", "sales"]],
    gun_turleri,
    on="date",
    how="inner",
    validate="one_to_many"
)
tur_ortalama_satis = (
    gunluk_tur_satis.groupby("type")["sales"]
    .mean()
    .sort_values(ascending=False)
)

# Özel gün türlerine göre ortalama günlük satış grafiği
plt.figure(figsize=(10, 5))
plt.bar(tur_ortalama_satis.index, tur_ortalama_satis.values)

plt.title("Özel Gün Türlerine Göre Ortalama Günlük Satışlar")
plt.xlabel("Özel Gün Türü")
plt.ylabel("Ortalama Günlük Satış")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()