
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re

# Klasörleri belirle
ana_klasor = Path(__file__).resolve().parent.parent
grafik_klasoru = ana_klasor / "grafikler"
grafik_klasoru.mkdir(exist_ok=True)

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

# Grafik 1: Günlük satışlar
plt.figure(figsize=(12, 5))
plt.plot(
    gunluk_satis["date"],
    gunluk_satis["sales"]
)

plt.title("Günlük Satışlar")
plt.xlabel("Tarih")
plt.ylabel("Toplam Satış")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    grafik_klasoru / "01_gunluk_satislar.png",
    dpi=300
)
plt.close()


# Özel günleri birleştir
ozet = (
    ozel_gunler.groupby("date")["description"]
    .first()
    .reset_index(name="ozel_gun")
)

veri = pd.merge(
    gunluk_satis,
    ozet,
    on="date",
    how="left"
)

# Grafik 2: Özel gün ve normal gün karşılaştırması
veri["ozel_gun_var_mi"] = veri["ozel_gun"].notna()

ortalama = veri.groupby(
    "ozel_gun_var_mi"
)["sales"].mean()

normal = ortalama[False]
ozel = ortalama[True]

plt.figure(figsize=(7, 5))

sutunlar = plt.bar(
    ["Normal Gün", "Özel Gün"],
    [normal, ozel]
)

plt.title("Özel Gün Satış Karşılaştırması")
plt.ylabel("Ortalama Günlük Satış")

for sutun in sutunlar:
    yukseklik = sutun.get_height()
    plt.text(
        sutun.get_x() + sutun.get_width() / 2,
        yukseklik,
        f"{yukseklik:,.0f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    grafik_klasoru / "02_ozel_gun_karsilastirma.png",
    dpi=300
)
plt.close()


# Grafik 3: En yüksek satışlı 10 özel gün
ozel_veri = veri.dropna(subset=["ozel_gun"]).copy()

# Deprem günlerini çıkar
ozel_veri = ozel_veri[
    ~ozel_veri["ozel_gun"].str.contains(
        "Terremoto", case=False, na=False
    )
]

analiz = (
    ozel_veri.groupby("ozel_gun")["sales"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# Özel gün isimlerini Türkçeleştir
def turkce_isim(isim):
    isim = isim.lower()

    if "navidad" in isim:
        return "Noel"
    elif "madre" in isim:
        return "Anneler Günü"
    elif "trabajo" in isim:
        return "İşçi Bayramı"
    elif "ano" in isim:
        return "Yılbaşı"
    elif "difuntos" in isim:
        return "Ölüler Günü"
    elif "pichincha" in isim:
        return "Pichincha Savaşı"
    elif "cantonizacion" in isim:
        return "Şehir Kuruluş Günü"
    elif "fundacion" in isim:
        return "Şehir Kuruluş Günü"
    elif "provincializacion" in isim:
        return "Eyalet Kuruluş Günü"
    elif "puente" in isim:
        return "Tatil Günü"
    elif "traslado" in isim:
        return "Aktarılan Tatil"
    else:
        return isim.title()


# İsimleri hazırla
isimler = []

for isim in analiz.index:
    turkce = turkce_isim(isim)

    numara = re.search(r'\d+$', isim)

    if numara:
        turkce += " " + numara.group()

    isimler.append(turkce)


# Grafiği oluştur
plt.figure(figsize=(10, 6))

cubuklar = plt.barh(isimler, analiz.values)

plt.title("En Yüksek Satışlı 10 Özel Gün")
plt.xlabel("Ortalama Satış")
plt.ylabel("Özel Gün")
plt.gca().invert_yaxis()

for cubuk in cubuklar:
    deger = cubuk.get_width()
    plt.text(
        deger,
        cubuk.get_y() + cubuk.get_height() / 2,
        f" {deger:,.0f}",
        va="center"
    )

plt.tight_layout()

plt.savefig(
    grafik_klasoru / "03_en_yuksek_ozel_gunler.png",
    dpi=300
)
plt.close()


print("=" * 40)
print("ÜÇ GRAFİK BAŞARIYLA KAYDEDİLDİ!")
print("Kayıt yeri:", grafik_klasoru)
print("=" * 40)
