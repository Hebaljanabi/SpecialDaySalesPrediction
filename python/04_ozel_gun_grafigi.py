
import pandas as pd
import matplotlib.pyplot as plt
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

# Günlük satışları hesapla
gunluk_satis = (
    satislar.groupby("date")["sales"]
    .sum()
    .reset_index()
)

# Özel gün tarihlerini belirle
ozel_tarihler = ozel_gunler["date"].unique()

gunluk_satis["gun_turu"] = (
    gunluk_satis["date"].isin(ozel_tarihler)
)

# Ortalama satışları hesapla
ortalama = gunluk_satis.groupby(
    "gun_turu"
)["sales"].mean()

normal = ortalama[False]
ozel = ortalama[True]

# Grafik oluştur
plt.figure(figsize=(8, 5))

sutunlar = plt.bar(
    ["Normal Gün", "Özel Gün"],
    [normal, ozel]
)

plt.title("Özel Gün ve Normal Gün Satışları")
plt.ylabel("Ortalama Günlük Satış")
plt.xlabel("Gün Türü")

# Değerleri sütunların üzerine yaz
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

# Grafiği kaydet
grafik_klasoru = ana_klasor / "grafikler"
grafik_klasoru.mkdir(exist_ok=True)

plt.savefig(
    grafik_klasoru / "ozel_gun_satis_grafigi.png",
    dpi=300
)

plt.show()
