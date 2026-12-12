from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ana_klasor = Path(__file__).resolve().parent
proje_ana_klasoru = Path(__file__).resolve().parent.parent
sonuc_klasoru = proje_ana_klasoru / "sonuclar"
grafik_klasoru = proje_ana_klasoru / "grafikler"
sonuc_klasoru.mkdir(parents=True, exist_ok=True)
grafik_klasoru.mkdir(parents=True, exist_ok=True)

# V2 modelini değiştirmeden çalıştırıp doğrulama tahminlerini al.
with redirect_stdout(StringIO()):
    model_sonucu = runpy.run_path(
        str(ana_klasor / "model_egitimi_v2.py")
    )

dogrulama_baslangici = model_sonucu["dogrulama_baslangici"]
ozellik_sutunlari = model_sonucu["ozellik_sutunlari"]
dogrulama = model_sonucu["dogrulama_verisi"][
    ["date", "store_nbr", "family", "sales", "is_holiday"]
].copy().reset_index(drop=True)
tahminler = np.asarray(model_sonucu["tahminler"])

if "sales" in ozellik_sutunlari:
    raise ValueError("Gerçek sales tahmin girdileri arasında bulunmamalıdır.")
if len(dogrulama) != len(tahminler):
    raise ValueError("Tahmin ve doğrulama satırlarının sayısı eşleşmiyor.")
if not np.isfinite(tahminler).all():
    raise ValueError("Model tahminlerinde sonlu olmayan değer bulundu.")
if not dogrulama["date"].ge(dogrulama_baslangici).all():
    raise ValueError("Doğrulama verisinde tarih sınırından önce kayıt var.")
if dogrulama["is_holiday"].isna().any():
    raise ValueError("Özel gün bilgisinde eksik değer bulundu.")

# Tahminler ve gerçek değerler, modelin doğrulama satır sırasıyla eşleştirilir.
sonuclar = pd.DataFrame({
    "Tarih": dogrulama["date"].to_numpy(),
    "Mağaza numarası": dogrulama["store_nbr"].to_numpy(),
    "Ürün kategorisi": dogrulama["family"].to_numpy(),
    "Gerçek satış": dogrulama["sales"].to_numpy(),
    "Tahmin edilen satış": tahminler,
    "Mutlak hata": np.abs(dogrulama["sales"].to_numpy() - tahminler),
    "Özel gün mü?": np.where(dogrulama["is_holiday"], "Evet", "Hayır")
})

ilk_20 = (
    sonuclar.sort_values("Mutlak hata", ascending=False, kind="mergesort")
    .head(20)
    .copy()
)
if len(ilk_20) != 20:
    raise ValueError(
        f"İlk 20 kayıt oluşturulamadı; bulunan kayıt: {len(ilk_20)}."
    )

csv_yolu = sonuc_klasoru / "en_yuksek_tahmin_hatalari.csv"
ilk_20.to_csv(csv_yolu, index=False, date_format="%Y-%m-%d")

def turkce_sayi(deger):
    return f"{deger:,.2f}".translate(str.maketrans({",": ".", ".": ","}))


goruntulenecek = ilk_20.copy()
goruntulenecek["Tarih"] = goruntulenecek["Tarih"].dt.strftime("%Y-%m-%d")
for sutun in ["Gerçek satış", "Tahmin edilen satış", "Mutlak hata"]:
    goruntulenecek[sutun] = goruntulenecek[sutun].map(turkce_sayi)

print("=" * 115)
print("V2 MODELİ: EN YÜKSEK MUTLAK TAHMİN HATALARI")
print("=" * 115)
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"İncelenen doğrulama kaydı: {len(dogrulama):,}")
print()
print(goruntulenecek.to_string(index=False))
print(f"\nİlk 20 kayıt CSV olarak kaydedildi: {csv_yolu}")

# İlk 10 kaydı, en büyük hata üstte olacak biçimde yatay çubuklarla göster.
ilk_10_grafik = ilk_20.head(10).iloc[::-1]
etiketler = [
    f"{tarih:%Y-%m-%d} | Mağaza {magaza} | {family}"
    for tarih, magaza, family in zip(
        ilk_10_grafik["Tarih"],
        ilk_10_grafik["Mağaza numarası"],
        ilk_10_grafik["Ürün kategorisi"]
    )
]
hata_degerleri = ilk_10_grafik["Mutlak hata"].to_numpy()

fig, ax = plt.subplots(figsize=(13, 7))
cubuklar = ax.barh(etiketler, hata_degerleri, color="#D55E00")
ax.set_title("En Yüksek 10 Tahmin Hatası")
ax.set_xlabel("Mutlak hata (satış birimi)")
ax.set_ylabel("Tarih | mağaza | ürün kategorisi")
ax.grid(axis="x", alpha=0.3)
ax.set_xlim(0, hata_degerleri.max() * 1.15)

for cubuk, deger in zip(cubuklar, hata_degerleri):
    ax.annotate(
        turkce_sayi(deger),
        (cubuk.get_width(), cubuk.get_y() + cubuk.get_height() / 2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center"
    )

fig.tight_layout()
grafik_yolu = grafik_klasoru / "11_en_yuksek_tahmin_hatalari.png"
fig.savefig(grafik_yolu, dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"İlk 10 hata grafiği kaydedildi: {grafik_yolu}")
