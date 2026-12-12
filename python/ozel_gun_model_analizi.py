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
grafik_klasoru = proje_ana_klasoru / "grafikler"
grafik_klasoru.mkdir(parents=True, exist_ok=True)

# Kaydedilmiş tahmin olmadığı için V2 betiğini değiştirmeden çalıştır.
with redirect_stdout(StringIO()):
    model_sonucu = runpy.run_path(
        str(ana_klasor / "model_egitimi_v2.py")
    )

dogrulama = model_sonucu["dogrulama_verisi"]
X_dogrulama = model_sonucu["X_dogrulama"]
y_dogrulama = model_sonucu["y_dogrulama"]
tahminler = np.asarray(model_sonucu["tahminler"])
ozellik_sutunlari = model_sonucu["ozellik_sutunlari"]
dogrulama_baslangici = model_sonucu["dogrulama_baslangici"]

if "sales" in ozellik_sutunlari:
    raise ValueError("sales tahmin girdileri arasında bulunmamalıdır.")
if "is_holiday" not in X_dogrulama:
    raise ValueError("V2 doğrulama özelliklerinde is_holiday bulunamadı.")
if not X_dogrulama["is_holiday"].equals(dogrulama["is_holiday"]):
    raise ValueError("is_holiday değerleri doğrulama satırlarıyla eşleşmiyor.")
if not y_dogrulama.equals(dogrulama["sales"]):
    raise ValueError("Gerçek sales değerleri doğrulama satırlarıyla eşleşmiyor.")
if len(dogrulama) != len(tahminler):
    raise ValueError("Tahmin ve doğrulama satırlarının sayısı eşleşmiyor.")
if len(dogrulama) != 163_944:
    raise ValueError(
        f"Beklenen doğrulama satırı 163,944; bulunan {len(dogrulama):,}."
    )
if not dogrulama["date"].ge(dogrulama_baslangici).all():
    raise ValueError("Doğrulama verisinde tarih sınırından önce kayıt var.")
if dogrulama["is_holiday"].isna().any():
    raise ValueError("is_holiday sütununda eksik değer bulundu.")
if not np.isfinite(tahminler).all():
    raise ValueError("Model tahminlerinde sonlu olmayan değer bulundu.")

# Özellik, gerçek değer ve tahminler aynı doğrulama satır sırasıyla eşleştirilir.
karsilastirma = pd.DataFrame({
    "is_holiday": dogrulama["is_holiday"].to_numpy(),
    "gercek_sales": y_dogrulama.to_numpy(),
    "tahmin_sales": tahminler
})

grup_sonuclari = {}
for grup_adi, ozel_gun_mu in [
    ("Özel gün", True),
    ("Normal gün", False)
]:
    grup = karsilastirma.loc[
        karsilastirma["is_holiday"] == ozel_gun_mu
    ]
    if grup.empty:
        raise ValueError(f"{grup_adi} grubunda kayıt bulunamadı.")

    gercek_toplam = grup["gercek_sales"].sum()
    if gercek_toplam == 0:
        raise ValueError(
            f"{grup_adi} grubunda WAPE hesaplanamıyor: "
            "gerçek satış toplamı sıfır."
        )

    hatalar = grup["tahmin_sales"] - grup["gercek_sales"]
    grup_sonuclari[grup_adi] = {
        "kayit_sayisi": len(grup),
        "mae": hatalar.abs().mean(),
        "wape": hatalar.abs().sum() / gercek_toplam * 100,
        "gercek_toplam": gercek_toplam,
        "tahmin_toplam": grup["tahmin_sales"].sum()
    }

toplam_grup_kaydi = sum(
    sonuc["kayit_sayisi"] for sonuc in grup_sonuclari.values()
)
if toplam_grup_kaydi != 163_944:
    raise ValueError(
        f"Grup kayıtlarının toplamı 163,944 değil: {toplam_grup_kaydi:,}."
    )

def turkce_sayi(deger):
    return f"{deger:,.2f}".translate(str.maketrans({",": ".", ".": ","}))


print("=" * 100)
print("V2 MODELİ: ÖZEL GÜN VE NORMAL GÜN TAHMİN BAŞARISI")
print("=" * 100)
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"Toplam doğrulama kaydı: {toplam_grup_kaydi:,}")
print()
print(
    f"{'Grup':<15}"
    f"{'Kayıt sayısı':>15}"
    f"{'MAE':>15}"
    f"{'WAPE':>15}"
    f"{'Gerçek toplam':>20}"
    f"{'Tahmin toplam':>20}"
)
print("-" * 100)
for grup_adi, sonuc in grup_sonuclari.items():
    print(
        f"{grup_adi:<15}"
        f"{sonuc['kayit_sayisi']:>15,}"
        f"{turkce_sayi(sonuc['mae']):>15}"
        f"{turkce_sayi(sonuc['wape']) + '%':>15}"
        f"{turkce_sayi(sonuc['gercek_toplam']):>20}"
        f"{turkce_sayi(sonuc['tahmin_toplam']):>20}"
    )

grafik_ayar = [
    (
        "mae",
        "MAE",
        "Özel ve Normal Günlerde MAE Karşılaştırması",
        "MAE (Ortalama Mutlak Hata)",
        "07_ozel_normal_gun_mae.png"
    ),
    (
        "wape",
        "WAPE",
        "Özel ve Normal Günlerde WAPE Karşılaştırması",
        "WAPE (%)",
        "08_ozel_normal_gun_wape.png"
    )
]

for metrik, _, baslik, y_etiketi, dosya_adi in grafik_ayar:
    etiketler = list(grup_sonuclari)
    degerler = [grup_sonuclari[etiket][metrik] for etiket in etiketler]

    fig, ax = plt.subplots(figsize=(8, 5))
    cubuklar = ax.bar(etiketler, degerler, color=["#E69F00", "#56B4E9"])
    ax.set_title(baslik)
    ax.set_ylabel(y_etiketi)
    ax.grid(axis="y", alpha=0.3)

    for cubuk, deger in zip(cubuklar, degerler):
        ax.annotate(
            turkce_sayi(deger),
            (cubuk.get_x() + cubuk.get_width() / 2, cubuk.get_height()),
            ha="center",
            va="bottom",
            xytext=(0, 4),
            textcoords="offset points"
        )

    fig.tight_layout()
    fig.savefig(grafik_klasoru / dosya_adi, dpi=180, bbox_inches="tight")
    plt.close(fig)

print("\nGrafikler kaydedildi:")
print(f"- {grafik_klasoru / '07_ozel_normal_gun_mae.png'}")
print(f"- {grafik_klasoru / '08_ozel_normal_gun_wape.png'}")
