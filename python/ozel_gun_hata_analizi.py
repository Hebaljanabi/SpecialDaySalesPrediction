from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import gc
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

# Aynı V2 tahminlerini almak için mevcut model betiğini değiştirmeden çalıştır.
with redirect_stdout(StringIO()):
    model_sonucu = runpy.run_path(
        str(ana_klasor / "model_egitimi_v2.py")
    )

dogrulama_baslangici = model_sonucu["dogrulama_baslangici"]
ozellik_sutunlari = model_sonucu["ozellik_sutunlari"]
if "sales" in ozellik_sutunlari:
    raise ValueError("sales tahmin girdileri arasında bulunmamalıdır.")

dogrulama = model_sonucu["dogrulama_verisi"][
    ["date", "store_nbr", "family", "sales", "is_holiday"]
].copy().reset_index(drop=True)
tahminler = np.asarray(model_sonucu["tahminler"])
is_holiday_ozelligi = (
    model_sonucu["X_dogrulama"]["is_holiday"]
    .reset_index(drop=True)
)

if not dogrulama["is_holiday"].equals(is_holiday_ozelligi):
    raise ValueError("is_holiday değeri tahmin satırlarıyla eşleşmiyor.")
if len(dogrulama) != len(tahminler):
    raise ValueError("Tahmin ve doğrulama satırlarının sayısı eşleşmiyor.")
if len(dogrulama) != 163_944:
    raise ValueError(
        f"Beklenen doğrulama satırı 163,944; bulunan {len(dogrulama):,}."
    )
if not dogrulama["date"].ge(dogrulama_baslangici).all():
    raise ValueError("Doğrulama verisinde tarih sınırından önce kayıt var.")
if dogrulama.duplicated(["date", "store_nbr", "family"]).any():
    raise ValueError("Doğrulama satış anahtarları yineleniyor.")

dogrulama["tahmin_sales"] = tahminler
del model_sonucu, is_holiday_ozelligi
gc.collect()

magazalar = pd.read_csv(
    proje_ana_klasoru / "data" / "stores.csv",
    usecols=["store_nbr", "city", "state"]
)
if magazalar["store_nbr"].duplicated().any():
    raise ValueError("stores.csv içinde yinelenen store_nbr bulundu.")
magazalar["city_key"] = magazalar["city"].str.strip().str.casefold()
magazalar["state_key"] = magazalar["state"].str.strip().str.casefold()

tatiller = pd.read_csv(
    proje_ana_klasoru / "data" / "holidays_events.csv",
    usecols=["date", "type", "locale", "locale_name"]
)
tatiller["date"] = pd.to_datetime(tatiller["date"])
tatiller["locale_key"] = tatiller["locale"].str.strip().str.casefold()
tatiller["locale_name_key"] = (
    tatiller["locale_name"].str.strip().str.casefold()
)

ozel_gun_turleri = [
    "Holiday",
    "Event",
    "Additional",
    "Transfer",
    "Bridge",
    "Work Day"
]
mevcut_turler = set(tatiller["type"].dropna())
eksik_turler = set(ozel_gun_turleri) - mevcut_turler
if eksik_turler:
    raise ValueError(
        f"holidays_events.csv içinde türler bulunamadı: {sorted(eksik_turler)}"
    )

national = tatiller.loc[
    tatiller["locale_key"].eq("national")
    & tatiller["type"].isin(ozel_gun_turleri),
    ["date", "type"]
].drop_duplicates(["date", "type"])
ulusal_eslesmeler = national.assign(_anahtar=1).merge(
    magazalar[["store_nbr"]].assign(_anahtar=1),
    on="_anahtar"
).drop(columns="_anahtar")

local = tatiller.loc[
    tatiller["locale_key"].eq("local")
    & tatiller["type"].isin(ozel_gun_turleri),
    ["date", "type", "locale_name_key"]
].drop_duplicates(["date", "type", "locale_name_key"])
yerel_eslesmeler = local.merge(
    magazalar[["store_nbr", "city_key"]],
    left_on="locale_name_key",
    right_on="city_key",
    how="inner"
)[["date", "type", "store_nbr"]]

regional = tatiller.loc[
    tatiller["locale_key"].eq("regional")
    & tatiller["type"].isin(ozel_gun_turleri),
    ["date", "type", "locale_name_key"]
].drop_duplicates(["date", "type", "locale_name_key"])
bolgesel_eslesmeler = regional.merge(
    magazalar[["store_nbr", "state_key"]],
    left_on="locale_name_key",
    right_on="state_key",
    how="inner"
)[["date", "type", "store_nbr"]]

tatil_eslesmeleri = pd.concat(
    [ulusal_eslesmeler, yerel_eslesmeler, bolgesel_eslesmeler],
    ignore_index=True
).drop_duplicates(["date", "store_nbr", "type"])
if tatil_eslesmeleri.duplicated(["date", "store_nbr", "type"]).any():
    raise ValueError("Aynı mağaza-tarih-tür eşleşmesi birden fazla kez var.")

# Bir tarih birden fazla türe ait olabilir; her türe bir kez bağlanır.
tur_karsilastirma = dogrulama.merge(
    tatil_eslesmeleri,
    on=["date", "store_nbr"],
    how="inner"
)
if tur_karsilastirma.duplicated(
    ["date", "store_nbr", "family", "type"]
).any():
    raise ValueError("Aynı satış kaydı aynı gün türünde yineleniyor.")
if not tur_karsilastirma["is_holiday"].all():
    raise ValueError("Eşleşen özel gün kayıtlarından biri is_holiday değil.")

grup_sonuclari = {}
for tur in ozel_gun_turleri:
    grup = tur_karsilastirma.loc[tur_karsilastirma["type"].eq(tur)]
    if grup.empty:
        grup_sonuclari[tur] = {
            "kayit_sayisi": 0,
            "mae": None,
            "wape": None,
            "gercek_toplam": 0.0,
            "tahmin_toplam": 0.0
        }
        continue

    gercek_toplam = grup["sales"].sum()
    if gercek_toplam == 0:
        raise ValueError(
            f"{tur} türünde WAPE hesaplanamıyor: gerçek satış toplamı sıfır."
        )

    hatalar = grup["tahmin_sales"] - grup["sales"]
    grup_sonuclari[tur] = {
        "kayit_sayisi": len(grup),
        "mae": hatalar.abs().mean(),
        "wape": hatalar.abs().sum() / gercek_toplam * 100,
        "gercek_toplam": gercek_toplam,
        "tahmin_toplam": grup["tahmin_sales"].sum()
    }

def turkce_sayi(deger):
    return f"{deger:,.2f}".translate(str.maketrans({",": ".", ".": ","}))


def tablo_degeri(deger, yuzde=False):
    if deger is None:
        return "Veri yok"
    sonuc = turkce_sayi(deger)
    return f"%{sonuc}" if yuzde else sonuc


print("=" * 110)
print("V2 MODELİ: ÖZEL GÜN TÜRLERİNE GÖRE TAHMİN HATALARI")
print("=" * 110)
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"Doğrulama satırı: {len(dogrulama):,}")
print()
print(
    f"{'Tür':<14}"
    f"{'Kayıt sayısı':>15}"
    f"{'MAE':>15}"
    f"{'WAPE':>15}"
    f"{'Gerçek toplam':>22}"
    f"{'Tahmin toplam':>22}"
)
print("-" * 103)
for tur in ozel_gun_turleri:
    sonuc = grup_sonuclari[tur]
    print(
        f"{tur:<14}"
        f"{sonuc['kayit_sayisi']:>15,}"
        f"{tablo_degeri(sonuc['mae']):>15}"
        f"{tablo_degeri(sonuc['wape'], yuzde=True):>15}"
        f"{turkce_sayi(sonuc['gercek_toplam']):>22}"
        f"{turkce_sayi(sonuc['tahmin_toplam']):>22}"
    )

degerli_turler = {
    tur: sonuc for tur, sonuc in grup_sonuclari.items()
    if sonuc["mae"] is not None
}
if not degerli_turler:
    raise ValueError("Doğrulama döneminde değerlendirilebilir tatil türü yok.")
en_yuksek_mae_turu = max(
    degerli_turler,
    key=lambda tur: degerli_turler[tur]["mae"]
)
en_yuksek_wape_turu = max(
    degerli_turler,
    key=lambda tur: degerli_turler[tur]["wape"]
)
print(f"\nEn yüksek MAE: {en_yuksek_mae_turu}")
print(f"En yüksek WAPE: {en_yuksek_wape_turu}")

grafik_ayar = [
    (
        "mae",
        "Özel Gün Türlerine Göre MAE",
        "MAE (Ortalama Mutlak Hata)",
        "09_ozel_gun_turleri_mae.png"
    ),
    (
        "wape",
        "Özel Gün Türlerine Göre WAPE",
        "WAPE (%)",
        "10_ozel_gun_turleri_wape.png"
    )
]

for metrik, baslik, y_etiketi, dosya_adi in grafik_ayar:
    etiketler = ozel_gun_turleri
    degerler = [
        grup_sonuclari[tur][metrik]
        for tur in etiketler
    ]
    cubuk_degerleri = [
        deger if deger is not None else 0
        for deger in degerler
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    cubuklar = ax.barh(etiketler, cubuk_degerleri, color="#56B4E9")
    ax.invert_yaxis()
    ax.set_title(baslik)
    ax.set_xlabel(y_etiketi)
    en_yuksek_deger = max(cubuk_degerleri, default=0)
    ax.set_xlim(0, en_yuksek_deger * 1.25 if en_yuksek_deger else 1)
    ax.grid(axis="x", alpha=0.3)

    for cubuk, deger in zip(cubuklar, degerler):
        if deger is None:
            ax.annotate(
                "Doğrulama verisi yok",
                (0, cubuk.get_y() + cubuk.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                va="center"
            )
        else:
            ax.annotate(
                tablo_degeri(deger, yuzde=(metrik == "wape")),
                (cubuk.get_width(), cubuk.get_y() + cubuk.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                va="center"
            )

    fig.tight_layout()
    fig.savefig(grafik_klasoru / dosya_adi, dpi=180, bbox_inches="tight")
    plt.close(fig)

print("\nGrafikler kaydedildi:")
print(f"- {grafik_klasoru / '09_ozel_gun_turleri_mae.png'}")
print(f"- {grafik_klasoru / '10_ozel_gun_turleri_wape.png'}")
