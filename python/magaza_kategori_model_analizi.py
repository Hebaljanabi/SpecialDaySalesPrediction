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
    ["date", "store_nbr", "family", "sales"]
].copy().reset_index(drop=True)
gercek_satislar = model_sonucu["y_dogrulama"].to_numpy()
tahminler = np.asarray(model_sonucu["tahminler"])
X_dogrulama = model_sonucu["X_dogrulama"].reset_index(drop=True)

if "sales" in ozellik_sutunlari:
    raise ValueError("Gerçek sales tahmin girdileri arasında bulunmamalıdır.")
if len(dogrulama) != len(tahminler):
    raise ValueError("Tahmin ve doğrulama satırlarının sayısı eşleşmiyor.")
if not np.isfinite(tahminler).all():
    raise ValueError("Model tahminlerinde sonlu olmayan değer bulundu.")
if not np.array_equal(gercek_satislar, dogrulama["sales"].to_numpy()):
    raise ValueError("Gerçek satışlar doğrulama kayıtlarıyla eşleşmiyor.")
if not np.array_equal(
    X_dogrulama["store_nbr"].to_numpy(),
    dogrulama["store_nbr"].to_numpy()
):
    raise ValueError("Mağaza numaraları tahmin satırlarıyla eşleşmiyor.")
if not np.array_equal(
    X_dogrulama["family"].astype(object).to_numpy(),
    dogrulama["family"].to_numpy()
):
    raise ValueError("Ürün kategorileri tahmin satırlarıyla eşleşmiyor.")
if not dogrulama["date"].ge(dogrulama_baslangici).all():
    raise ValueError("Doğrulama verisinde tarih sınırından önce kayıt var.")

# Gerçek satış ve tahminler modelin doğrulama satır sırasıyla yan yana getirilir.
karsilastirma = pd.DataFrame({
    "store_nbr": dogrulama["store_nbr"].to_numpy(),
    "family": dogrulama["family"].to_numpy(),
    "gercek_sales": gercek_satislar,
    "tahmin_sales": tahminler
})
karsilastirma["mutlak_hata"] = np.abs(
    karsilastirma["gercek_sales"] - karsilastirma["tahmin_sales"]
)


def grup_metrikleri(grup_sutunu, ad_sutunu):
    metrikler = (
        karsilastirma.groupby(grup_sutunu, sort=True, observed=True)
        .agg(
            kayit_sayisi=("mutlak_hata", "size"),
            gercek_satis_toplami=("gercek_sales", "sum"),
            mutlak_hata_toplami=("mutlak_hata", "sum")
        )
        .reset_index()
        .rename(columns={grup_sutunu: ad_sutunu})
    )
    sifir_toplamli_gruplar = metrikler.loc[
        metrikler["gercek_satis_toplami"].eq(0), ad_sutunu
    ].tolist()
    if sifir_toplamli_gruplar:
        raise ValueError(
            "WAPE hesaplanamıyor: gerçek satış toplamı sıfır olan "
            f"{ad_sutunu} grupları var: {sifir_toplamli_gruplar}"
        )

    metrikler["MAE"] = (
        metrikler["mutlak_hata_toplami"] / metrikler["kayit_sayisi"]
    )
    metrikler["WAPE (%)"] = (
        metrikler["mutlak_hata_toplami"]
        / metrikler["gercek_satis_toplami"]
        * 100
    )
    return metrikler.rename(columns={
        ad_sutunu: "Grup",
        "kayit_sayisi": "Kayıt sayısı",
        "gercek_satis_toplami": "Gerçek satış toplamı",
        "mutlak_hata_toplami": "Mutlak hata toplamı"
    })


magaza_sonuclari = grup_metrikleri("store_nbr", "Mağaza numarası")
kategori_sonuclari = grup_metrikleri("family", "Ürün kategorisi")

magaza_csv = sonuc_klasoru / "magaza_mae_wape.csv"
kategori_csv = sonuc_klasoru / "kategori_mae_wape.csv"
magaza_sonuclari.to_csv(magaza_csv, index=False)
kategori_sonuclari.to_csv(kategori_csv, index=False)


def turkce_sayi(deger):
    return f"{deger:,.2f}".translate(str.maketrans({",": ".", ".": ","}))


def tablo_yazdir(baslik, metrikler):
    gosterilecek = metrikler[
        ["Grup", "Kayıt sayısı", "MAE", "WAPE (%)"]
    ].copy()
    gosterilecek["MAE"] = gosterilecek["MAE"].map(turkce_sayi)
    gosterilecek["WAPE (%)"] = gosterilecek["WAPE (%)"].map(turkce_sayi)
    print(f"\n{baslik}")
    print(gosterilecek.to_string(index=False))


def en_dusuk_ve_yuksekleri_yazdir(ad, metrikler):
    sirali = metrikler.sort_values("MAE", kind="mergesort")
    tablo_yazdir(f"MAE'si en düşük 10 {ad}", sirali.head(10))
    tablo_yazdir(f"MAE'si en yüksek 10 {ad}", sirali.tail(10).sort_values(
        "MAE", ascending=False, kind="mergesort"
    ))


print("=" * 90)
print("V2 MODELİ: MAĞAZA VE ÜRÜN KATEGORİSİNE GÖRE TAHMİN BAŞARISI")
print("=" * 90)
print(f"Doğrulama başlangıcı: {dogrulama_baslangici.date()}")
print(f"Doğrulama kaydı: {len(dogrulama):,}")
print("Sıralama ölçütü: MAE")
en_dusuk_ve_yuksekleri_yazdir("mağaza", magaza_sonuclari)
en_dusuk_ve_yuksekleri_yazdir("ürün kategorisi", kategori_sonuclari)


def mae_grafigi(metrikler, baslik, x_etiketi, dosya_adi, fig_yuksekligi):
    cizim_verisi = metrikler.sort_values("MAE", kind="mergesort")
    etiketler = cizim_verisi["Grup"].astype(str)
    fig, ax = plt.subplots(figsize=(11, fig_yuksekligi))
    ax.barh(etiketler, cizim_verisi["MAE"], color="#56B4E9")
    ax.set_title(baslik)
    ax.set_xlabel(x_etiketi)
    ax.set_ylabel("Mağaza" if "Mağaza" in baslik else "Ürün kategorisi")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    grafik_yolu = grafik_klasoru / dosya_adi
    fig.savefig(grafik_yolu, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"- {grafik_yolu}")


print("\nCSV sonuçları kaydedildi:")
print(f"- {magaza_csv}")
print(f"- {kategori_csv}")
print("\nMAE grafikleri kaydedildi:")
mae_grafigi(
    magaza_sonuclari,
    "Mağazalara Göre Ortalama Mutlak Hata (MAE)",
    "MAE (Ortalama Mutlak Hata)",
    "12_magazalara_gore_mae.png",
    12
)
mae_grafigi(
    kategori_sonuclari,
    "Ürün Kategorilerine Göre Ortalama Mutlak Hata (MAE)",
    "MAE (Ortalama Mutlak Hata)",
    "13_kategorilere_gore_mae.png",
    10
)
