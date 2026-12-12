from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ana_klasor = Path(__file__).resolve().parent
proje_ana_klasoru = Path(__file__).resolve().parent.parent
grafik_klasoru = proje_ana_klasoru / "grafikler"
grafik_klasoru.mkdir(parents=True, exist_ok=True)

# Model v2 tahminleri kaydetmediği için aynı betiği değiştirmeden çalıştır.
with redirect_stdout(StringIO()):
    model_sonucu = runpy.run_path(
        str(ana_klasor / "model_egitimi_v2.py")
    )

dogrulama = model_sonucu["dogrulama_verisi"][
    ["date", "sales"]
].copy().reset_index(drop=True)
tahminler = np.asarray(model_sonucu["tahminler"])

if len(dogrulama) != len(tahminler):
    raise ValueError("Tahmin ve doğrulama satırlarının sayısı eşleşmiyor.")
if not np.isfinite(tahminler).all():
    raise ValueError("Model tahminlerinde sonlu olmayan değer bulundu.")
gercek_satislar = dogrulama["sales"].to_numpy()
yeniden_hesaplanan_mae = np.abs(gercek_satislar - tahminler).mean()
yeniden_hesaplanan_wape = (
    np.abs(gercek_satislar - tahminler).sum()
    / np.abs(gercek_satislar).sum()
    * 100
)
if not np.isclose(yeniden_hesaplanan_mae, model_sonucu["mae"]):
    raise ValueError("Gerçek satışlar tahmin sonuçlarıyla eşleşmiyor (MAE).")
if not np.isclose(yeniden_hesaplanan_wape, model_sonucu["wape"]):
    raise ValueError("Gerçek satışlar tahmin sonuçlarıyla eşleşmiyor (WAPE).")
del model_sonucu

# Günlük toplamlar, zaman serisi grafiğini okunabilir tutar.
gunluk_karsilastirma = (
    dogrulama.assign(tahmin=tahminler)
    .groupby("date", as_index=False)
    .agg(gercek_satis=("sales", "sum"), tahmin_satis=("tahmin", "sum"))
)

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(
    gunluk_karsilastirma["date"],
    gunluk_karsilastirma["gercek_satis"],
    label="Gerçek satış",
    linewidth=2
)
ax.plot(
    gunluk_karsilastirma["date"],
    gunluk_karsilastirma["tahmin_satis"],
    label="Tahmin edilen satış",
    linewidth=2
)
ax.set_title("Doğrulama Döneminde Günlük Gerçek ve Tahmin Satışları")
ax.set_xlabel("Tarih")
ax.set_ylabel("Günlük toplam satış")
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(
    grafik_klasoru / "04_gercek_tahmin_gunluk.png",
    dpi=180,
    bbox_inches="tight"
)
plt.close(fig)

# Kutu grafiği, gerçek ve tahmin dağılımlarının medyan ve yayılımını karşılaştırır.
fig, ax = plt.subplots(figsize=(8, 6))
ax.boxplot(
    [dogrulama["sales"].to_numpy(), tahminler],
    tick_labels=["Gerçek satış", "Tahmin edilen satış"],
    showfliers=False
)
ax.set_title("Gerçek ve Tahmin Edilen Satışların Dağılımı")
ax.set_ylabel("Satış")
ax.grid(axis="y", alpha=0.3)
ax.text(
    0.02,
    0.98,
    "Aykırı değerler okunabilirlik için gösterilmemiştir.",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=9
)
fig.tight_layout()
fig.savefig(
    grafik_klasoru / "05_satis_dagilim_karsilastirma.png",
    dpi=180,
    bbox_inches="tight"
)
plt.close(fig)

# Hata, tahmin edilen satış eksi gerçek satış olarak tanımlanır.
hatalar = tahminler - gercek_satislar
alt_yuzdelik, ust_yuzdelik = np.quantile(hatalar, [0.01, 0.99])
merkez_hatalar = hatalar[
    (hatalar >= alt_yuzdelik) & (hatalar <= ust_yuzdelik)
]
fig, (ax_tumu, ax_merkez) = plt.subplots(1, 2, figsize=(14, 5))
for ax, degerler in [
    (ax_tumu, hatalar),
    (ax_merkez, merkez_hatalar)
]:
    ax.hist(degerler, bins=60, color="steelblue", edgecolor="white")
    ax.axvline(
        0,
        color="darkred",
        linestyle="--",
        linewidth=1.5,
        label="Sıfır hata"
    )
    ax.set_xlabel("Tahmin hatası (tahmin - gerçek)")
    ax.set_ylabel("Kayıt sayısı")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

ax_tumu.set_title("Tüm hatalar")
ax_merkez.set_title("Merkez %98 (1.–99. yüzdelikler)")
fig.suptitle("Tahmin Hatalarının Dağılımı")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(
    grafik_klasoru / "06_tahmin_hata_dagilimi.png",
    dpi=180,
    bbox_inches="tight"
)
plt.close(fig)

print("Grafikler başarıyla kaydedildi:")
print(f"- {grafik_klasoru / '04_gercek_tahmin_gunluk.png'}")
print(f"- {grafik_klasoru / '05_satis_dagilim_karsilastirma.png'}")
print(f"- {grafik_klasoru / '06_tahmin_hata_dagilimi.png'}")
print(f"Karşılaştırılan doğrulama satırı: {len(dogrulama):,}")
