from pathlib import Path
import sys

import pandas as pd

ana_klasor = Path(__file__).resolve().parent
if str(ana_klasor) not in sys.path:
    sys.path.insert(0, str(ana_klasor))

from veri_erisim import (
    magaza_verisini_oku,
    satis_verisini_oku,
    tatil_verisini_oku,
    veri_kaynagini_al
)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

veri_kaynagi = veri_kaynagini_al()
ham_veri = satis_verisini_oku(
    ["date", "store_nbr", "family", "onpromotion", "sales"],
    kaynak=veri_kaynagi
)

magazalar = magaza_verisini_oku(
    ["store_nbr", "city", "state"],
    kaynak=veri_kaynagi
)
magazalar["city_key"] = magazalar["city"].str.strip().str.casefold()
magazalar["state_key"] = magazalar["state"].str.strip().str.casefold()

tatiller = tatil_verisini_oku(
    ["date", "locale", "locale_name"],
    kaynak=veri_kaynagi
)
tatiller["locale_name_key"] = (
    tatiller["locale_name"].str.strip().str.casefold()
)

desteklenen_yereller = {"National", "Regional", "Local"}
bilinmeyen_yereller = set(tatiller["locale"].dropna()) - desteklenen_yereller
if bilinmeyen_yereller:
    raise ValueError(
        f"Tanınmayan tatil yerelleri bulundu: {sorted(bilinmeyen_yereller)}"
    )

magaza_numaralari = magazalar["store_nbr"].drop_duplicates()
ulusal_tarihler = tatiller.loc[
    tatiller["locale"] == "National", "date"
].drop_duplicates()
ulusal_tatil_eslesmeleri = pd.MultiIndex.from_product(
    [ulusal_tarihler, magaza_numaralari],
    names=["date", "store_nbr"]
).to_frame(index=False)

yerel_tatiller = tatiller.loc[
    tatiller["locale"] == "Local",
    ["date", "locale_name_key"]
].drop_duplicates()
yerel_tatil_eslesmeleri = yerel_tatiller.merge(
    magazalar[["store_nbr", "city_key"]],
    left_on="locale_name_key",
    right_on="city_key",
    how="inner"
)[["date", "store_nbr"]]

bolgesel_tatiller = tatiller.loc[
    tatiller["locale"] == "Regional",
    ["date", "locale_name_key"]
].drop_duplicates()
bolgesel_tatil_eslesmeleri = bolgesel_tatiller.merge(
    magazalar[["store_nbr", "state_key"]],
    left_on="locale_name_key",
    right_on="state_key",
    how="inner"
)[["date", "store_nbr"]]

tatil_eslesmeleri = pd.concat(
    [
        ulusal_tatil_eslesmeleri,
        yerel_tatil_eslesmeleri,
        bolgesel_tatil_eslesmeleri
    ],
    ignore_index=True
).drop_duplicates(["date", "store_nbr"])
tatil_eslesmeleri["is_holiday"] = True

ozellikli_veri = ham_veri.merge(
    magazalar[["store_nbr", "city", "state"]],
    on="store_nbr",
    how="left",
    validate="many_to_one"
)
ozellikli_veri = ozellikli_veri.merge(
    tatil_eslesmeleri,
    on=["date", "store_nbr"],
    how="left",
    validate="many_to_one"
)
ozellikli_veri["is_holiday"] = (
    ozellikli_veri["is_holiday"].fillna(False).astype(bool)
)
ozellikli_veri["year"] = ozellikli_veri["date"].dt.year
ozellikli_veri["month"] = ozellikli_veri["date"].dt.month
ozellikli_veri["day"] = ozellikli_veri["date"].dt.day
ozellikli_veri["day_of_week"] = ozellikli_veri["date"].dt.day_of_week

if len(ozellikli_veri) != len(ham_veri):
    raise ValueError("Birleştirme sırasında satış satırlarının sayısı değişti.")

ozellik_sutunlari = [
    "year",
    "month",
    "day",
    "day_of_week",
    "store_nbr",
    "family",
    "onpromotion",
    "is_holiday"
]
hedef_sutunu = "sales"
hazir_veri = ozellikli_veri[["date", *ozellik_sutunlari, hedef_sutunu]]

dogrulama_baslangici = pd.Timestamp("2017-05-16")
egitim_verisi = hazir_veri[
    hazir_veri["date"] < dogrulama_baslangici
].drop(columns="date")
dogrulama_verisi = hazir_veri[
    hazir_veri["date"] >= dogrulama_baslangici
].drop(columns="date")

print("=" * 55)
print("MODEL ÖZELLİKLERİNİN HAZIRLANMASI")
print("=" * 55)
print(f"Özellik sütunları: {', '.join(ozellik_sutunlari)}")
print(f"Hedef sütunu (özelliklerden ayrı): {hedef_sutunu}")
print(f"Veri kaynağı: {veri_kaynagi}")
print(f"Birleştirme öncesi satış satırı: {len(ham_veri):,}")
print(f"Birleştirme sonrası satış satırı: {len(ozellikli_veri):,}")
print("Haftanın günü kodlaması: Pazartesi=0, Pazar=6")

for grup_adi, grup_verisi in [
    ("Eğitim", egitim_verisi),
    ("Doğrulama", dogrulama_verisi)
]:
    print(f"\n{grup_adi} verisi")
    print(f"Satır sayısı: {len(grup_verisi):,}")
    print("Sütunlar:", ", ".join(grup_verisi.columns))
    print("Eksik değer sayıları:")
    for sutun, eksik_sayi in grup_verisi.isna().sum().items():
        print(f"- {sutun}: {eksik_sayi:,}")
