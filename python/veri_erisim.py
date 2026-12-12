import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError


PROJE_KLASORU = Path(__file__).resolve().parent.parent
load_dotenv(PROJE_KLASORU / ".env")

_ENGINE = None
_SATIS_SUTUNLARI = {
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
}
_MAGAZA_SUTUNLARI = {"store_nbr", "city", "state"}
_TATIL_SUTUNLARI = {"date", "locale", "locale_name"}
_SATIS_KAYNAK_SIRASI = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
]
_MAGAZA_KAYNAK_SIRASI = [
    "store_nbr",
    "city",
    "state"
]
_TATIL_KAYNAK_SIRASI = ["date", "locale", "locale_name"]


def veri_kaynagini_al(kaynak=None):
    secilen_kaynak = (
        kaynak if kaynak is not None else os.getenv("DATA_SOURCE", "csv")
    ).strip().lower()
    if secilen_kaynak not in {"csv", "postgresql"}:
        raise ValueError(
            "DATA_SOURCE yalnızca 'csv' veya 'postgresql' olabilir."
        )
    return secilen_kaynak


def _engine_al():
    global _ENGINE
    if _ENGINE is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError(
                "PostgreSQL kaynağı seçildi ancak DATABASE_URL bulunamadı. "
                "Proje klasöründeki .env dosyasını yapılandırın."
            )
        _ENGINE = create_engine(database_url)
    return _ENGINE


def _sutunlari_dogrula(sutunlar, izinli_sutunlar, tablo_adi):
    if not sutunlar or len(sutunlar) != len(set(sutunlar)):
        raise ValueError(f"{tablo_adi} için geçersiz sütun listesi.")
    bilinmeyenler = set(sutunlar) - izinli_sutunlar
    if bilinmeyenler:
        raise ValueError(
            f"{tablo_adi} için desteklenmeyen sütunlar: "
            f"{sorted(bilinmeyenler)}"
        )


def _kaynak_sutun_sirasi(sutunlar, kaynak_sirasi):
    return [sutun for sutun in kaynak_sirasi if sutun in sutunlar]


def _postgresql_oku(sorgu):
    try:
        with _engine_al().connect() as connection:
            return pd.read_sql_query(text(sorgu), connection)
    except SQLAlchemyError as hata:
        raise RuntimeError(
            "PostgreSQL verisi okunamadı. DATABASE_URL ve kaynak tablo "
            "şemalarını kontrol edin."
        ) from hata


def satis_verisini_oku(sutunlar, kaynak=None):
    _sutunlari_dogrula(sutunlar, _SATIS_SUTUNLARI, "satislar")
    if veri_kaynagini_al(kaynak) == "csv":
        veri = pd.read_csv(
            PROJE_KLASORU / "data" / "train.csv",
            usecols=sutunlar
        )
    else:
        secilen_sutunlar = ", ".join(
            f'"{sutun}"'
            for sutun in _kaynak_sutun_sirasi(
                sutunlar,
                _SATIS_KAYNAK_SIRASI
            )
        )
        veri = _postgresql_oku(
            f"SELECT {secilen_sutunlar} "
            "FROM public.satislar ORDER BY id"
        )

    if "date" in veri.columns:
        veri["date"] = pd.to_datetime(veri["date"])
    return veri


def magaza_verisini_oku(sutunlar, kaynak=None):
    _sutunlari_dogrula(sutunlar, _MAGAZA_SUTUNLARI, "magazalar")
    if veri_kaynagini_al(kaynak) == "csv":
        return pd.read_csv(
            PROJE_KLASORU / "data" / "stores.csv",
            usecols=sutunlar
        )

    secilen_sutunlar = ", ".join(
        f'"{sutun}"'
        for sutun in _kaynak_sutun_sirasi(
            sutunlar,
            _MAGAZA_KAYNAK_SIRASI
        )
    )
    return _postgresql_oku(
        f"SELECT {secilen_sutunlar} "
        "FROM public.magazalar ORDER BY store_nbr"
    )


def tatil_verisini_oku(sutunlar, kaynak=None):
    _sutunlari_dogrula(sutunlar, _TATIL_SUTUNLARI, "tatil_etkinlikleri")
    if veri_kaynagini_al(kaynak) == "csv":
        tatiller = pd.read_csv(
            PROJE_KLASORU / "data" / "holidays_events.csv",
            usecols=sutunlar
        )
    else:
        secilen_sutunlar = ", ".join(
            f'"{sutun}"'
            for sutun in _kaynak_sutun_sirasi(
                sutunlar,
                _TATIL_KAYNAK_SIRASI
            )
        )
        tatiller = _postgresql_oku(
            f"SELECT {secilen_sutunlar} "
            "FROM public.tatil_etkinlikleri "
            "ORDER BY date, type, locale, locale_name, description, transferred"
        )

    if "date" in tatiller.columns:
        tatiller["date"] = pd.to_datetime(tatiller["date"])
    return tatiller
