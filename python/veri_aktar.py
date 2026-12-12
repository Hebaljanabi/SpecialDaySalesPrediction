import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text

# PostgreSQL bağlantısı
proje_ana_klasoru = Path(__file__).resolve().parents[1]
load_dotenv(proje_ana_klasoru / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is missing. Create the project .env file or set the "
        "DATABASE_URL environment variable."
    )

engine = create_engine(DATABASE_URL)

TABLO_SEMASI = "public"
TABLO_ADI = "satislar"
GECICI_TABLO_ADI = "_satislar_aktarim_gecici"
MEVCUT_ANAHTAR_TABLOSU = "_satislar_mevcut_anahtarlar"
ANAHTAR_SUTUNLARI = ("date", "store_nbr", "family")
PARCA_BOYUTU = 5_000


def aktar():
    csv_yolu = proje_ana_klasoru / "data" / "train.csv"
    csv_sutunlari = pd.read_csv(csv_yolu, nrows=0).columns.tolist()
    if len(csv_sutunlari) != len(set(csv_sutunlari)):
        raise ValueError("train.csv içinde yinelenen sütun adları bulundu.")

    hedef_tablo = (
        f'{engine.dialect.identifier_preparer.quote(TABLO_SEMASI)}.'
        f'{engine.dialect.identifier_preparer.quote(TABLO_ADI)}'
    )
    alinti = engine.dialect.identifier_preparer.quote
    secilen_sutunlar = ", ".join(
        f"incoming.{alinti(sutun)}" for sutun in csv_sutunlari
    )
    anahtar_sutunlari = ", ".join(
        alinti(sutun) for sutun in ANAHTAR_SUTUNLARI
    )
    anahtar_kosullari = " AND ".join(
        f"known.{alinti(sutun)} IS NOT DISTINCT FROM "
        f"incoming.{alinti(sutun)}"
        for sutun in ANAHTAR_SUTUNLARI
    )
    yeni_kayit_sorgusu = text(f"""
        SELECT {secilen_sutunlar}
        FROM pg_temp.{alinti(GECICI_TABLO_ADI)} AS incoming
        WHERE NOT EXISTS (
            SELECT 1
            FROM pg_temp.{alinti(MEVCUT_ANAHTAR_TABLOSU)} AS known
            WHERE {anahtar_kosullari}
        )
    """)

    toplam_okunan = 0
    toplam_eklenen = 0
    toplam_atlanan = 0

    # engine.begin() hata halinde tüm transaction'ı otomatik geri alır.
    with engine.begin() as connection:
        denetleyici = inspect(connection)
        if not denetleyici.has_table(TABLO_ADI, schema=TABLO_SEMASI):
            raise RuntimeError(
                f"{TABLO_SEMASI}.{TABLO_ADI} tablosu bulunamadı."
            )

        tablo_sutunlari = [
            sutun["name"]
            for sutun in denetleyici.get_columns(
                TABLO_ADI,
                schema=TABLO_SEMASI
            )
        ]
        if set(csv_sutunlari) != set(tablo_sutunlari):
            raise ValueError(
                "train.csv sütunları mevcut satislar tablosunun sütunlarıyla "
                "eşleşmiyor; tablo yapısı değiştirilmedi."
            )
        if not set(ANAHTAR_SUTUNLARI).issubset(csv_sutunlari):
            raise ValueError(
                "Tekrarlı kayıt kontrolü için gerekli anahtar sütunları eksik."
            )

        # Eşzamanlı aktarımların aynı anahtarları birlikte eklemesini önler.
        connection.exec_driver_sql(
            f"LOCK TABLE {hedef_tablo} IN SHARE ROW EXCLUSIVE MODE"
        )
        connection.exec_driver_sql(
            f"CREATE TEMP TABLE {alinti(GECICI_TABLO_ADI)} "
            f"(LIKE {hedef_tablo}) ON COMMIT DROP"
        )
        connection.exec_driver_sql(
            f"CREATE TEMP TABLE {alinti(MEVCUT_ANAHTAR_TABLOSU)} "
            f"ON COMMIT DROP AS SELECT {anahtar_sutunlari} "
            f"FROM {hedef_tablo}"
        )
        connection.exec_driver_sql(
            f"CREATE UNIQUE INDEX ON pg_temp."
            f"{alinti(MEVCUT_ANAHTAR_TABLOSU)} ({anahtar_sutunlari})"
        )

        for satislar in pd.read_csv(csv_yolu, chunksize=PARCA_BOYUTU):
            satislar["date"] = pd.to_datetime(satislar["date"], errors="raise")
            toplam_okunan += len(satislar)

            if satislar[list(ANAHTAR_SUTUNLARI)].isna().any().any():
                raise ValueError(
                    "Aktarılacak veride doğal anahtar sütunlarında boş değer var."
                )
            if satislar.duplicated(subset=list(ANAHTAR_SUTUNLARI)).any():
                raise ValueError(
                    "train.csv parçasında yinelenen date-store_nbr-family "
                    "anahtarı bulundu."
                )

            # Geçici tablo her parçada kullanılır; kalıcı tablo değişmez.
            satislar.to_sql(
                GECICI_TABLO_ADI,
                connection,
                if_exists="append",
                index=False,
                chunksize=1_000,
                method="multi"
            )
            yeni_kayitlar = pd.read_sql_query(
                yeni_kayit_sorgusu,
                connection
            )

            if not yeni_kayitlar.empty:
                yeni_kayitlar.to_sql(
                    TABLO_ADI,
                    connection,
                    schema=TABLO_SEMASI,
                    if_exists="append",
                    index=False,
                    chunksize=1_000,
                    method="multi"
                )

                yeni_kayitlar[list(ANAHTAR_SUTUNLARI)].to_sql(
                    MEVCUT_ANAHTAR_TABLOSU,
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=1_000,
                    method="multi"
                )

            toplam_eklenen += len(yeni_kayitlar)
            toplam_atlanan += len(satislar) - len(yeni_kayitlar)
            connection.exec_driver_sql(
                f"TRUNCATE TABLE pg_temp.{alinti(GECICI_TABLO_ADI)}"
            )

    print("Satış verisi aktarımı tamamlandı.")
    print(f"Okunan kayıt: {toplam_okunan:,}")
    print(f"Yeni eklenen kayıt: {toplam_eklenen:,}")
    print(f"Zaten bulunduğu için atlanan kayıt: {toplam_atlanan:,}")


if __name__ == "__main__":
    aktar()