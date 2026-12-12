import os
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import MetaData, Table, create_engine, inspect, text
from sqlalchemy.dialects.postgresql import insert


PROJE_KLASORU = Path(__file__).resolve().parent.parent
load_dotenv(PROJE_KLASORU / ".env")

TABLO_ADI = "model_tahminleri"
BENZERSIZ_KISIT = "uq_model_tahminleri_run_key"
BATCH_SIZE = 2_000
GEREKLI_SUTUNLAR = {
    "date",
    "store_nbr",
    "family",
    "sales"
}


def _tahmin_kayitlarini_hazirla(
    dogrulama_verisi,
    tahminler,
    run_id,
    model_version
):
    eksik_sutunlar = GEREKLI_SUTUNLAR - set(dogrulama_verisi.columns)
    if eksik_sutunlar:
        raise ValueError(
            f"Doğrulama verisinde gerekli sütunlar eksik: "
            f"{sorted(eksik_sutunlar)}"
        )
    if not model_version or not model_version.strip():
        raise ValueError("model_version boş olamaz.")

    run_uuid = UUID(str(run_id))
    tahminler = np.asarray(tahminler)
    if len(dogrulama_verisi) != len(tahminler):
        raise ValueError(
            "Tahmin ve doğrulama satırlarının sayısı eşleşmiyor."
        )

    actual_sales = pd.to_numeric(
        dogrulama_verisi["sales"],
        errors="raise"
    ).to_numpy(dtype=np.float64)
    predicted_sales = pd.to_numeric(
        pd.Series(tahminler),
        errors="raise"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(actual_sales).all():
        raise ValueError("Gerçek satış değerlerinde NULL veya geçersiz sayı var.")
    if not np.isfinite(predicted_sales).all():
        raise ValueError("Tahminlerde NULL veya geçersiz sayı var.")

    kayitlar = pd.DataFrame({
        "run_id": run_uuid,
        "date": pd.to_datetime(dogrulama_verisi["date"]).dt.date,
        "store_nbr": pd.to_numeric(
            dogrulama_verisi["store_nbr"],
            errors="raise"
        ).astype("int64"),
        "family": dogrulama_verisi["family"].astype(str),
        "actual_sales": actual_sales,
        "predicted_sales": predicted_sales,
        "model_version": model_version.strip()
    })
    if kayitlar.isna().any().any():
        raise ValueError("Tahmin kayıtlarında NULL alan bulundu.")
    if kayitlar.duplicated(
        ["run_id", "date", "store_nbr", "family"]
    ).any():
        raise ValueError(
            "Aynı run_id, tarih, mağaza ve kategori için birden fazla tahmin var."
        )

    expected = {
        (
            row.run_id,
            row.date,
            int(row.store_nbr),
            row.family,
            float(row.actual_sales),
            float(row.predicted_sales),
            row.model_version
        )
        for row in kayitlar.itertuples(index=False)
    }
    return run_uuid, kayitlar, expected


def tahminleri_kaydet(
    dogrulama_verisi,
    tahminler,
    run_id,
    model_version="v2"
):
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "Tahminleri kaydetmek için DATABASE_URL ayarlı olmalıdır."
        )

    run_uuid, kayitlar, beklenen_satirlar = _tahmin_kayitlarini_hazirla(
        dogrulama_verisi,
        tahminler,
        run_id,
        model_version
    )
    engine = create_engine(database_url)

    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(f"""
                CREATE TABLE IF NOT EXISTS public.{TABLO_ADI} (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    run_id UUID NOT NULL,
                    date DATE NOT NULL,
                    store_nbr INTEGER NOT NULL,
                    family TEXT NOT NULL,
                    actual_sales DOUBLE PRECISION NOT NULL,
                    predicted_sales DOUBLE PRECISION NOT NULL,
                    model_version TEXT NOT NULL,
                    created_at TIMESTAMP WITH TIME ZONE
                        NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT {BENZERSIZ_KISIT} UNIQUE (
                        run_id, date, store_nbr, family
                    )
                )
            """)

            denetleyici = inspect(connection)
            sutunlar = {
                column["name"]
                for column in denetleyici.get_columns(
                    TABLO_ADI,
                    schema="public"
                )
            }
            beklenen_sutunlar = {
                "id",
                "run_id",
                "date",
                "store_nbr",
                "family",
                "actual_sales",
                "predicted_sales",
                "model_version",
                "created_at"
            }
            if not beklenen_sutunlar.issubset(sutunlar):
                raise RuntimeError(
                    "Mevcut public.model_tahminleri şeması beklenen "
                    "sütunları içermiyor; tablo değiştirilmedi."
                )

            metadata = MetaData()
            tahmin_tablosu = Table(
                TABLO_ADI,
                metadata,
                schema="public",
                autoload_with=connection
            )
            eklenen_sayi = 0
            kayitlar = kayitlar.to_dict(orient="records")
            for baslangic in range(0, len(kayitlar), BATCH_SIZE):
                batch = kayitlar[baslangic:baslangic + BATCH_SIZE]
                eklenen_sayi += len(connection.execute(
                    insert(tahmin_tablosu)
                    .values(batch)
                    .on_conflict_do_nothing(
                        constraint=BENZERSIZ_KISIT
                    )
                    .returning(tahmin_tablosu.c.id)
                ).fetchall())

            mevcut = connection.execute(
                text(f"""
                    SELECT run_id, date, store_nbr, family,
                           actual_sales, predicted_sales, model_version
                    FROM public.{TABLO_ADI}
                    WHERE run_id = :run_id
                """),
                {"run_id": run_uuid}
            ).all()
            bulunan_satirlar = {
                (
                    row.run_id,
                    row.date,
                    int(row.store_nbr),
                    row.family,
                    float(row.actual_sales),
                    float(row.predicted_sales),
                    row.model_version
                )
                for row in mevcut
            }
            if bulunan_satirlar != beklenen_satirlar:
                raise RuntimeError(
                    "Run ID altındaki kayıtlar mevcut tahminlerle "
                    "eşleşmiyor; transaction geri alındı."
                )

            null_sayisi = connection.execute(text(f"""
                SELECT COUNT(*)
                FROM public.{TABLO_ADI}
                WHERE run_id = :run_id
                  AND (actual_sales IS NULL OR predicted_sales IS NULL)
            """), {"run_id": run_uuid}).scalar_one()
            if null_sayisi:
                raise RuntimeError(
                    "Kaydedilen tahminlerde NULL gerçek/tahmin değeri bulundu."
                )

        return {
            "run_id": str(run_uuid),
            "expected_count": len(beklenen_satirlar),
            "inserted_count": eklenen_sayi,
            "already_present_count": len(beklenen_satirlar) - eklenen_sayi
        }
    finally:
        engine.dispose()
