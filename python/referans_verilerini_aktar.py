import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import MetaData, Table, create_engine, inspect, text
from sqlalchemy.dialects.postgresql import insert


proje_ana_klasoru = Path(__file__).resolve().parents[1]
load_dotenv(proje_ana_klasoru / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL bulunamadı. Proje klasöründe .env dosyasını "
        "yapılandırın."
    )

engine = create_engine(DATABASE_URL)

MAGAZA_SUTUNLARI = ["store_nbr", "city", "state", "type", "cluster"]
TATIL_SUTUNLARI = [
    "date",
    "type",
    "locale",
    "locale_name",
    "description",
    "transferred"
]
TATIL_ANAHTAR_SUTUNLARI = TATIL_SUTUNLARI.copy()


def csv_kayitlarini_hazirla():
    magazalar = pd.read_csv(
        proje_ana_klasoru / "data" / "stores.csv",
        usecols=MAGAZA_SUTUNLARI
    )
    tatiller = pd.read_csv(
        proje_ana_klasoru / "data" / "holidays_events.csv",
        usecols=TATIL_SUTUNLARI,
        parse_dates=["date"]
    )

    if magazalar.isna().any().any() or tatiller.isna().any().any():
        raise ValueError("Kaynak CSV dosyalarında boş alan bulundu.")
    if magazalar["store_nbr"].duplicated().any():
        raise ValueError("stores.csv içinde yinelenen store_nbr bulundu.")
    if tatiller.duplicated(TATIL_ANAHTAR_SUTUNLARI).any():
        raise ValueError("holidays_events.csv içinde yinelenen kayıt bulundu.")

    magaza_kayitlari = [
        {
            "store_nbr": int(row.store_nbr),
            "city": str(row.city),
            "state": str(row.state),
            "type": str(row.type),
            "cluster": int(row.cluster)
        }
        for row in magazalar.itertuples(index=False)
    ]
    tatil_kayitlari = [
        {
            "date": row.date.date(),
            "type": str(row.type),
            "locale": str(row.locale),
            "locale_name": str(row.locale_name),
            "description": str(row.description),
            "transferred": bool(row.transferred)
        }
        for row in tatiller.itertuples(index=False)
    ]
    return magazalar, tatiller, magaza_kayitlari, tatil_kayitlari


def tablo_yapilarini_dogrula(connection):
    connection.exec_driver_sql("""
        CREATE TABLE IF NOT EXISTS public.magazalar (
            store_nbr INTEGER PRIMARY KEY,
            city TEXT NOT NULL,
            state TEXT NOT NULL,
            type TEXT NOT NULL,
            cluster INTEGER NOT NULL
        )
    """)
    connection.exec_driver_sql("""
        CREATE TABLE IF NOT EXISTS public.tatil_etkinlikleri (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            date DATE NOT NULL,
            type TEXT NOT NULL,
            locale TEXT NOT NULL,
            locale_name TEXT NOT NULL,
            description TEXT NOT NULL,
            transferred BOOLEAN NOT NULL,
            CONSTRAINT uq_tatil_etkinlikleri_kayit UNIQUE (
                date, type, locale, locale_name, description, transferred
            )
        )
    """)

    denetleyici = inspect(connection)
    magaza_sutunlari = {
        column["name"]
        for column in denetleyici.get_columns("magazalar", schema="public")
    }
    tatil_sutunlari = {
        column["name"]
        for column in denetleyici.get_columns(
            "tatil_etkinlikleri",
            schema="public"
        )
    }
    if not set(MAGAZA_SUTUNLARI).issubset(magaza_sutunlari):
        raise RuntimeError(
            "Mevcut public.magazalar tablosunun sütunları beklenen yapıyla "
            "uyuşmuyor; mevcut tablo değiştirilmedi."
        )
    if not set(TATIL_SUTUNLARI).issubset(tatil_sutunlari):
        raise RuntimeError(
            "Mevcut public.tatil_etkinlikleri tablosunun sütunları beklenen "
            "yapıyla uyuşmuyor; mevcut tablo değiştirilmedi."
        )

    magaza_pk = denetleyici.get_pk_constraint(
        "magazalar",
        schema="public"
    ).get("constrained_columns")
    if magaza_pk != ["store_nbr"]:
        raise RuntimeError(
            "public.magazalar tablosunda store_nbr Primary Key olmalıdır."
        )

    benzersiz_kisitlar = denetleyici.get_unique_constraints(
        "tatil_etkinlikleri",
        schema="public"
    )
    tatil_anahtari_var = any(
        set(constraint.get("column_names") or []) == set(TATIL_ANAHTAR_SUTUNLARI)
        for constraint in benzersiz_kisitlar
    )
    if not tatil_anahtari_var:
        raise RuntimeError(
            "public.tatil_etkinlikleri tablosunda etkinlik alanlarını "
            "tekilleştiren benzersiz kısıt bulunamadı."
        )


def csv_kayitlarini_kontrol_et(connection, csv_magazalar, csv_tatiller):
    db_magazalar = pd.read_sql_query(
        text("""
            SELECT store_nbr, city, state, type, cluster
            FROM public.magazalar
        """),
        connection
    )
    db_tatiller = pd.read_sql_query(
        text("""
            SELECT date, type, locale, locale_name, description, transferred
            FROM public.tatil_etkinlikleri
        """),
        connection
    )

    csv_magaza_anahtarlari = {
        (int(row.store_nbr), str(row.city), str(row.state), str(row.type), int(row.cluster))
        for row in csv_magazalar.itertuples(index=False)
    }
    db_magaza_anahtarlari = {
        (int(row.store_nbr), str(row.city), str(row.state), str(row.type), int(row.cluster))
        for row in db_magazalar.itertuples(index=False)
    }
    csv_tatil_anahtarlari = {
        (
            pd.Timestamp(row.date).date(),
            str(row.type),
            str(row.locale),
            str(row.locale_name),
            str(row.description),
            bool(row.transferred)
        )
        for row in csv_tatiller.itertuples(index=False)
    }
    db_tatil_anahtarlari = {
        (
            pd.Timestamp(row.date).date(),
            str(row.type),
            str(row.locale),
            str(row.locale_name),
            str(row.description),
            bool(row.transferred)
        )
        for row in db_tatiller.itertuples(index=False)
    }

    eksik_magazalar = csv_magaza_anahtarlari - db_magaza_anahtarlari
    eksik_tatiller = csv_tatil_anahtarlari - db_tatil_anahtarlari
    if eksik_magazalar or eksik_tatiller:
        raise RuntimeError(
            "Aktarım doğrulaması başarısız: CSV kaynak kayıtlarının tamamı "
            "veritabanında bulunamadı."
        )

    tekrar_magaza_sayisi = connection.execute(text("""
        SELECT COUNT(*)
        FROM (
            SELECT store_nbr
            FROM public.magazalar
            GROUP BY store_nbr
            HAVING COUNT(*) > 1
        ) AS duplicates
    """)).scalar_one()
    tekrar_tatil_sayisi = connection.execute(text("""
        SELECT COUNT(*)
        FROM (
            SELECT date, type, locale, locale_name, description, transferred
            FROM public.tatil_etkinlikleri
            GROUP BY date, type, locale, locale_name, description, transferred
            HAVING COUNT(*) > 1
        ) AS duplicates
    """)).scalar_one()
    if tekrar_magaza_sayisi or tekrar_tatil_sayisi:
        raise RuntimeError(
            "Aktarım doğrulaması başarısız: veritabanında yinelenen "
            "mağaza veya etkinlik anahtarı bulundu."
        )


def aktar():
    (
        csv_magazalar,
        csv_tatiller,
        magaza_kayitlari,
        tatil_kayitlari
    ) = csv_kayitlarini_hazirla()

    with engine.begin() as connection:
        tablo_yapilarini_dogrula(connection)
        metadata = MetaData()
        magazalar = Table(
            "magazalar",
            metadata,
            schema="public",
            autoload_with=connection
        )
        tatil_etkinlikleri = Table(
            "tatil_etkinlikleri",
            metadata,
            schema="public",
            autoload_with=connection
        )

        eklenen_magaza = connection.execute(
            insert(magazalar)
            .values(magaza_kayitlari)
            .on_conflict_do_nothing(index_elements=["store_nbr"])
            .returning(magazalar.c.store_nbr)
        ).fetchall()
        eklenen_tatil = connection.execute(
            insert(tatil_etkinlikleri)
            .values(tatil_kayitlari)
            .on_conflict_do_nothing(
                constraint="uq_tatil_etkinlikleri_kayit"
            )
            .returning(tatil_etkinlikleri.c.id)
        ).fetchall()

        csv_kayitlarini_kontrol_et(
            connection,
            csv_magazalar,
            csv_tatiller
        )

        magaza_sayisi = connection.execute(text(
            "SELECT COUNT(*) FROM public.magazalar"
        )).scalar_one()
        tatil_sayisi = connection.execute(text(
            "SELECT COUNT(*) FROM public.tatil_etkinlikleri"
        )).scalar_one()
        ilk_magazalar = pd.read_sql_query(text("""
            SELECT store_nbr, city, state, type, cluster
            FROM public.magazalar
            ORDER BY store_nbr
            LIMIT 5
        """), connection)
        ilk_tatiller = pd.read_sql_query(text("""
            SELECT date, type, locale, locale_name, description, transferred
            FROM public.tatil_etkinlikleri
            ORDER BY date, type, locale, locale_name, description
            LIMIT 5
        """), connection)

    print("Referans verileri aktarımı ve doğrulaması başarılı.")
    print("\nMağazalar")
    print(f"CSV kayıt sayısı: {len(csv_magazalar):,}")
    print(f"Veritabanı kayıt sayısı: {magaza_sayisi:,}")
    print(f"Bu çalıştırmada eklenen: {len(eklenen_magaza):,}")
    print("CSV kaynak kayıtları veritabanında mevcut; yinelenen anahtar yok.")
    print(ilk_magazalar.to_string(index=False))

    print("\nTatil ve etkinlikler")
    print(f"CSV kayıt sayısı: {len(csv_tatiller):,}")
    print(f"Veritabanı kayıt sayısı: {tatil_sayisi:,}")
    print(f"Bu çalıştırmada eklenen: {len(eklenen_tatil):,}")
    print("CSV kaynak kayıtları veritabanında mevcut; yinelenen anahtar yok.")
    print(ilk_tatiller.to_string(index=False))


if __name__ == "__main__":
    try:
        aktar()
    finally:
        engine.dispose()
