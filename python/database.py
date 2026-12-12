import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL bulunamadı. Proje klasöründe .env dosyası oluşturup "
        "PostgreSQL bağlantı adresini tanımlayın."
    )

engine = create_engine(DATABASE_URL)

try:
    with engine.connect() as connection:
        kayit_sayisi = connection.execute(
            text("SELECT COUNT(*) FROM public.satislar")
        ).scalar_one()
    print("PostgreSQL bağlantısı başarılı.")
    print(f"public.satislar toplam kayıt sayısı: {kayit_sayisi:,}")
except SQLAlchemyError as hata:
    print("PostgreSQL bağlantısı veya public.satislar sorgusu başarısız oldu.")
    print(f"Ayrıntı: {hata}")
    raise SystemExit(1) from hata
finally:
    engine.dispose()