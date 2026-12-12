
import pandas as pd
from pathlib import Path

# Proje klasörünü bul
ana_klasor = Path(__file__).resolve().parent.parent

# Satış verisini oku
satislar = pd.read_csv(ana_klasor / "data" / "train.csv")

# Tarih sütununu düzenle
satislar["date"] = pd.to_datetime(satislar["date"])

print("=" * 45)
print("SATIŞ VERİ SETİ İNCELEMESİ")
print("=" * 45)

# Veri setinin boyutu
print("\n1. Veri setinin boyutu:")
print("Satır ve sütun sayısı:", satislar.shape)

# İlk kayıtlar
print("\n2. İlk 5 kayıt:")
print(satislar.head())

# Sütun bilgileri
print("\n3. Sütun bilgileri:")
print(satislar.dtypes)

# Eksik değerler
print("\n4. Eksik değerler:")
print(satislar.isnull().sum())

# Tarih aralığı
print("\n5. Tarih aralığı:")
print("Başlangıç:", satislar["date"].min())
print("Bitiş:", satislar["date"].max())

# Mağaza ve kategori sayısı
print("\n6. Mağaza ve kategori bilgileri:")
print("Mağaza sayısı:", satislar["store_nbr"].nunique())
print("Ürün kategorisi:", satislar["family"].nunique())

# Satış istatistikleri
print("\n7. Satış istatistikleri:")
print(satislar["sales"].describe())

# Promosyon bilgileri
print("\n8. Promosyon istatistikleri:")
print(satislar["onpromotion"].describe())

print("\nVERİ İNCELEMESİ TAMAMLANDI.")
