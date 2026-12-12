
import pandas as pd
from pathlib import Path

# Proje klasörünü bul
ana_klasor = Path(__file__).resolve().parent.parent

# Özel günleri oku
ozel_gunler = pd.read_csv(
    ana_klasor / "data" / "holidays_events.csv"
)

ozel_gunler["date"] = pd.to_datetime(ozel_gunler["date"])

print("=" * 45)
print("ÖZEL GÜNLERİN İNCELENMESİ")
print("=" * 45)

# Özel gün türleri
print("\n1. Özel gün türleri:")
print(ozel_gunler["type"].value_counts())

# Bölgelere göre özel günler
print("\n2. Bölgelere göre özel günler:")
print(ozel_gunler["locale"].value_counts())

# En sık görülen özel günler
print("\n3. En sık görülen 20 özel gün:")
print(ozel_gunler["description"].value_counts().head(20))

# İlk 10 özel gün kaydı
print("\n4. Özel gün örnekleri:")
print(ozel_gunler[
    ["date", "type", "locale", "locale_name", "description"]
].head(10).to_string(index=False))

# Tarih aralığı
print("\n5. Tarih aralığı:")
print("Başlangıç:", ozel_gunler["date"].min())
print("Bitiş:", ozel_gunler["date"].max())

# Eksik değerler
print("\n6. Eksik değerler:")
print(ozel_gunler.isnull().sum())

print("\nÖZEL GÜN İNCELEMESİ TAMAMLANDI.")
