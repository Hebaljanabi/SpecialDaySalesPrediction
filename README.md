# Özel Günlerde Perakende Satış Tahmini

## 1. Proje Başlığı ve Kısa Açıklama

**SpecialDaySalesPrediction**, Corporación Favorita mağazalarının günlük satışlarını inceleyen ve mağaza-ürün kategorisi düzeyinde satış tahmini yapan bir veri analizi ve makine öğrenmesi projesidir. Çalışma; temel bir tahmin yöntemini, ilk model sürümünü ve geçmiş satış özellikleri eklenmiş ikinci sürümü aynı zaman bazlı doğrulama aralığında karşılaştırır.

## 2. Projenin Amacı

Projenin amacı, satış verilerindeki zaman, mağaza, ürün kategorisi, promosyon ve özel gün bilgilerini kullanarak günlük satışları tahmin etmek; Baseline, V1 ve V2 yöntemlerinin tahmin performanslarını ortak bir doğrulama dönemi üzerinden karşılaştırmaktır. Özel günlerle satışlar arasındaki gözlenen ilişkiler betimleyici niteliktedir; tek başına nedensellik göstermez.

## 3. Kullanılan Teknolojiler

- **Python** — veri işleme, analiz ve modelleme
- **Pandas, NumPy** — tablo ve sayısal işlemler
- **Matplotlib** — grafik üretimi
- **scikit-learn** — `HistGradientBoostingRegressor`
- **PostgreSQL, SQLAlchemy, psycopg** — isteğe bağlı veritabanı kaynağı ve aktarım
- **python-dotenv** — yerel `.env` dosyasından yapılandırma okuma

Bağımlılıklar [requirements.txt](requirements.txt) dosyasında listelenmiştir.

## 4. Proje Klasör Yapısı

```text
SpecialDaySalesPrediction/
├── data/
│   ├── holidays_events.csv
│   ├── sample_submission.csv
│   ├── stores.csv
│   ├── test.csv
│   └── train.csv                 # Kaggle'dan edinilip yerel olarak eklenir
├── grafikler/                    # Üretilmiş PNG grafikler
├── python/                       # Analiz, model ve veri aktarım betikleri
├── sonuclar/                     # Metrikler, tahminler ve analiz CSV'leri
├── .env.example                  # PostgreSQL için örnek yapılandırma
├── requirements.txt
└── README.md
```

Başlıca model ve veri betikleri: `python/basit_tahmin.py`, `python/model_egitimi.py`, `python/model_egitimi_v2.py`, `python/ozellik_hazirlama.py`, `python/gecikmeli_ozellikler.py` ve `python/veri_erisim.py`.

## 5. Veri Setinin Açıklaması

Proje, Kaggle'daki [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data) yarışmasının CSV veri yapısını kullanır:

- **`data/train.csv`** — `date`, `store_nbr`, `family`, `onpromotion` ve `sales` sütunlarını içeren tarih, mağaza, ürün kategorisi, promosyon ve gerçek satış kayıtları. Baseline ve model betiklerinin gereksinim duyduğu dosyadır; GitHub deposuna yüklenmez.
- **`data/stores.csv`** — mağazaların şehir, eyalet ve diğer mağaza bilgileri.
- **`data/holidays_events.csv`** — tatil ve etkinlik bilgileri.
- **`data/test.csv`** ve **`data/sample_submission.csv`** — depoda bulunan yarışma dosyaları; mevcut eğitim ve doğrulama akışında kullanılmaz.

### `train.csv` dosyasını edinme

1. Kaggle yarışması sayfasına giriş yapın ve veri indirme koşullarını kabul edin.
2. Yarışmanın **Data** bölümünden veri arşivini indirin.
3. Arşivden `train.csv` dosyasını çıkarın.
4. Dosyayı proje içindeki `data` klasörüne, dosya adını değiştirmeden `data/train.csv` konumuna yerleştirin.

Model komutları bu konumu bekler. Dosya eksikse CSV tabanlı eğitim ve tahmin betikleri çalışamaz.

## 6. Modelin Çalışma Yöntemi

1. Satış kayıtları mağaza ve tatil verileriyle birleştirilir. Ulusal tatiller tüm mağazalarla; bölgesel ve yerel tatiller ise mağazaların eyalet ve şehir bilgileriyle eşleştirilir.
2. Temel özelliklere yıl, ay, gün, haftanın günü, mağaza numarası, ürün kategorisi (`family`), promosyon (`onpromotion`) ve tatil göstergesi eklenir. Tahmin hedefi `sales` sütunudur ve özelliklerden ayrı tutulur.
3. Zaman sırası korunarak **2017-05-16** tarihinden önceki kayıtlar eğitim, bu tarih ve sonrası doğrulama için kullanılır.
4. **Baseline**, aynı mağaza ve ürün kategorisinin yedi gün önceki satışını tahmin olarak kullanır.
5. **V1**, temel özelliklerle `HistGradientBoostingRegressor` modelini eğitir.
6. **V2**, V1'in temel özelliklerine aynı mağaza ve kategori için 7, 14 ve 28 günlük satış gecikmelerini ve önceki 7 günlük hareketli satış ortalamasını ekler. Hareketli ortalama mevcut günü dışarıda bırakır.

## 7. Baseline, V1 ve V2 Performans Karşılaştırması

Aşağıdaki sonuçlar `2017-05-16`–`2017-08-15` doğrulama dönemi için, `sonuclar/model_karsilastirma.csv` dosyasında kayıtlı değerlerdir. Değerler dört ondalık basamakla gösterilmiştir.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Baseline (7 gün önceki satış) | 87.3813 | 334.3590 | %18.2165 |
| HistGradientBoosting V1 | 117.1799 | 340.1509 | %24.4286 |
| HistGradientBoosting V2 | 62.9269 | 230.2018 | %13.1184 |

MAE ortalama mutlak hatayı, RMSE kare hata ortalamasının karekökünü, WAPE ise toplam mutlak hatanın gerçek satışların mutlak toplamına oranını yüzde olarak ifade eder. Bu ölçütlerde daha düşük değer, bu doğrulama verisinde daha düşük tahmin hatasına karşılık gelir.

## 8. Kurulum Adımları

Komutları proje ana klasöründe Windows PowerShell ile çalıştırın:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CSV tabanlı akışı çalıştırmadan önce `data/train.csv` dosyasını [Veri Setinin Açıklaması](#5-veri-setinin-açıklaması) bölümünde belirtildiği şekilde yerleştirin.

## 9. CSV Modunda Çalıştırma

Veri erişim katmanında varsayılan kaynak CSV'dir. Aşağıdaki örnekte kaynak açıkça seçilir ve Baseline, V1 ve V2 sırayla çalıştırılır:

```powershell
$env:DATA_SOURCE = "csv"
python .\python\basit_tahmin.py
python .\python\model_egitimi.py
python .\python\model_egitimi_v2.py
```

`model_egitimi_v2.py` çalıştırıldığında model karşılaştırması, V2 doğrulama tahminleri ve performans grafiği yenilenir.

## 10. PostgreSQL Bağlantısı ve `.env.example`

PostgreSQL kullanımı isteğe bağlıdır. Proje ana klasöründe örnek dosyayı kopyalayın:

```powershell
Copy-Item .env.example .env
```

Yerel `.env` dosyasındaki `DATABASE_URL` değerini kendi PostgreSQL bağlantı bilgilerinizle yapılandırın. Örnek biçim:

```text
DATABASE_URL="postgresql+psycopg://KULLANICI:SIFRE@SUNUCU:5432/VERITABANI"
```

Gerçek bağlantı bilgilerini `.env.example` dosyasına, kaynak koda veya herkese açık paylaşımlara koymayın. Yalnızca örnek değerler içeren `.env.example` dosyası başlangıç şablonudur.

Veritabanı modunda `public.satislar`, `public.magazalar` ve `public.tatil_etkinlikleri` tabloları beklenir. `python/referans_verilerini_aktar.py` mağaza ve tatil tablolarını oluşturup yerel referans CSV'lerinden aktarır. `python/veri_aktar.py` ise önceden oluşturulmuş ve `train.csv` sütunlarıyla uyumlu `public.satislar` tablosuna satış verisi aktarır. Önce `public.satislar` tablosunu bu sütunlarla hazırlayın; ardından referans ve satış verilerini yükleyin:

```powershell
python .\python\referans_verilerini_aktar.py
python .\python\veri_aktar.py
```

Bağlantıyı ve `public.satislar` tablosuna erişimi kontrol etmek için:

```powershell
python .\python\database.py
```

Gerekli tablolar hazırlandıktan sonra V2'yi PostgreSQL kaynağından çalıştırmak için:

```powershell
$env:DATA_SOURCE = "postgresql"
python .\python\model_egitimi_v2.py
```

## 11. Sonuçlar ve Grafikler

V2 betiği aşağıdaki çıktıları oluşturur veya günceller:

- [sonuclar/model_karsilastirma.csv](sonuclar/model_karsilastirma.csv) — Baseline, V1 ve V2 metrikleri
- [sonuclar/v2_tahminler.csv](sonuclar/v2_tahminler.csv) — doğrulama dönemindeki gerçek ve tahmin edilen satışlar
- [grafikler/model_performans_karsilastirma.png](grafikler/model_performans_karsilastirma.png) — üç performans ölçütünün modeller arasındaki karşılaştırması

![Model performans karşılaştırması](grafikler/model_performans_karsilastirma.png)

`grafikler/` klasöründe ayrıca günlük satışlar, özel gün karşılaştırmaları, tahmin hataları ve mağaza/kategori analizleri için oluşturulmuş grafikler bulunur. İlgili analiz betikleri `python/01_veri_inceleme.py`–`python/05_grafikleri_kaydet.py`, `python/grafikler.py`, `python/tahmin_grafikleri.py`, `python/ozel_gun_model_analizi.py`, `python/ozel_gun_hata_analizi.py`, `python/en_yuksek_tahmin_hatalari.py` ve `python/magaza_kategori_model_analizi.py` dosyalarıdır. V2 tahminlerine dayanan analiz betikleri çalıştırıldığında V2 modeli yeniden çalıştırılabilir.

Ek analiz tabloları `sonuclar/` klasöründe yer alır; bunlara örnek olarak [kategori_mae_wape.csv](sonuclar/kategori_mae_wape.csv), [magaza_mae_wape.csv](sonuclar/magaza_mae_wape.csv) ve [en_yuksek_tahmin_hatalari.csv](sonuclar/en_yuksek_tahmin_hatalari.csv) verilebilir.


## 12. Web Arayüzü

Proje, mevcut V2 model sonuçlarını incelemek için Streamlit tabanlı koyu temalı bir web arayüzü içerir. Arayüzde PostgreSQL bağlantı durumu, tahmin kayıt sayısı, MAE, RMSE, WAPE, tarih-mağaza-kategori bazında kayıt sorgulama, geçmiş tahmin tablosu, filtreler ve gerçek/tahmin karşılaştırma grafiği bulunur.

Arayüzdeki **Tahmin Sonucu Sorgula** bölümü, `sonuclar/v2_tahminler.csv` içindeki doğrulama sonuçlarını sorgular; henüz yeni gelecek tarihleri için tahmin üretmez. Böylece ekranda gösterilen sonuçlar mevcut model çıktısına dayanır, örnek veya uydurma tahmin gösterilmez.

Yerel ortamda arayüzü başlatmak için:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresini açın.

## 13. Docker ile Çalıştırma

Proje kök klasöründe `.env.example` dosyasını `.env` adıyla kopyalayın ve `POSTGRES_PASSWORD` değerini güçlü bir parola ile değiştirin. `.env` dosyası Git'e eklenmemelidir.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Arayüz: `http://localhost:8501`

PostgreSQL: `localhost:5432`

Docker Compose iki servisi başlatır: `app` (Streamlit arayüzü) ve `db` (PostgreSQL 16). Veritabanı verileri `postgres_data` adlı kalıcı Docker volume içinde saklanır. İlk açılışta PostgreSQL veritabanı boş olur; Compose mevcut CSV verilerini otomatik olarak PostgreSQL'e yüklemez. Uygulama ilk açılışta CSV sonuç dosyalarını görüntüler. PostgreSQL'e veri aktarmak için yukarıdaki PostgreSQL aktarım adımlarını izleyin.

Servisleri durdurmak için:

```powershell
docker compose down
```

Veritabanı volume'unu da silmek (veritabanı kayıtlarını kalıcı olarak kaldırır) için:

```powershell
docker compose down -v
```

## 14. Önemli Dosyalar

```text
SpecialDaySalesPrediction/
├── app.py                  # Streamlit web arayüzü
├── main.py                 # V2 modelini tek komutla çalıştırma
├── Dockerfile              # Uygulama imajı
├── docker-compose.yml      # Streamlit + PostgreSQL servisleri
├── .dockerignore
├── .env.example
├── requirements.txt
├── data/
├── python/                 # Veri hazırlama, model ve veritabanı betikleri
├── grafikler/
└── sonuclar/
```
