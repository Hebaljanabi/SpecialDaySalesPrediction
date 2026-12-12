# Özel Günlerde Perakende Satış Tahmini

## 1. Proje Hakkında

Bu projenin amacı, Corporación Favorita mağazalarındaki günlük satışları incelemek; özel günlerdeki satışları karşılaştırmak ve mağaza ile ürün kategorisi düzeyinde satış tahmini yapmaktır. Çalışmada önce temel veri kontrolleri ve basit bir tahmin yöntemi uygulanmış, ardından geçmiş satış özelliklerini kullanan bir makine öğrenmesi modeli değerlendirilmiştir.

Tahmin kayıtları tarih, mağaza ve ürün kategorisi düzeyindedir. Model başarısı, eğitim verisinden sonraki bir zaman aralığı ayrılarak doğrulama verisi üzerinde ölçülür.

## 2. Kullanılan Teknolojiler

- **Python:** Veri işleme, analiz ve model kodları.
- **Pandas:** CSV dosyalarını okuma, temizleme ve gruplama.
- **NumPy:** Sayısal işlemler ve hata hesaplamaları.
- **Matplotlib:** Analiz ve model sonuçlarını grafiklerle gösterme.
- **Scikit-learn:** `HistGradientBoostingRegressor` modeli.
- **PostgreSQL:** İsteğe bağlı veritabanı bağlantısı ve satış verisi aktarımı.
- **SQLAlchemy:** Python ile PostgreSQL arasında bağlantı kurma.
- **psycopg:** SQLAlchemy tarafından kullanılan PostgreSQL sürücüsü.
- **Docker:** PostgreSQL'i bir konteynerde çalıştırmak için kullanılabilir. Teslim klasöründe Dockerfile veya Docker Compose yapılandırması bulunmadığından Docker kurulumu proje tarafından otomatik yapılmaz.

## 3. Veri Seti

Proje, Corporación Favorita perakende satış veri setinin CSV dosyalarını kullanır:

- **`data/train.csv`:** Günlük mağaza ve ürün kategorisi satışları. Veri kontrolü, eğitim/doğrulama ayırımı, basit tahmin, model özellikleri ve satış analizlerinde kullanılır.
- **`data/stores.csv`:** Mağazaların şehir ve eyalet bilgileri. Özellikle yerel ve bölgesel tatilleri mağazalarla eşleştirmek için kullanılır.
- **`data/holidays_events.csv`:** Özel günlerin tarih, tür ve yer bilgileri. Özel gün özellikleri ve özel gün analizlerinde kullanılır.
`data/` klasöründe ayrıca `test.csv` ve `sample_submission.csv` bulunur; mevcut model ve analiz betikleri bunları kullanmaz.

## 4. Proje Klasör Yapısı

- **`python/`:** Veri inceleme, özellik hazırlama, model eğitimi, analiz, grafik ve PostgreSQL aktarım betiklerinin tamamı.
- **`data/`:** Kaynak CSV dosyaları (`train.csv`, `stores.csv`, `holidays_events.csv`) ile kullanılmayan `test.csv` ve `sample_submission.csv`.
- **`grafikler/`:** Önceden oluşturulmuş grafikler ve betiklerin kaydettiği grafik çıktıları.
- **`sonuclar/`:** Tahmin hata kayıtları ile mağaza ve kategori metriklerini içeren CSV dosyaları.
- **`python/basit_tahmin.py`:** Aynı mağaza ve kategori için yedi gün önceki gerçek satışı tahmin olarak kullanır.
- **`python/ozellik_hazirlama.py`:** Takvim, mağaza, kampanya ve özel gün özelliklerini hazırlar.
- **`python/veri_erisim.py`:** `DATA_SOURCE` ayarına göre CSV veya PostgreSQL kaynaklarını ortak arayüzle okur; ayar yoksa CSV kullanılır.
- **`python/gecikmeli_ozellikler.py`:** Seçili veri kaynağındaki satışlardan önceki satış gecikmelerini ve hareketli ortalamayı oluşturur.
- **`python/model_egitimi.py`:** Temel özelliklerle ilk `HistGradientBoostingRegressor` modelini eğitir.
- **`python/model_egitimi_v2.py`:** Temel özelliklere geçmiş satış özelliklerini ekleyerek geliştirilmiş modeli eğitir; her çalıştırmada `sonuclar/model_karsilastirma.csv`, `sonuclar/v2_tahminler.csv` ve `grafikler/model_performans_karsilastirma.png` dosyalarını günceller.
- **`python/tahmin_kaydet.py`:** V2 doğrulama tahminlerini benzersiz çalışma kimliğiyle PostgreSQL'deki ayrı `model_tahminleri` tablosuna transaction içinde kaydeder.
- **`python/grafikler.py`:** Satış ve özel gün karşılaştırmalarını ekranda gösterir.
- **`python/tahmin_grafikleri.py`, `python/ozel_gun_model_analizi.py`, `python/ozel_gun_hata_analizi.py`, `python/en_yuksek_tahmin_hatalari.py`, `python/magaza_kategori_model_analizi.py`:** V2 tahminlerini grafik ve alt grup analizlerinde kullanır.
- **`python/database.py`:** PostgreSQL bağlantısını sınar ve `public.satislar` tablosundaki toplam kayıt sayısını salt okunur sorguyla gösterir.
- **`python/veri_aktar.py`:** Verileri mevcut PostgreSQL `satislar` tablosuna eklemek için isteğe bağlı aktarım betiğidir.
- **`python/referans_verilerini_aktar.py`:** `stores.csv` ve `holidays_events.csv` verilerini `public.magazalar` ve `public.tatil_etkinlikleri` tablolarına idempotent biçimde aktarır.

## 5. Kurulum

Komutları proje ana klasöründe çalıştırın. Windows PowerShell için:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

PostgreSQL betiklerini kullanacaksanız `.env` dosyasındaki `DATABASE_URL` değerini kendi PostgreSQL bağlantı bilgilerinizle ayarlayın. `.env` dosyası gizli bağlantı bilgisi içerdiğinden paylaşılmamalıdır. Veri kaynağı belirtilmezse mevcut CSV tabanlı çalışma kullanılır; PostgreSQL, model özellikleri için isteğe bağlıdır.

PostgreSQL bağlantısını sınamak için `python .\python\database.py` komutu kullanılabilir. `python/veri_aktar.py` satış aktarımı için ayrı ve isteğe bağlıdır; hedef `public.satislar` tablosunun önceden mevcut olmasını bekler.

## 6. Çalıştırma

Önerilen temel çalışma sırası:

```powershell
python .\python\basit_tahmin.py
python .\python\model_egitimi.py
python .\python\model_egitimi_v2.py
```

Modeller eğitim/doğrulama ayırımını kendi kodlarında uygular. `model_egitimi.py`, `ozellik_hazirlama.py` dosyasını; `model_egitimi_v2.py` ise hem `ozellik_hazirlama.py` hem `gecikmeli_ozellikler.py` dosyalarını kendi içinde çalıştırır. Bu nedenle özellik dosyalarını modelden önce çalıştırmak zorunlu değildir; ayrı çalıştırıldıklarında özellik kontrollerini gösterirler.

CSV kullanımı varsayılandır. PostgreSQL'den V2 özellikleri oluşturmak için `.env` içinde `DATABASE_URL` ayarlı ve `public.satislar`, `public.magazalar`, `public.tatil_etkinlikleri` tabloları hazır olmalıdır. Gerekirse referans tablolarını hazırladıktan sonra PowerShell'de kaynağı seçin:

```powershell
python .\python\referans_verilerini_aktar.py
$env:DATA_SOURCE = "postgresql"
python .\python\model_egitimi_v2.py
```

CSV tabanlı çalışmaya dönmek için aynı PowerShell oturumunda:

```powershell
$env:DATA_SOURCE = "csv"
python .\python\model_egitimi_v2.py
```

Seçilen kaynak yalnızca verinin nereden okunduğunu değiştirir. Satış satırlarının sırası, tatil eşleştirmesi, gecikmeli özellikler ve `2017-05-16` eğitim/doğrulama sınırı korunur. V2 her çalıştığında karşılaştırma CSV'si, tüm doğrulama tahminlerini içeren CSV ve performans grafiği proje kökündeki `sonuclar/` ve `grafikler/` klasörlerinde güncellenir; analiz betikleri V2'yi `runpy` ile çağırdığında da bu dosyalar yenilenir. V2 doğrudan PostgreSQL kaynağıyla çalıştırıldığında doğrulama tahminleri ayrıca `model_tahminleri` tablosuna yeni bir `run_id` ile kaydedilir. CSV kaynağında PostgreSQL kaydı yapılmaz.

Grafikler ve model hata analizleri için, temel model çalıştırmalarından sonra istenen betikleri çalıştırabilirsiniz:

```powershell
python .\python\01_veri_inceleme.py
python .\python\02_ozel_gun_inceleme.py
python .\python\03_satis_karsilastirma.py
python .\python\04_ozel_gun_grafigi.py
python .\python\05_grafikleri_kaydet.py
python .\python\grafikler.py
python .\python\tahmin_grafikleri.py
python .\python\ozel_gun_model_analizi.py
python .\python\ozel_gun_hata_analizi.py
python .\python\en_yuksek_tahmin_hatalari.py
python .\python\magaza_kategori_model_analizi.py
```

`grafikler.py` grafikleri ekranda gösterir; `05_grafikleri_kaydet.py` ilk üç betik grafiğini dosyaya kaydeder. V2 modelini kullanan tahmin grafikleri ve hata analizleri, tahminleri elde etmek için `model_egitimi_v2.py` dosyasını yeniden çalıştırır; dolayısıyla her biri modeli tekrar eğitir. Oluşan grafikler `grafikler/`, analiz tabloları ise ilgili betiğe göre `sonuclar/` klasörüne kaydedilir.

PostgreSQL veri aktarımı model akışından bağımsızdır. Hedef tablo ve bağlantı hazırsa önce `python .\python\database.py` ile bağlantıyı kontrol edin; ardından aktarımı başlatmak için `python .\python\veri_aktar.py` çalıştırılabilir.

Mağaza ve tatil referans tablolarını hazırlamak için `python .\python\referans_verilerini_aktar.py` komutunu çalıştırın. Bu betik `public.magazalar` ve `public.tatil_etkinlikleri` tablolarını yoksa oluşturur, mevcut kayıtları silmeden eksikleri ekler ve aktarım sonuçlarını doğrular. `public.satislar` tablosuna dokunmaz.

## 7. Model Sonuçları

Aşağıdaki modeller aynı doğrulama dönemi (`2017-05-16` ve sonrası) ve aynı doğrulama kayıtları üzerinde karşılaştırılmıştır. MAE ortalama mutlak hatadır; RMSE kare hata ortalamasının kareköküdür; WAPE ise mutlak hata toplamının gerçek satışların mutlak toplamına oranının yüzde değeridir. Baseline ve V1 değerleri referans sonuçlarıdır; V2 değerleri her çalıştırmada yeniden hesaplanır.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Baseline (7 gün önceki satış) | 87.3813 | 334.3590 | %18.2165 |
| HistGradientBoosting V1 | 117.1799 | 340.1509 | %24.4286 |
| HistGradientBoosting V2 | 62.9269 | 230.2018 | %13.1184 |

V2 çalıştırması üç dosyayı günceller:

- **`sonuclar/model_karsilastirma.csv`:** Üç modelin MAE, RMSE, WAPE değerleri ve ortak doğrulama dönemi bilgisi.
- **`sonuclar/v2_tahminler.csv`:** V2 doğrulama tahminlerinin tamamı; `tarih`, `magaza`, `kategori`, `gercek_satis` ve `tahmin_edilen_satis` sütunları.
- **`grafikler/model_performans_karsilastirma.png`:** Üç metriği model bazında karşılaştıran grafik.

Bu ölçümlerde daha düşük MAE, RMSE ve WAPE doğrulama kayıtlarında daha küçük tahmin hatasına karşılık gelir.

## 8. Notlar

- Eğitim verisi `2017-05-16` tarihinden önceki kayıtları, doğrulama verisi ise bu tarih ve sonrasını içerir.
- Basit tahmin yöntemi ve V2 modelinin gecikmeli özellikleri, tahmin edilen günden önceki gerçek satışlardan yararlanır. V2 özellikleri önceki 7, 14 ve 28 günlük satışları ve önceki 7 günlük ortalamayı içerir. Doğrulama günlük tahmin senaryosunda, daha önceki doğrulama günlerinin gerçek satışları sonraki günlerin geçmiş özelliklerinde kullanılabilir; hedef günün veya geleceğin gerçek `sales` değeri tahmin girdisi değildir.
- Bu çalışma özel günler ve satışlar arasındaki ilişkileri karşılaştırır. Gözlenen farklar tek başına özel günlerin satış değişimine neden olduğunu kanıtlamaz.
