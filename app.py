from pathlib import Path
import os

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "sonuclar"
PREDICTIONS_FILE = RESULTS / "v2_tahminler.csv"
METRICS_FILE = RESULTS / "model_karsilastirma.csv"

st.set_page_config(
    page_title="Özel Gün Satış Tahmin Sistemi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {background: #101114; color: #f4f4f5;}
    [data-testid="stHeader"] {background: rgba(16,17,20,0);}
    [data-testid="stSidebar"] {background: #181a20;}
    .main .block-container {max-width: 1180px; padding-top: 2.2rem;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid #30333b;
           border-radius: 16px; background: linear-gradient(135deg,#1c2028,#17191f);}
    .hero h1 {font-size: 2.15rem; margin: 0 0 .45rem 0;}
    .hero p {color: #b7bbc5; margin: 0;}
    div[data-testid="stMetric"] {background:#1b1e25; border:1px solid #30333b;
           padding:16px 18px; border-radius:12px;}
    div.stButton > button {background:#e5e7eb;color:#111827;border:0;
           border-radius:8px;font-weight:650;min-height:42px;}
    div.stButton > button:hover {background:#ffffff;color:#111827;}
    .status {padding:12px 16px;border-radius:9px;background:#123b30;
             border:1px solid #21634f;color:#a7f3d0;margin:1rem 0;}
    .muted {color:#a1a1aa;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_predictions():
    if not PREDICTIONS_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(PREDICTIONS_FILE, parse_dates=["tarih"])
    required = {"tarih", "magaza", "kategori", "gercek_satis", "tahmin_edilen_satis"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Tahmin CSV dosyasında eksik sütunlar var: {sorted(missing)}")
    return df


@st.cache_data
def load_metrics():
    if not METRICS_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(METRICS_FILE)


def database_status():
    url = os.getenv("DATABASE_URL")
    if not url:
        return False, "DATABASE_URL tanımlı değil."
    try:
        engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True, "PostgreSQL bağlantısı başarılı."
    except Exception as exc:
        return False, f"PostgreSQL bağlantısı kurulamadı: {exc}"


st.markdown("""
<div class="hero">
  <h1>📊 Özel Günlerde Perakende Satış Tahmin Sistemi</h1>
  <p>Mağaza, ürün kategorisi ve tarih bazında satış tahminlerini inceleyin;
  model performansını ve geçmiş tahminleri takip edin.</p>
</div>
""", unsafe_allow_html=True)

df = load_predictions()
metrics = load_metrics()

db_ok, db_message = database_status()
if db_ok:
    st.markdown(f'<div class="status">● {db_message}</div>', unsafe_allow_html=True)
else:
    st.info("PostgreSQL: " + db_message + " CSV sonuçları üzerinden görüntüleme devam ediyor.")

if df.empty:
    st.warning("Henüz tahmin sonuç dosyası bulunamadı. Önce modeli çalıştırıp `sonuclar/v2_tahminler.csv` dosyasını oluşturun.")
    st.code("python .\\python\\model_egitimi_v2.py", language="powershell")
    st.stop()

df["magaza"] = pd.to_numeric(df["magaza"], errors="coerce").astype("Int64")
df["gercek_satis"] = pd.to_numeric(df["gercek_satis"], errors="coerce")
df["tahmin_edilen_satis"] = pd.to_numeric(df["tahmin_edilen_satis"], errors="coerce")
df = df.dropna(subset=["tarih", "magaza", "kategori", "gercek_satis", "tahmin_edilen_satis"])

st.header("Genel Bakış")
c1, c2, c3, c4 = st.columns(4)
abs_error = (df["gercek_satis"] - df["tahmin_edilen_satis"]).abs()
mae = abs_error.mean()
rmse = ((df["gercek_satis"] - df["tahmin_edilen_satis"]) ** 2).mean() ** 0.5
denom = df["gercek_satis"].abs().sum()
wape = abs_error.sum() / denom * 100 if denom else 0
c1.metric("Tahmin kaydı", f"{len(df):,}")
c2.metric("MAE", f"{mae:,.2f}")
c3.metric("RMSE", f"{rmse:,.2f}")
c4.metric("WAPE", f"%{wape:,.2f}")

st.divider()
st.header("Tahmin Sonucu Sorgula")
st.caption("Bu bölüm, modelin mevcut doğrulama sonuçları içinden seçtiğiniz tarih-mağaza-kategori kaydını getirir. Gelecek tarih için yeni model tahmini üretmez.")
min_date = df["tarih"].min().date()
max_date = df["tarih"].max().date()
with st.form("prediction_lookup"):
    a, b, c = st.columns(3)
    selected_date = a.date_input("Tahmin tarihi", value=max_date, min_value=min_date, max_value=max_date)
    stores = sorted(df["magaza"].dropna().astype(int).unique().tolist())
    selected_store = b.selectbox("Mağaza", stores)
    categories = sorted(df["kategori"].dropna().astype(str).unique().tolist())
    selected_category = c.selectbox("Ürün kategorisi", categories)
    submitted = st.form_submit_button("Tahmin Sonucunu Getir", use_container_width=True)

if submitted:
    match = df[
        (df["tarih"].dt.date == selected_date)
        & (df["magaza"].astype(int) == selected_store)
        & (df["kategori"] == selected_category)
    ]
    if match.empty:
        st.warning("Seçilen bilgiler için kayıtlı tahmin bulunamadı.")
    else:
        record = match.iloc[0]
        x, y, z = st.columns(3)
        x.metric("Tahmin edilen satış", f"{record['tahmin_edilen_satis']:,.2f}")
        y.metric("Gerçek satış", f"{record['gercek_satis']:,.2f}")
        z.metric("Mutlak hata", f"{abs(record['gercek_satis']-record['tahmin_edilen_satis']):,.2f}")

st.divider()
st.header("Geçmiş Tahminler")
with st.expander("Filtreleri aç", expanded=True):
    f1, f2, f3 = st.columns(3)
    store_filter = f1.selectbox("Mağaza filtresi", ["Tümü"] + [str(x) for x in stores])
    category_filter = f2.selectbox("Kategori filtresi", ["Tümü"] + categories)
    date_filter = f3.date_input("Tarih aralığı", value=(min_date, max_date), min_value=min_date, max_value=max_date)

filtered = df.copy()
if store_filter != "Tümü":
    filtered = filtered[filtered["magaza"].astype(int) == int(store_filter)]
if category_filter != "Tümü":
    filtered = filtered[filtered["kategori"] == category_filter]
if isinstance(date_filter, tuple) and len(date_filter) == 2:
    filtered = filtered[
        (filtered["tarih"].dt.date >= date_filter[0])
        & (filtered["tarih"].dt.date <= date_filter[1])
    ]

show = filtered.sort_values("tarih", ascending=False).head(500)
st.dataframe(
    show.rename(columns={
        "tarih": "Tarih", "magaza": "Mağaza", "kategori": "Kategori",
        "gercek_satis": "Gerçek Satış", "tahmin_edilen_satis": "Tahmin Edilen Satış"
    }),
    use_container_width=True,
    hide_index=True,
)
st.caption(f"{len(filtered):,} kayıt filtreye uyuyor. Performans için tabloda en fazla 500 kayıt gösterilir.")

st.divider()
st.header("Gerçek Satış ve Tahmin Karşılaştırması")
if not filtered.empty:
    daily = filtered.groupby("tarih", as_index=False)[["gercek_satis", "tahmin_edilen_satis"]].sum()
    daily = daily.rename(columns={
        "gercek_satis": "Gerçek satış",
        "tahmin_edilen_satis": "Tahmin edilen satış"
    }).set_index("tarih")
    st.line_chart(daily, use_container_width=True)
else:
    st.info("Seçilen filtrelerle grafik oluşturulacak kayıt bulunamadı.")

st.divider()
st.header("Model Performans Karşılaştırması")
if not metrics.empty:
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    if {"Model", "WAPE (%)"}.issubset(metrics.columns):
        chart = metrics.set_index("Model")[["WAPE (%)"]]
        st.bar_chart(chart, use_container_width=True)
else:
    st.info("Model karşılaştırma dosyası bulunamadı.")

st.markdown('<p class="muted">Model: HistGradientBoosting V2 · Gecikmeli özellikler: 7, 14, 28 gün ve önceki 7 günlük ortalama</p>', unsafe_allow_html=True)
