
from pathlib import Path
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# Proje klasoru
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=True)

RESULTS = ROOT / "sonuclar"

PREDICTIONS_FILE = RESULTS / "v2_tahminler.csv"
METRICS_FILE = RESULTS / "model_karsilastirma.csv"


# Sayfa ayarlari
st.set_page_config(
    page_title="Ozel Gun Satis Tahmin Sistemi",
    page_icon="📊",
    layout="wide"
)


# Basit sayfa tasarimi
st.markdown("""
<style>
.stApp {
    background-color: #101114;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #181a20;
}

[data-testid="stMetric"] {
    background-color: #1b1e25;
    border: 1px solid #30333b;
    padding: 15px;
    border-radius: 10px;
}

.hero {
    background-color: #1c2028;
    padding: 25px;
    border-radius: 12px;
    border: 1px solid #30333b;
}

.hero p {
    color: #b7bbc5;
}
</style>
""", unsafe_allow_html=True)


# PostgreSQL baglantisi
def get_engine():

    database_url = os.getenv("DATABASE_URL")

    if database_url:
        return create_engine(database_url)

    database_url = URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "specialday_sales")
    )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5}
    )


# Veritabanini kontrol et
def database_status():

    try:
        engine = get_engine()

        with engine.connect() as conn:
            database = conn.execute(
                text("SELECT current_database()")
            ).scalar()

        engine.dispose()

        return True, f"PostgreSQL baglantisi basarili: {database}"

    except Exception as error:
        return False, str(error)


# CSV dosyasindan tahminleri oku
@st.cache_data
def load_csv():

    if not PREDICTIONS_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(
        PREDICTIONS_FILE,
        parse_dates=["tarih"]
    )


# PostgreSQL tablosundan tahminleri oku
def load_database():

    engine = get_engine()

    try:
        with engine.connect() as conn:

            latest_run = conn.execute(text("""
                SELECT run_id
                FROM public.model_tahminleri
                GROUP BY run_id
                ORDER BY MAX(id) DESC
                LIMIT 1
            """)).scalar()

            if latest_run is None:
                return pd.DataFrame()

            query = text("""
                SELECT
                    date AS tarih,
                    store_nbr AS magaza,
                    family AS kategori,
                    actual_sales AS gercek_satis,
                    predicted_sales AS tahmin_edilen_satis
                FROM public.model_tahminleri
                WHERE run_id = :run_id
                ORDER BY date, store_nbr, family
            """)

            df = pd.read_sql(
                query,
                conn,
                params={"run_id": latest_run}
            )

        df["tarih"] = pd.to_datetime(df["tarih"])

        return df

    finally:
        engine.dispose()


# Model karsilastirma sonuclarini oku
@st.cache_data
def load_metrics():

    if not METRICS_FILE.exists():
        return pd.DataFrame()

    return pd.read_csv(METRICS_FILE)


# Ana baslik
st.markdown("""
<div class="hero">
    <h1>📊 Ozel Gunlerde Perakende Satis Tahmin Sistemi</h1>
    <p>
        Magaza, urun kategorisi ve tarih bazinda satis tahminlerini
        inceleyin. Model performansini ve gecmis sonuclari takip edin.
    </p>
</div>
""", unsafe_allow_html=True)


# Veritabani durumu
db_ok, db_message = database_status()

if db_ok:
    st.success(db_message)
else:
    st.warning("PostgreSQL baglantisi kurulamadi. CSV verileri kullanilacak.")


# Veri kaynagini sec
data_source = os.getenv("DATA_SOURCE", "csv").lower()

if data_source == "postgresql" and db_ok:

    try:
        df = load_database()
        st.info("Tahmin verileri PostgreSQL uzerinden yuklendi.")

    except Exception as error:
        st.warning(f"Veritabani verileri okunamadi: {error}")
        df = load_csv()

else:
    df = load_csv()
    st.info("Tahmin verileri CSV dosyasindan yuklendi.")


metrics = load_metrics()


# Veri kontrolu
if df.empty:

    st.warning(
        "Tahmin verisi bulunamadi. "
        "Once model egitimini calistirin."
    )

    st.code(
        "python .\\python\\model_egitimi_v2.py",
        language="powershell"
    )

    st.stop()


# Veri tiplerini duzenle
df["tarih"] = pd.to_datetime(df["tarih"], errors="coerce")

df["magaza"] = pd.to_numeric(
    df["magaza"], errors="coerce"
)

df["gercek_satis"] = pd.to_numeric(
    df["gercek_satis"], errors="coerce"
)

df["tahmin_edilen_satis"] = pd.to_numeric(
    df["tahmin_edilen_satis"], errors="coerce"
)

df = df.dropna(
    subset=[
        "tarih",
        "magaza",
        "kategori",
        "gercek_satis",
        "tahmin_edilen_satis"
    ]
)

if df.empty:
    st.error("Gosterilecek gecerli tahmin kaydi bulunamadi.")
    st.stop()

df["magaza"] = df["magaza"].astype(int)


# Genel bakis
st.header("Genel Bakis")

gercek = df["gercek_satis"]
tahmin = df["tahmin_edilen_satis"]

hata = abs(gercek - tahmin)

mae = hata.mean()

rmse = ((gercek - tahmin) ** 2).mean() ** 0.5

wape = (
    hata.sum() / abs(gercek).sum() * 100
    if abs(gercek).sum() != 0 else 0
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Tahmin Kaydi", f"{len(df):,}")
c2.metric("MAE", f"{mae:,.2f}")
c3.metric("RMSE", f"{rmse:,.2f}")
c4.metric("WAPE", f"%{wape:,.2f}")


st.divider()


# Tarih ve magaza bilgilerine gore tahmin sorgulama
st.header("Tahmin Sonucu Sorgula")

st.caption(
    "Kayitli model tahminleri arasindan tarih, magaza ve kategori secerek "
    "sonuclari inceleyebilirsiniz."
)

min_date = df["tarih"].min().date()
max_date = df["tarih"].max().date()

stores = sorted(df["magaza"].unique().tolist())

categories = sorted(
    df["kategori"].astype(str).unique().tolist()
)

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    selected_date = col1.date_input(
        "Tarih",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )

    selected_store = col2.selectbox(
        "Magaza",
        stores
    )

    selected_category = col3.selectbox(
        "Kategori",
        categories
    )

    search = st.form_submit_button(
        "Tahmin Sonucunu Getir"
    )


if search:

    result = df[
        (df["tarih"].dt.date == selected_date)
        & (df["magaza"] == selected_store)
        & (df["kategori"] == selected_category)
    ]

    if result.empty:

        st.warning("Bu bilgiler icin tahmin bulunamadi.")

    else:

        record = result.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Tahmin Edilen Satis",
            f"{record['tahmin_edilen_satis']:,.2f}"
        )

        col2.metric(
            "Gercek Satis",
            f"{record['gercek_satis']:,.2f}"
        )

        col3.metric(
            "Mutlak Hata",
            f"{abs(record['gercek_satis'] - record['tahmin_edilen_satis']):,.2f}"
        )


st.divider()


# Gecmis tahminler
st.header("Gecmis Tahminler")

with st.expander("Filtreler", expanded=True):

    f1, f2, f3 = st.columns(3)

    store_filter = f1.selectbox(
        "Magaza",
        ["Tumu"] + [str(x) for x in stores]
    )

    category_filter = f2.selectbox(
        "Kategori",
        ["Tumu"] + categories
    )

    date_filter = f3.date_input(
        "Tarih Araligi",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )


filtered = df.copy()

if store_filter != "Tumu":

    filtered = filtered[
        filtered["magaza"] == int(store_filter)
    ]

if category_filter != "Tumu":

    filtered = filtered[
        filtered["kategori"] == category_filter
    ]

if isinstance(date_filter, tuple) and len(date_filter) == 2:

    filtered = filtered[
        (filtered["tarih"].dt.date >= date_filter[0])
        & (filtered["tarih"].dt.date <= date_filter[1])
    ]


# Sonuclari tablo halinde goster
show = filtered.sort_values(
    "tarih",
    ascending=False
).head(500)

show = show.rename(columns={
    "tarih": "Tarih",
    "magaza": "Magaza",
    "kategori": "Kategori",
    "gercek_satis": "Gercek Satis",
    "tahmin_edilen_satis": "Tahmin Edilen Satis"
})

st.dataframe(
    show,
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Filtrelere uyan kayit sayisi: {len(filtered):,}. "
    "Tabloda en fazla 500 kayit gosterilir."
)


st.divider()


# Gercek ve tahmin edilen satislari karsilastir
st.header("Gercek Satis ve Tahmin Karsilastirmasi")

if not filtered.empty:

    daily = filtered.groupby(
        "tarih"
    )[[
        "gercek_satis",
        "tahmin_edilen_satis"
    ]].sum()

    daily = daily.rename(columns={
        "gercek_satis": "Gercek Satis",
        "tahmin_edilen_satis": "Tahmin Edilen Satis"
    })

    st.line_chart(daily)

else:

    st.info("Grafik icin veri bulunamadi.")


st.divider()


# Model performans karsilastirmasi
st.header("Model Performans Karsilastirmasi")

if not metrics.empty:

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    if {"Model", "WAPE (%)"}.issubset(metrics.columns):

        chart = metrics.set_index("Model")[["WAPE (%)"]]

        st.bar_chart(chart)

else:

    st.info("Model karsilastirma dosyasi bulunamadi.")


# Sayfa alti
st.divider()

st.caption(
    "Model: HistGradientBoostingRegressor V2 | "
    "Gecikmeli ozellikler: 7, 14, 28 gun ve onceki 7 gunluk ortalama."
)
