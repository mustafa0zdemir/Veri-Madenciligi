"""Merkezi yapılandırma, dosya yolları ve Türkçe etiket tanımları."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "SeoulBikeData.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Sabit operasyonel yoğun talep eşiği (veri sızıntısını önlemek için hedeften türetilmez)
HIGH_DEMAND_THRESHOLD = 1000

# Ham CSV sütun adlarını temiz ASCII snake_case isimlere dönüştürme haritası
COLUMN_RENAME_MAP = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point_temp",
    "Solar Radiation (MJ/m2)": "solar_radiation",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

SEASON_TR_MAP = {
    "Winter": "Kış",
    "Spring": "İlkbahar",
    "Summer": "Yaz",
    "Autumn": "Sonbahar",
}

DISPLAY_LABELS = {
    "rented_bike_count": "Kiralanan Bisiklet Sayısı",
    "hour": "Saat",
    "hour_sin": "Saat (Sin)",
    "hour_cos": "Saat (Cos)",
    "month_sin": "Ay (Sin)",
    "month_cos": "Ay (Cos)",
    "day_of_week": "Haftanın Günü",
    "is_weekend": "Hafta Sonu",
    "is_holiday": "Resmî Tatil",
    "temperature": "Sıcaklık (°C)",
    "humidity": "Nem (%)",
    "wind_speed": "Rüzgar Hızı (m/s)",
    "visibility": "Görüş Mesafesi (10m)",
    "dew_point_temp": "Çiy Noktası (°C)",
    "solar_radiation": "Güneş Radyasyonu (MJ/m²)",
    "rainfall": "Yağış (mm)",
    "snowfall": "Kar Yağışı (cm)",
    "is_raining": "Yağış Var mı?",
    "is_snowing": "Kar Var mı?",
    "seasons": "Mevsim",
    "holiday": "Tatil Durumu",
    "functioning_day": "Sistem Aktif mi?",
    "high_demand": "Yoğun Talep (≥1000)",
}

NUMERIC_FEATURES = [
    "hour",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point_temp",
    "solar_radiation",
    "rainfall",
    "snowfall",
    "is_raining",
    "is_snowing",
]

CATEGORICAL_FEATURES = ["seasons"]

CLUSTERING_FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "solar_radiation",
    "rainfall",
    "rented_bike_count",
]

# Renk paleti (erişilebilir, yüksek kontrastlı)
PALETTE = {
    "primary": "#0F766E",
    "secondary": "#1D4ED8",
    "accent": "#EA580C",
    "warning": "#D97706",
    "danger": "#DC2626",
    "muted": "#64748B",
    "dark": "#0F172A",
    "light": "#F1F5F9",
}

SEASON_COLORS = {
    "Kış": "#2563EB",
    "İlkbahar": "#16A34A",
    "Yaz": "#EA580C",
    "Sonbahar": "#CA8A04",
}
