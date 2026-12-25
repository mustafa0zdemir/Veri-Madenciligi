"""Veri yükleme, denetim, temizleme ve öznitelik mühendisliği (Bölüm 3–5 & 7)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    COLUMN_RENAME_MAP,
    HIGH_DEMAND_THRESHOLD,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SEASON_TR_MAP,
    TEST_SIZE,
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """UCI Seoul Bike CSV dosyasını latin-1 kodlamasıyla yükler ve sütunları normalize eder."""
    df = pd.read_csv(path, encoding="latin-1")
    missing_cols = set(COLUMN_RENAME_MAP.keys()) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Beklenen sütunlar veri setinde bulunamadı: {sorted(missing_cols)}")

    df = df.rename(columns=COLUMN_RENAME_MAP).copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    return df


def audit_data(df: pd.DataFrame) -> dict[str, Any]:
    """Ham veri seti üzerinde eksik, tekrar, kapalı gün ve IQR aykırı değer denetimi yapar."""
    non_functioning = df[df["functioning_day"] == "No"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    iqr_outliers: dict[str, int] = {}
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            # Yağış/kar gibi sıfır ağırlıklı sütunlarda yalnızca pozitif uçlar bilgi amaçlı sayılır
            iqr_outliers[col] = int((df[col] > q3).sum())
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            iqr_outliers[col] = int(((df[col] < lower) | (df[col] > upper)).sum())

    active_df = df[df["functioning_day"] == "Yes"]
    temp_dew_corr = float(active_df["temperature"].corr(active_df["dew_point_temp"]))

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "date_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_end": df["date"].max().strftime("%Y-%m-%d"),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "non_functioning_rows": int(len(non_functioning)),
        "non_functioning_rental_sum": int(non_functioning["rented_bike_count"].sum()),
        "active_rows": int(len(active_df)),
        "high_demand_threshold": HIGH_DEMAND_THRESHOLD,
        "high_demand_count": int((active_df["rented_bike_count"] >= HIGH_DEMAND_THRESHOLD).sum()),
        "high_demand_ratio": round(
            float((active_df["rented_bike_count"] >= HIGH_DEMAND_THRESHOLD).mean()), 4
        ),
        "temp_dew_point_correlation": round(temp_dew_corr, 4),
        "iqr_outlier_counts": iqr_outliers,
    }


def engineer_features(df: pd.DataFrame, filter_functioning: bool = True) -> pd.DataFrame:
    """Takvimsel, döngüsel (sin/cos) ve hava durumu tabanlı öznitelikleri türetir."""
    out = df.copy()
    if filter_functioning:
        out = out[out["functioning_day"] == "Yes"].reset_index(drop=True)

    out["month"] = out["date"].dt.month
    out["day_of_week"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_holiday"] = (out["holiday"] == "Holiday").astype(int)

    # Döngüsel zaman kodlaması: 23:00 ve 00:00 saatlerinin komşuluğunu korur
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)

    out["is_raining"] = (out["rainfall"] > 0).astype(int)
    out["is_snowing"] = (out["snowfall"] > 0).astype(int)
    out["season_tr"] = out["seasons"].map(SEASON_TR_MAP).fillna(out["seasons"])

    # İkili sınıflandırma hedefi: sabit operasyonel eşik
    out["high_demand"] = (out["rented_bike_count"] >= HIGH_DEMAND_THRESHOLD).astype(int)
    return out


def build_single_input_row(
    *,
    hour: int,
    month: int,
    day_of_week: int,
    is_holiday: bool,
    temperature: float,
    humidity: float,
    wind_speed: float,
    visibility: float,
    dew_point_temp: float,
    solar_radiation: float,
    rainfall: float,
    snowfall: float,
    seasons: str,
) -> pd.DataFrame:
    """Streamlit simülatörü için tek satırlık model girdi DataFrame'i üretir."""
    raw = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(year=2018, month=month, day=15),
                "rented_bike_count": 0,
                "hour": int(hour),
                "temperature": float(temperature),
                "humidity": float(humidity),
                "wind_speed": float(wind_speed),
                "visibility": float(visibility),
                "dew_point_temp": float(dew_point_temp),
                "solar_radiation": float(solar_radiation),
                "rainfall": float(rainfall),
                "snowfall": float(snowfall),
                "seasons": seasons,
                "holiday": "Holiday" if is_holiday else "No Holiday",
                "functioning_day": "Yes",
            }
        ]
    )
    engineered = engineer_features(raw, filter_functioning=False)
    engineered["day_of_week"] = int(day_of_week)
    engineered["is_weekend"] = int(day_of_week >= 5)
    numeric_cols, categorical_cols = get_feature_columns()
    return engineered[numeric_cols + categorical_cols]


def get_feature_columns() -> tuple[list[str], list[str]]:
    """Veri sızıntısı içermeyen sayısal ve kategorik girdi sütun listelerini döndürür."""
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Ölçekleme ve One-Hot Encoding adımlarını veri sızıntısız ColumnTransformer içinde kurar."""
    if numeric_cols is None or categorical_cols is None:
        default_num, default_cat = get_feature_columns()
        numeric_cols = numeric_cols if numeric_cols is not None else default_num
        categorical_cols = categorical_cols if categorical_cols is not None else default_cat

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Fit edilmiş ColumnTransformer sonrası oluşan okunabilir sütun isimlerini döndürür."""
    names: list[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            ohe_names = transformer.get_feature_names_out(cols).tolist()
            names.extend(ohe_names)
    return names


def split_supervised_data(
    df: pd.DataFrame,
    target_col: str,
    stratify: bool = False,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Eğitim ve test kümelerini hedef sütunu dışarıda bırakarak böler."""
    numeric_cols, categorical_cols = get_feature_columns()
    feature_cols = numeric_cols + categorical_cols

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    stratify_arg = y if stratify else None

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )
