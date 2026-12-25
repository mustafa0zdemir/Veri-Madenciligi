"""Pipeline doğruluğu, veri sızıntısı kontrolü, sıfırdan algoritmalar ve Streamlit testleri."""

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from src.association import _discretize_transactions, find_frequent_itemsets, generate_association_rules
from src.clustering import ScratchKMeans
from src.config import CLUSTERING_FEATURES, MODELS_DIR, PROJECT_ROOT, TABLES_DIR
from src.preprocessing import (
    audit_data,
    build_preprocessor,
    build_single_input_row,
    engineer_features,
    get_feature_columns,
    load_raw_data,
    split_supervised_data,
)
from src.regression import ScratchGradientDescentRegressor


def test_raw_data_integrity() -> None:
    df = load_raw_data()
    assert len(df) == 8760
    assert df.isna().sum().sum() == 0

    audit = audit_data(df)
    assert audit["non_functioning_rows"] == 295
    assert audit["non_functioning_rental_sum"] == 0
    assert audit["active_rows"] == 8465


def test_feature_engineering_and_zero_leakage() -> None:
    df = engineer_features(load_raw_data(), filter_functioning=True)
    assert len(df) == 8465
    assert (df["functioning_day"] == "Yes").all()
    assert set(df["high_demand"].unique()) == {0, 1}

    num_cols, cat_cols = get_feature_columns()
    all_features = set(num_cols + cat_cols)
    assert "rented_bike_count" not in all_features
    assert "high_demand" not in all_features
    assert "functioning_day" not in all_features


def test_scratch_gradient_descent_matches_sklearn() -> None:
    df = engineer_features(load_raw_data(), filter_functioning=True)
    X_train, X_test, y_train, y_test = split_supervised_data(df, target_col="rented_bike_count")

    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    scratch = ScratchGradientDescentRegressor(learning_rate=0.05, n_iterations=1500).fit(X_train_t, y_train.to_numpy())
    ols = LinearRegression().fit(X_train_t, y_train.to_numpy())

    r2_scratch = r2_score(y_test, scratch.predict(X_test_t))
    r2_ols = r2_score(y_test, ols.predict(X_test_t))

    assert scratch.loss_history_[-1] < scratch.loss_history_[0]
    assert abs(r2_scratch - r2_ols) < 0.005


def test_scratch_kmeans_matches_sklearn_inertia() -> None:
    df = engineer_features(load_raw_data(), filter_functioning=True)
    X_scaled = StandardScaler().fit_transform(df[CLUSTERING_FEATURES])

    sk = KMeans(n_clusters=4, n_init=20, random_state=42).fit(X_scaled)
    scratch = ScratchKMeans(n_clusters=4, random_state=42).fit(X_scaled)

    diff_ratio = abs(scratch.inertia_ - sk.inertia_) / sk.inertia_
    assert diff_ratio < 0.05
    assert len(np.unique(scratch.labels_)) == 4


def test_apriori_rules_are_valid() -> None:
    df = engineer_features(load_raw_data(), filter_functioning=True)
    txs = _discretize_transactions(df)
    freq = find_frequent_itemsets(txs, min_support=0.05, max_len=3)
    rules = generate_association_rules(freq, min_confidence=0.55, min_lift=1.5)

    assert not rules.empty
    assert ((rules["support"] > 0) & (rules["support"] <= 1)).all()
    assert ((rules["confidence"] > 0) & (rules["confidence"] <= 1)).all()
    assert (rules["lift"] > 1).all()


def test_saved_models_predict_cleanly() -> None:
    assert (MODELS_DIR / "best_regressor.joblib").exists()
    assert (MODELS_DIR / "best_classifier.joblib").exists()
    assert (MODELS_DIR / "kmeans_pipeline.joblib").exists()
    assert (TABLES_DIR / "summary_metrics.json").exists()

    sample = build_single_input_row(
        hour=18,
        month=7,
        day_of_week=2,
        is_holiday=False,
        temperature=24.0,
        humidity=52.0,
        wind_speed=1.8,
        visibility=1800.0,
        dew_point_temp=13.5,
        solar_radiation=0.6,
        rainfall=0.0,
        snowfall=0.0,
        seasons="Summer",
    )
    reg = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "best_classifier.joblib")
    km_bundle = joblib.load(MODELS_DIR / "kmeans_pipeline.joblib")

    pred = float(reg.predict(sample)[0])
    proba = float(clf.predict_proba(sample)[0][1])
    assert np.isfinite(pred)
    assert 0.0 <= proba <= 1.0

    km_row = pd.DataFrame(
        [
            {
                "temperature": 24.0,
                "humidity": 52.0,
                "wind_speed": 1.8,
                "solar_radiation": 0.6,
                "rainfall": 0.0,
                "rented_bike_count": max(0.0, pred),
            }
        ]
    )[km_bundle["features"]]
    cid = int(km_bundle["pipeline"].predict(km_row)[0])
    assert cid in km_bundle["cluster_names"]


def test_streamlit_app_runs_without_exception() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=30)
    assert not at.exception
