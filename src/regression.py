"""Saatlik bisiklet talebi regresyon modelleri ve sıfırdan Gradyan Azalma (Bölüm 7–8)."""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import CV_FOLDS, MODELS_DIR, PALETTE, RANDOM_STATE
from src.preprocessing import (
    build_preprocessor,
    engineer_features,
    load_raw_data,
    split_supervised_data,
)
from src.utils import configure_plot_style, save_csv, save_figure, save_json


class ScratchGradientDescentRegressor:
    """NumPy ile sıfırdan yazılmış toplu gradyan azalma (Batch Gradient Descent) regresyonu."""

    def __init__(self, learning_rate: float = 0.05, n_iterations: int = 1500) -> None:
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchGradientDescentRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        # Sayısal kararlılık için dahili standardizasyon (sadece eğitim verisinden hesaplanır)
        self._mean = X_arr.mean(axis=0)
        self._std = X_arr.std(axis=0)
        self._std[self._std == 0] = 1.0
        X_scaled = (X_arr - self._mean) / self._std

        n_samples, n_features = X_scaled.shape
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []

        for _ in range(self.n_iterations):
            preds = X_scaled @ self.weights_ + self.bias_
            error = preds - y_arr
            mse = float(np.mean(error**2))
            self.loss_history_.append(mse)

            grad_w = (2.0 / n_samples) * (X_scaled.T @ error)
            grad_b = (2.0 / n_samples) * float(np.sum(error))

            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self._mean is None or self._std is None:
            raise RuntimeError("Model tahmin öncesi fit() edilmelidir.")
        X_arr = np.asarray(X, dtype=np.float64)
        X_scaled = (X_arr - self._mean) / self._std
        return X_scaled @ self.weights_ + self.bias_


def _get_regression_models() -> dict[str, Any]:
    return {
        "Doğrusal Regresyon (OLS)": LinearRegression(),
        "Ridge Regresyon (L2)": RidgeCV(alphas=[0.1, 1.0, 10.0, 50.0, 100.0]),
        "Lasso Regresyon (L1)": LassoCV(alphas=[0.1, 0.5, 1.0, 5.0, 10.0], max_iter=10000, random_state=RANDOM_STATE),
        "Karar Ağacı": DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE),
        "Rastgele Orman": RandomForestRegressor(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradyan Artırma": GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.08,
            max_depth=5,
            random_state=RANDOM_STATE,
        ),
    }


def _plot_model_comparison(results_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ordered = results_df.sort_values("test_r2", ascending=True)
    colors = [
        PALETTE["primary"] if i == len(ordered) - 1 else PALETTE["secondary"]
        for i in range(len(ordered))
    ]

    bars1 = axes[0].barh(ordered["model"], ordered["test_r2"], color=colors, height=0.62)
    axes[0].set_title("Test R² Karşılaştırması (Yüksek = Daha İyi)")
    axes[0].set_xlabel("R² Skoru")
    axes[0].set_xlim(0, 1.05)
    for bar, val in zip(bars1, ordered["test_r2"]):
        axes[0].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9.5, fontweight="bold")

    bars2 = axes[1].barh(ordered["model"], ordered["test_rmse"], color=colors, height=0.62)
    axes[1].set_title("Test RMSE Karşılaştırması (Düşük = Daha İyi)")
    axes[1].set_xlabel("RMSE (Bisiklet Sayısı)")
    max_rmse = float(ordered["test_rmse"].max())
    axes[1].set_xlim(0, max_rmse * 1.18)
    for bar, val in zip(bars2, ordered["test_rmse"]):
        axes[1].text(val + max_rmse * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9.5, fontweight="bold")

    fig.suptitle("Regresyon Algoritmalarının Performans Karşılaştırması (Ayrılmış Test Kümesi)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "05_regresyon_karsilastirma.png")


def _plot_actual_vs_pred(
    y_test: pd.Series, y_pred: np.ndarray, model_name: str, test_r2: float, test_rmse: float
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    residuals = np.asarray(y_test) - y_pred

    axes[0].scatter(y_test, y_pred, s=14, alpha=0.40, color=PALETTE["primary"], edgecolors="none")
    max_val = max(float(np.max(y_test)), float(np.max(y_pred)))
    axes[0].plot([0, max_val], [0, max_val], color=PALETTE["danger"], linestyle="--", linewidth=2, label="Mükemmel Tahmin (y = ŷ)")
    axes[0].set_title(f"{model_name}: Gerçek vs Tahmin\n(R² = {test_r2:.3f}, RMSE = {test_rmse:.1f})")
    axes[0].set_xlabel("Gerçek Kiralama Sayısı")
    axes[0].set_ylabel("Tahmin Edilen Kiralama Sayısı")
    axes[0].legend(loc="upper left")

    axes[1].hist(residuals, bins=40, color=PALETTE["secondary"], edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=2, label="Sıfır Hata")
    axes[1].axvline(float(np.mean(residuals)), color=PALETTE["accent"], linestyle=":", linewidth=2, label=f"Ort. Hata: {np.mean(residuals):.1f}")
    axes[1].set_title("Hata (Residual) Dağılımı")
    axes[1].set_xlabel("Hata = Gerçek − Tahmin")
    axes[1].set_ylabel("Frekans")
    axes[1].legend(loc="upper right")

    fig.suptitle("En İyi Regresyon Modelinin Hata ve Uyum Analizi", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "06_regresyon_gercek_vs_tahmin.png")


def _plot_gradient_descent(gd_model: ScratchGradientDescentRegressor, comparison: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))
    rmse_hist = np.sqrt(gd_model.loss_history_)
    axes[0].plot(range(1, len(rmse_hist) + 1), rmse_hist, color=PALETTE["primary"], linewidth=2.4)
    axes[0].set_title("Sıfırdan Gradyan Azalma Yakınsama Eğrisi")
    axes[0].set_xlabel("İterasyon Sayısı")
    axes[0].set_ylabel("Eğitim RMSE (Bisiklet)")
    axes[0].annotate(
        f"Son RMSE: {rmse_hist[-1]:.1f}",
        xy=(len(rmse_hist), rmse_hist[-1]),
        xytext=(len(rmse_hist) * 0.55, rmse_hist[0] * 0.72),
        arrowprops={"arrowstyle": "->", "color": PALETTE["accent"], "lw": 1.8},
        fontsize=10,
        fontweight="bold",
        color=PALETTE["accent"],
    )

    labels = ["NumPy Gradyan Azalma\n(Sıfırdan)", "Scikit-Learn\nLinearRegression (OLS)"]
    r2_vals = [comparison["scratch_gd_r2"], comparison["sklearn_ols_r2"]]
    rmse_vals = [comparison["scratch_gd_rmse"], comparison["sklearn_ols_rmse"]]

    x = np.arange(len(labels))
    width = 0.35
    ax_r2 = axes[1]
    ax_rmse = ax_r2.twinx()

    b1 = ax_r2.bar(x - width / 2, r2_vals, width, color=PALETTE["primary"], label="Test R²")
    b2 = ax_rmse.bar(x + width / 2, rmse_vals, width, color=PALETTE["accent"], label="Test RMSE")
    ax_r2.set_xticks(x)
    ax_r2.set_xticklabels(labels)
    ax_r2.set_ylabel("Test R²", color=PALETTE["primary"])
    ax_rmse.set_ylabel("Test RMSE", color=PALETTE["accent"])
    ax_r2.set_ylim(0, 1.0)
    ax_rmse.set_ylim(0, max(rmse_vals) * 1.35)
    ax_r2.set_title("Sıfırdan NumPy vs Scikit-Learn Doğrulaması")

    for bar, v in zip(b1, r2_vals):
        ax_r2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    for bar, v in zip(b2, rmse_vals):
        ax_rmse.text(bar.get_x() + bar.get_width() / 2, v + 12, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Bölüm 8: Gradyan Azalma Algoritmasının Sıfırdan Uygulanması ve Doğrulanması", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "07_gradyan_azalma_yakinsama.png")


def run_regression() -> dict[str, Any]:
    """Regresyon karşılaştırmasını ve sıfırdan gradyan azalma doğrulamasını çalıştırır."""
    configure_plot_style()
    df = engineer_features(load_raw_data(), filter_functioning=True)
    X_train, X_test, y_train, y_test = split_supervised_data(df, target_col="rented_bike_count", stratify=False)

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in _get_regression_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["r2", "neg_root_mean_squared_error"],
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        neg_rate = float(np.mean(y_pred < 0))

        # Tahminler raporlamada ham bırakılır; negatif oran yorum için ayrıca kaydedilir
        row = {
            "model": name,
            "cv_r2": round(float(cv_scores["test_r2"].mean()), 4),
            "cv_rmse": round(float(-cv_scores["test_neg_root_mean_squared_error"].mean()), 2),
            "test_r2": round(float(r2_score(y_test, y_pred)), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
            "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
            "negatif_tahmin_orani": round(neg_rate * 100.0, 2),
        }
        rows.append(row)
        fitted_pipelines[name] = pipeline

    results_df = pd.DataFrame(rows).sort_values("test_r2", ascending=False).reset_index(drop=True)
    save_csv(results_df, "regression_results.csv", index=False)

    best_name = str(results_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_name]
    best_preds = best_pipeline.predict(X_test)
    best_r2 = float(results_df.iloc[0]["test_r2"])
    best_rmse = float(results_df.iloc[0]["test_rmse"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODELS_DIR / "best_regressor.joblib", compress=3)

    # Sıfırdan NumPy Gradyan Azalma vs Scikit-Learn OLS karşılaştırması
    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    scratch_gd = ScratchGradientDescentRegressor(learning_rate=0.05, n_iterations=1500)
    scratch_gd.fit(X_train_t, y_train.to_numpy())
    gd_preds = scratch_gd.predict(X_test_t)

    ols = LinearRegression()
    ols.fit(X_train_t, y_train.to_numpy())
    ols_preds = ols.predict(X_test_t)

    gd_comparison = {
        "scratch_gd_r2": round(float(r2_score(y_test, gd_preds)), 4),
        "scratch_gd_rmse": round(float(np.sqrt(mean_squared_error(y_test, gd_preds))), 2),
        "sklearn_ols_r2": round(float(r2_score(y_test, ols_preds)), 4),
        "sklearn_ols_rmse": round(float(np.sqrt(mean_squared_error(y_test, ols_preds))), 2),
        "r2_abs_diff": round(float(abs(r2_score(y_test, gd_preds) - r2_score(y_test, ols_preds))), 6),
        "initial_train_rmse": round(float(np.sqrt(scratch_gd.loss_history_[0])), 2),
        "final_train_rmse": round(float(np.sqrt(scratch_gd.loss_history_[-1])), 2),
        "iterations": scratch_gd.n_iterations,
        "learning_rate": scratch_gd.learning_rate,
    }
    save_json(gd_comparison, "scratch_gd_comparison.json")

    _plot_model_comparison(results_df)
    _plot_actual_vs_pred(y_test, best_preds, best_name, best_r2, best_rmse)
    _plot_gradient_descent(scratch_gd, gd_comparison)

    return {
        "best_model": best_name,
        "best_test_r2": best_r2,
        "best_test_rmse": best_rmse,
        "best_test_mae": float(results_df.iloc[0]["test_mae"]),
        "results": rows,
        "scratch_gd_comparison": gd_comparison,
    }


if __name__ == "__main__":
    summary = run_regression()
    print(
        f"Regresyon tamamlandı: En iyi model = {summary['best_model']} "
        f"(R² = {summary['best_test_r2']:.4f}, RMSE = {summary['best_test_rmse']:.2f})"
    )
