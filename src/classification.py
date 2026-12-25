"""Yoğun talep saati ikili sınıflandırma modelleri (Bölüm 9–10)."""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from src.config import CV_FOLDS, DISPLAY_LABELS, MODELS_DIR, PALETTE, RANDOM_STATE, TABLES_DIR
from src.preprocessing import (
    build_preprocessor,
    engineer_features,
    get_feature_columns,
    get_transformed_feature_names,
    load_raw_data,
    split_supervised_data,
)
from src.utils import configure_plot_style, save_csv, save_figure


def _get_classifiers() -> dict[str, Any]:
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Karar Ağacı (Gini)": DecisionTreeClassifier(
            criterion="gini", max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Karar Ağacı (Entropi)": DecisionTreeClassifier(
            criterion="entropy", max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "K-En Yakın Komşu (KNN)": KNeighborsClassifier(n_neighbors=11),
        "Rastgele Orman": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradyan Artırma": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
    }


def _pretty_feature_name(raw_name: str) -> str:
    if raw_name.startswith("seasons_"):
        season_map = {
            "seasons_Winter": "Mevsim: Kış",
            "seasons_Spring": "Mevsim: İlkbahar",
            "seasons_Summer": "Mevsim: Yaz",
            "seasons_Autumn": "Mevsim: Sonbahar",
        }
        return season_map.get(raw_name, raw_name)
    return DISPLAY_LABELS.get(raw_name, raw_name)


def _plot_roc_and_metrics(
    results_df: pd.DataFrame, roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[0].plot(fpr, tpr, linewidth=2.1, label=f"{name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=PALETTE["muted"], linewidth=1.4, label="Rastgele Tahmin (0.500)")
    axes[0].set_title("ROC Eğrileri Karşılaştırması")
    axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[0].set_ylabel("Doğru Pozitif Oranı (TPR)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    ordered = results_df.sort_values("test_f1", ascending=True)
    y_pos = np.arange(len(ordered))
    h = 0.36
    axes[1].barh(y_pos - h / 2, ordered["test_f1"], h, color=PALETTE["primary"], label="Test F1")
    axes[1].barh(y_pos + h / 2, ordered["test_roc_auc"], h, color=PALETTE["accent"], label="Test ROC-AUC")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ordered["model"])
    axes[1].set_xlim(0.5, 1.08)
    axes[1].set_xlabel("Skor")
    axes[1].set_title("F1 ve ROC-AUC Skor Karşılaştırması")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    for i, (f1_v, auc_v) in enumerate(zip(ordered["test_f1"], ordered["test_roc_auc"])):
        axes[1].text(f1_v + 0.008, i - h / 2, f"{f1_v:.3f}", va="center", fontsize=8.2)
        axes[1].text(auc_v + 0.008, i + h / 2, f"{auc_v:.3f}", va="center", fontsize=8.2)

    fig.suptitle("Yoğun Talep (≥1000 Bisiklet/Saat) Sınıflandırma Performansı", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "08_siniflandirma_roc_ve_karsilastirma.png")


def _plot_confusion_and_importance(
    best_pipeline: Pipeline, best_name: str, y_test: pd.Series, y_pred: np.ndarray
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    cm = confusion_matrix(y_test, y_pred)
    labels = ["Normal\n(<1000)", "Yoğun\n(≥1000)"]
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(labels)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Tahmin Edilen Sınıf")
    axes[0].set_ylabel("Gerçek Sınıf")
    axes[0].set_title(f"{best_name}: Karmaşıklık Matrisi")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm.sum() * 100
            axes[0].text(
                j,
                i,
                f"{cm[i, j]}\n(%{pct:.1f})",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else PALETTE["dark"],
                fontsize=12,
                fontweight="bold",
            )
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    model = best_pipeline.named_steps["model"]
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feat_names = [_pretty_feature_name(f) for f in get_transformed_feature_names(preprocessor)]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title_txt = f"{best_name}: En Önemli 12 Öznitelik"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        title_txt = f"{best_name}: En Büyük Katsayılar (|β|)"
    else:
        importances = np.zeros(len(feat_names))
        title_txt = "Öznitelik Önemi"

    imp_df = (
        pd.DataFrame({"ozellik": feat_names, "onem": importances})
        .sort_values("onem", ascending=False)
        .head(12)
        .sort_values("onem", ascending=True)
    )
    axes[1].barh(imp_df["ozellik"], imp_df["onem"], color=PALETTE["primary"], height=0.65)
    axes[1].set_title(title_txt)
    axes[1].set_xlabel("Göreli Önem")

    fig.suptitle("En İyi Sınıflandırma Modelinin Karar Analizi", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "09_karisiklik_matrisi_ve_onem.png")


def _plot_tree_depth_experiment(
    X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold
) -> pd.DataFrame:
    depths = [2, 3, 4, 6, 8, 10, 12, 16, 20]
    rows: list[dict[str, Any]] = []

    for criterion in ("gini", "entropy"):
        for d in depths:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("model", DecisionTreeClassifier(criterion=criterion, max_depth=d, random_state=RANDOM_STATE)),
                ]
            )
            cv_f1 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean())
            pipe.fit(X_train, y_train)
            train_f1 = float(f1_score(y_train, pipe.predict(X_train)))
            rows.append(
                {
                    "kriter": criterion,
                    "derinlik": d,
                    "egitim_f1": round(train_f1, 4),
                    "cv_f1": round(cv_f1, 4),
                }
            )

    exp_df = pd.DataFrame(rows)
    save_csv(exp_df, "decision_tree_depth_experiment.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    for criterion, color, label_tr in [
        ("gini", PALETTE["primary"], "Gini"),
        ("entropy", PALETTE["accent"], "Entropi"),
    ]:
        sub = exp_df[exp_df["kriter"] == criterion]
        ax.plot(sub["derinlik"], sub["egitim_f1"], linestyle="--", marker="s", markersize=5, alpha=0.65, color=color, label=f"{label_tr} (Eğitim F1)")
        ax.plot(sub["derinlik"], sub["cv_f1"], linestyle="-", marker="o", markersize=6, linewidth=2.4, color=color, label=f"{label_tr} (5-Kat CV F1)")

    ax.axvline(8, color=PALETTE["muted"], linestyle=":", linewidth=1.8, label="Seçilen Derinlik (8)")
    ax.set_title("Bölüm 10: Gini vs Entropi Karar Ağaçlarında Derinlik ve Aşırı Öğrenme (Overfitting)")
    ax.set_xlabel("Maksimum Ağaç Derinliği (max_depth)")
    ax.set_ylabel("F1 Skoru")
    ax.set_xticks(depths)
    ax.legend(ncol=2, loc="lower right", fontsize=9)
    plt.tight_layout()
    save_figure(fig, "10_karar_agaci_gini_vs_entropi.png")
    return exp_df


def run_classification() -> dict[str, Any]:
    """İkili yoğun talep sınıflandırma sürecini uçtan uca çalıştırır."""
    configure_plot_style()
    df = engineer_features(load_raw_data(), filter_functioning=True)
    X_train, X_test, y_train, y_test = split_supervised_data(df, target_col="high_demand", stratify=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in _get_classifiers().items():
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
            scoring=["f1", "roc_auc"],
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        auc_val = float(roc_auc_score(y_test, y_proba))
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc_val)

        rows.append(
            {
                "model": name,
                "cv_f1": round(float(cv_scores["test_f1"].mean()), 4),
                "cv_roc_auc": round(float(cv_scores["test_roc_auc"].mean()), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_precision": round(float(precision_score(y_test, y_pred)), 4),
                "test_recall": round(float(recall_score(y_test, y_pred)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred)), 4),
                "test_roc_auc": round(auc_val, 4),
            }
        )
        fitted_pipelines[name] = pipeline

    results_df = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    save_csv(results_df, "classification_results.csv", index=False)

    best_name = str(results_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_name]
    best_preds = best_pipeline.predict(X_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODELS_DIR / "best_classifier.joblib", compress=3)

    # Okunabilir IF-THEN karar ağacı kuralları (derinlik=3, gerçek fiziksel birimlerle)
    num_cols, cat_cols = get_feature_columns()
    X_rule = pd.get_dummies(X_train[num_cols + cat_cols], columns=cat_cols, dtype=float)
    rule_tree = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=20, random_state=RANDOM_STATE)
    rule_tree.fit(X_rule, y_train)
    rule_features = [_pretty_feature_name(f) for f in X_rule.columns]
    tree_rules_text = export_text(rule_tree, feature_names=rule_features, decimals=2)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "decision_tree_rules.txt").write_text(tree_rules_text, encoding="utf-8")

    _plot_roc_and_metrics(results_df, roc_data)
    _plot_confusion_and_importance(best_pipeline, best_name, y_test, best_preds)
    _plot_tree_depth_experiment(X_train, y_train, cv)

    return {
        "best_model": best_name,
        "best_test_f1": float(results_df.iloc[0]["test_f1"]),
        "best_test_roc_auc": float(results_df.iloc[0]["test_roc_auc"]),
        "best_test_accuracy": float(results_df.iloc[0]["test_accuracy"]),
        "results": rows,
    }


if __name__ == "__main__":
    summary = run_classification()
    print(
        f"Sınıflandırma tamamlandı: En iyi model = {summary['best_model']} "
        f"(ROC-AUC = {summary['best_test_roc_auc']:.4f}, F1 = {summary['best_test_f1']:.4f})"
    )
