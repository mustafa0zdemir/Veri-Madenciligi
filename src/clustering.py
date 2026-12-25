"""K-Means, sıfırdan K-Means (NumPy) ve Hiyerarşik Kümeleme (Bölüm 11)."""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLUSTERING_FEATURES, DISPLAY_LABELS, MODELS_DIR, PALETTE, RANDOM_STATE
from src.preprocessing import engineer_features, load_raw_data
from src.utils import configure_plot_style, save_csv, save_figure, save_json


class ScratchKMeans:
    """NumPy ile sıfırdan k-means++ başlatmalı K-Means kümeleme algoritması."""

    def __init__(self, n_clusters: int = 4, max_iter: int = 300, tol: float = 1e-4, random_state: int = RANDOM_STATE) -> None:
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples = X.shape[0]
        centers = np.empty((self.n_clusters, X.shape[1]), dtype=np.float64)
        first_idx = rng.integers(0, n_samples)
        centers[0] = X[first_idx]

        for k in range(1, self.n_clusters):
            dists_sq = np.min(
                np.sum((X[:, None, :] - centers[None, :k, :]) ** 2, axis=2),
                axis=1,
            )
            total = dists_sq.sum()
            if total == 0:
                centers[k] = X[rng.integers(0, n_samples)]
            else:
                probs = dists_sq / total
                next_idx = rng.choice(n_samples, p=probs)
                centers[k] = X[next_idx]
        return centers

    def fit(self, X: np.ndarray) -> "ScratchKMeans":
        X_arr = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        centers = self._init_kmeans_pp(X_arr, rng)
        labels = np.zeros(X_arr.shape[0], dtype=int)

        for it in range(1, self.max_iter + 1):
            dists_sq = np.sum((X_arr[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists_sq, axis=1)

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = X_arr[mask].mean(axis=0)
                else:
                    new_centers[k] = X_arr[rng.integers(0, X_arr.shape[0])]

            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            self.n_iter_ = it
            if shift < self.tol:
                break

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = float(np.sum((X_arr - centers[labels]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model tahmin öncesi fit() edilmelidir.")
        X_arr = np.asarray(X, dtype=np.float64)
        dists_sq = np.sum((X_arr[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
        return np.argmin(dists_sq, axis=1)


def _assign_cluster_names(profiles_df: pd.DataFrame) -> dict[int, str]:
    """Küme merkezlerinin gerçek istatistiklerine göre dinamik Türkçe profil adı atar."""
    names: dict[int, str] = {}
    remaining = set(profiles_df["kume_id"].astype(int).tolist())

    # 1. En yüksek yağış ortalamasına sahip küme
    rain_id = int(profiles_df.loc[profiles_df["kume_id"].isin(remaining)].sort_values("rainfall", ascending=False).iloc[0]["kume_id"])
    names[rain_id] = "Yağışlı ve Nemli Saatler"
    remaining.remove(rain_id)

    # 2. En yüksek kiralama talebine sahip küme
    peak_id = int(profiles_df.loc[profiles_df["kume_id"].isin(remaining)].sort_values("rented_bike_count", ascending=False).iloc[0]["kume_id"])
    names[peak_id] = "Sıcak / Yoğun Kullanım"
    remaining.remove(peak_id)

    # 3. En düşük sıcaklık ortalamasına sahip küme
    cold_id = int(profiles_df.loc[profiles_df["kume_id"].isin(remaining)].sort_values("temperature", ascending=True).iloc[0]["kume_id"])
    names[cold_id] = "Soğuk ve Düşük Talep"
    remaining.remove(cold_id)

    # 4. Kalan küme(ler)
    for idx, cid in enumerate(sorted(remaining)):
        if len(remaining) == 1:
            names[cid] = "Güneşli / Ilıman Orta Talep"
        else:
            names[cid] = f"Ilıman Profil {idx + 1}"

    return names


def _plot_elbow_silhouette(k_values: list[int], wcss: list[float], sils: list[float], chosen_k: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9))

    axes[0].plot(k_values, wcss, marker="o", linewidth=2.4, color=PALETTE["primary"])
    axes[0].axvline(chosen_k, color=PALETTE["accent"], linestyle="--", linewidth=1.8, label=f"Seçilen k = {chosen_k}")
    axes[0].set_title("Dirsek (Elbow) Yöntemi — WCSS")
    axes[0].set_xlabel("Küme Sayısı (k)")
    axes[0].set_ylabel("Küme İçi Hata Kareler Toplamı (Inertia)")
    axes[0].set_xticks(k_values)
    axes[0].legend()

    axes[1].plot(k_values, sils, marker="s", linewidth=2.4, color=PALETTE["secondary"])
    axes[1].axvline(chosen_k, color=PALETTE["accent"], linestyle="--", linewidth=1.8, label=f"Seçilen k = {chosen_k}")
    axes[1].set_title("Silhouette Skoru Karşılaştırması")
    axes[1].set_xlabel("Küme Sayısı (k)")
    axes[1].set_ylabel("Ortalama Silhouette Skoru")
    axes[1].set_xticks(k_values)
    axes[1].legend()

    fig.suptitle("Bölüm 11: K-Means için Optimal Küme Sayısının Belirlenmesi", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "11_kumeleme_elbow_silhouette.png")


def _plot_pca_and_heatmap(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    cluster_names: dict[int, str],
    profiles_df: pd.DataFrame,
    explained_var: np.ndarray,
) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))
    palette = [PALETTE["primary"], PALETTE["accent"], PALETTE["secondary"], PALETTE["warning"], "#7C3AED"]

    for idx, cid in enumerate(sorted(cluster_names.keys())):
        mask = labels == cid
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.45,
            color=palette[idx % len(palette)],
            label=f"Küme {cid}: {cluster_names[cid]} ({mask.sum()})",
        )
    axes[0].set_title("K-Means Kümelerinin 2B PCA İzdüşümü")
    axes[0].set_xlabel(f"PCA 1 (%{explained_var[0]*100:.1f} varyans)")
    axes[0].set_ylabel(f"PCA 2 (%{explained_var[1]*100:.1f} varyans)")
    axes[0].legend(loc="best", fontsize=8.5, markerscale=1.8)

    # Sağ: Standartlaştırılmış özellik ısı haritası
    z_df = pd.DataFrame(X_scaled, columns=CLUSTERING_FEATURES)
    z_df["kume_id"] = labels
    z_means = z_df.groupby("kume_id").mean()
    z_means.index = [f"K{cid}: {cluster_names[int(cid)]}" for cid in z_means.index]
    z_means.columns = [DISPLAY_LABELS[c].replace(" (mm)", "").replace(" (MJ/m²)", "") for c in z_means.columns]

    sns.heatmap(
        z_means,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Standartlaştırılmış Ortalama (Z-skoru)"},
        ax=axes[1],
    )
    axes[1].set_title("Küme Profili Özellik Yoğunlukları (Z-Skoru)")
    plt.setp(axes[1].get_xticklabels(), rotation=28, ha="right")
    plt.setp(axes[1].get_yticklabels(), rotation=0)

    fig.suptitle("Hava Durumu ve Kullanım Profillerine Göre K-Means Segmentasyonu", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "12_kumeleme_profilleri_pca.png")


def _plot_dendrogram(X_scaled: np.ndarray) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_scaled), size=min(120, len(X_scaled)), replace=False)
    Z = linkage(X_scaled[sample_idx], method="ward")

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    dendrogram(Z, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set_title("Hiyerarşik Kümeleme (Ward Yöntemi) Dendrogramı — 120 Örneklem")
    ax.set_xlabel("Örnek / Küme Birleşimi")
    ax.set_ylabel("Ward Uzaklığı")
    plt.tight_layout()
    save_figure(fig, "12b_hiyerarsik_dendrogram.png")


def run_clustering(chosen_k: int = 4) -> dict[str, Any]:
    """K-Means, sıfırdan K-Means ve Hiyerarşik Kümeleme analizini çalıştırır."""
    configure_plot_style()
    df = engineer_features(load_raw_data(), filter_functioning=True)
    X_cluster = df[CLUSTERING_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    k_values = list(range(2, 11))
    wcss: list[float] = []
    sils: list[float] = []
    eval_rows: list[dict[str, Any]] = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=15, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, lbls, sample_size=3000, random_state=RANDOM_STATE))
        wcss.append(float(km.inertia_))
        sils.append(sil)
        eval_rows.append({"k": k, "wcss_inertia": round(float(km.inertia_), 2), "silhouette": round(sil, 4)})

    save_csv(pd.DataFrame(eval_rows), "clustering_k_evaluation.csv", index=False)

    # Nihai K-Means Pipeline
    kmeans_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=chosen_k, n_init=20, random_state=RANDOM_STATE)),
        ]
    )
    labels = kmeans_pipeline.fit_predict(X_cluster)
    sk_kmeans = kmeans_pipeline.named_steps["kmeans"]
    final_sil = float(silhouette_score(X_scaled, labels, sample_size=3000, random_state=RANDOM_STATE))

    # Sıfırdan NumPy K-Means doğrulaması
    scratch_km = ScratchKMeans(n_clusters=chosen_k, random_state=RANDOM_STATE)
    scratch_km.fit(X_scaled)
    ari_scratch = float(adjusted_rand_score(labels, scratch_km.labels_))

    # Hiyerarşik kümeleme (Ward) ile karşılaştırma (tüm aktif saatler yerine bellek dostu 2500 örneklem)
    rng = np.random.default_rng(RANDOM_STATE)
    sub_idx = rng.choice(len(X_scaled), size=min(2500, len(X_scaled)), replace=False)
    agg = AgglomerativeClustering(n_clusters=chosen_k, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled[sub_idx])
    ari_hier = float(adjusted_rand_score(labels[sub_idx], agg_labels))

    # Profil tablosu ve dinamik adlandırma
    prof_df = df[CLUSTERING_FEATURES].copy()
    prof_df["kume_id"] = labels
    summary_df = (
        prof_df.groupby("kume_id")
        .agg(
            saat_sayisi=("rented_bike_count", "count"),
            rented_bike_count=("rented_bike_count", "mean"),
            temperature=("temperature", "mean"),
            humidity=("humidity", "mean"),
            wind_speed=("wind_speed", "mean"),
            solar_radiation=("solar_radiation", "mean"),
            rainfall=("rainfall", "mean"),
        )
        .round(2)
        .reset_index()
    )
    cluster_names = _assign_cluster_names(summary_df)
    summary_df["profil_adi"] = summary_df["kume_id"].map(cluster_names)
    summary_df["pay_yuzde"] = (summary_df["saat_sayisi"] / len(df) * 100).round(2)
    ordered_cols = [
        "kume_id",
        "profil_adi",
        "saat_sayisi",
        "pay_yuzde",
        "rented_bike_count",
        "temperature",
        "humidity",
        "wind_speed",
        "solar_radiation",
        "rainfall",
    ]
    save_csv(summary_df[ordered_cols], "cluster_profiles.csv", index=False)

    comparison = {
        "chosen_k": chosen_k,
        "sklearn_inertia": round(float(sk_kmeans.inertia_), 2),
        "sklearn_silhouette": round(final_sil, 4),
        "scratch_kmeans_inertia": round(float(scratch_km.inertia_), 2),
        "scratch_kmeans_iterations": int(scratch_km.n_iter_),
        "inertia_diff_pct": round(
            float(abs(scratch_km.inertia_ - sk_kmeans.inertia_) / sk_kmeans.inertia_ * 100.0), 4
        ),
        "ari_kmeans_vs_scratch": round(ari_scratch, 4),
        "ari_kmeans_vs_hierarchical_ward": round(ari_hier, 4),
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
    }
    save_json(comparison, "clustering_comparison.json")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": kmeans_pipeline, "features": CLUSTERING_FEATURES, "cluster_names": cluster_names},
        MODELS_DIR / "kmeans_pipeline.joblib",
        compress=3,
    )

    pca_check = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_scaled)
    _plot_elbow_silhouette(k_values, wcss, sils, chosen_k)
    _plot_pca_and_heatmap(X_scaled, labels, cluster_names, summary_df, pca_check.explained_variance_ratio_)
    _plot_dendrogram(X_scaled)

    return {
        "chosen_k": chosen_k,
        "silhouette": round(final_sil, 4),
        "ari_scratch": round(ari_scratch, 4),
        "ari_hierarchical": round(ari_hier, 4),
        "cluster_names": cluster_names,
        "comparison": comparison,
    }


if __name__ == "__main__":
    summary = run_clustering()
    print(
        f"Kümeleme tamamlandı: k={summary['chosen_k']}, Silhouette={summary['silhouette']:.4f}, "
        f"ARI(KMeans vs Scratch)={summary['ari_scratch']:.4f}"
    )
