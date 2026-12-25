"""Keşifsel veri analizi (EDA) istatistikleri ve görselleştirmeleri (Bölüm 3 & 6)."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DISPLAY_LABELS,
    HIGH_DEMAND_THRESHOLD,
    PALETTE,
    SEASON_COLORS,
)
from src.preprocessing import audit_data, engineer_features, load_raw_data
from src.utils import configure_plot_style, save_csv, save_figure, save_json


def _plot_target_and_seasons(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Sol: Kiralama sayısı dağılımı
    sns.histplot(
        df["rented_bike_count"],
        bins=40,
        kde=True,
        color=PALETTE["primary"],
        edgecolor="white",
        alpha=0.82,
        ax=axes[0],
    )
    mean_val = df["rented_bike_count"].mean()
    median_val = df["rented_bike_count"].median()
    axes[0].axvline(
        mean_val,
        color=PALETTE["accent"],
        linestyle="--",
        linewidth=2,
        label=f"Ortalama: {mean_val:.0f}",
    )
    axes[0].axvline(
        median_val,
        color=PALETTE["secondary"],
        linestyle=":",
        linewidth=2,
        label=f"Medyan: {median_val:.0f}",
    )
    axes[0].axvline(
        HIGH_DEMAND_THRESHOLD,
        color=PALETTE["danger"],
        linestyle="-.",
        linewidth=1.8,
        label=f"Yoğun Eşik: {HIGH_DEMAND_THRESHOLD}",
    )
    axes[0].set_title("Saatlik Bisiklet Kiralama Dağılımı (Aktif Saatler)")
    axes[0].set_xlabel("Kiralanan Bisiklet Sayısı")
    axes[0].set_ylabel("Frekans (Saat)")
    axes[0].legend(loc="upper right", fontsize=9)

    # Sağ: Mevsimlere göre kutu grafiği
    season_order = ["Kış", "İlkbahar", "Yaz", "Sonbahar"]
    sns.boxplot(
        data=df,
        x="season_tr",
        y="rented_bike_count",
        hue="season_tr",
        order=season_order,
        palette=SEASON_COLORS,
        legend=False,
        width=0.58,
        ax=axes[1],
    )
    axes[1].set_title("Mevsimlere Göre Saatlik Talep Dağılımı")
    axes[1].set_xlabel("Mevsim")
    axes[1].set_ylabel("Kiralanan Bisiklet Sayısı")

    fig.suptitle(
        "Seul Bisiklet Paylaşım Verisi: Hedef Değişken ve Mevsimsel Profil",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "01_hedef_dagilimi_ve_mevsimler.png")


def _plot_hourly_profile(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)

    # Sol: Hafta içi vs Hafta sonu ortalama talep
    df_tmp = df.copy()
    df_tmp["gun_tipi"] = np.where(df_tmp["is_weekend"] == 1, "Hafta Sonu", "Hafta İçi")
    hourly_type = df_tmp.groupby(["hour", "gun_tipi"], as_index=False)["rented_bike_count"].mean()

    sns.lineplot(
        data=hourly_type,
        x="hour",
        y="rented_bike_count",
        hue="gun_tipi",
        marker="o",
        linewidth=2.5,
        palette={"Hafta İçi": PALETTE["primary"], "Hafta Sonu": PALETTE["accent"]},
        ax=axes[0],
    )
    axes[0].axvspan(7, 9, color=PALETTE["secondary"], alpha=0.08, label="Sabah Pik (07–09)")
    axes[0].axvspan(17, 19, color=PALETTE["danger"], alpha=0.08, label="Akşam Pik (17–19)")
    axes[0].set_title("Hafta İçi ve Hafta Sonu Saatlik Talep")
    axes[0].set_xlabel("Saat (0–23)")
    axes[0].set_ylabel("Ortalama Kiralama Sayısı")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(loc="upper left", fontsize=9)

    # Sağ: Mevsim bazlı saatlik talep
    hourly_season = df_tmp.groupby(["hour", "season_tr"], as_index=False)["rented_bike_count"].mean()
    for season_name in ["Kış", "İlkbahar", "Yaz", "Sonbahar"]:
        subset = hourly_season[hourly_season["season_tr"] == season_name]
        axes[1].plot(
            subset["hour"],
            subset["rented_bike_count"],
            marker="o",
            markersize=4,
            linewidth=2.2,
            color=SEASON_COLORS[season_name],
            label=season_name,
        )
    axes[1].set_title("Mevsimlere Göre Saatlik Ortalama Talep")
    axes[1].set_xlabel("Saat (0–23)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(title="Mevsim", loc="upper left", fontsize=9)

    fig.suptitle(
        "İşe Gidiş-Dönüş Zirveleri ve Mevsimsel Saatlik Talep Örüntüleri",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "02_saatlik_talep_profili.png")


def _plot_weather_effects(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Sol: Sıcaklık vs Talep
    for season_name in ["Kış", "İlkbahar", "Yaz", "Sonbahar"]:
        subset = df[df["season_tr"] == season_name]
        axes[0].scatter(
            subset["temperature"],
            subset["rented_bike_count"],
            s=12,
            alpha=0.35,
            color=SEASON_COLORS[season_name],
            label=season_name,
        )
    sns.regplot(
        data=df,
        x="temperature",
        y="rented_bike_count",
        scatter=False,
        order=2,
        color=PALETTE["dark"],
        line_kws={"linewidth": 2.4, "linestyle": "--", "label": "Eğilim (2. derece)"},
        ax=axes[0],
    )
    axes[0].set_title("Sıcaklık ve Bisiklet Talebi İlişkisi")
    axes[0].set_xlabel("Sıcaklık (°C)")
    axes[0].set_ylabel("Kiralanan Bisiklet Sayısı")
    axes[0].legend(loc="upper left", fontsize=8.5, markerscale=1.8)

    # Sağ: Yağış durumuna göre talep karşılaştırması
    df_tmp = df.copy()
    df_tmp["yagis_durumu"] = np.where(df_tmp["is_raining"] == 1, "Yağışlı (>0 mm)", "Kuru (0 mm)")
    order = ["Kuru (0 mm)", "Yağışlı (>0 mm)"]
    sns.boxplot(
        data=df_tmp,
        x="yagis_durumu",
        y="rented_bike_count",
        hue="yagis_durumu",
        order=order,
        palette={"Kuru (0 mm)": PALETTE["primary"], "Yağışlı (>0 mm)": PALETTE["secondary"]},
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    dry_mean = df_tmp.loc[df_tmp["is_raining"] == 0, "rented_bike_count"].mean()
    rain_mean = df_tmp.loc[df_tmp["is_raining"] == 1, "rented_bike_count"].mean()
    drop_pct = (1.0 - rain_mean / dry_mean) * 100.0
    axes[1].set_title(f"Yağışın Talebe Etkisi (Ortalama %{drop_pct:.1f} Düşüş)")
    axes[1].set_xlabel("Yağış Durumu")
    axes[1].set_ylabel("Kiralanan Bisiklet Sayısı")
    axes[1].text(
        0,
        df_tmp["rented_bike_count"].max() * 0.93,
        f"Ort: {dry_mean:.0f}",
        ha="center",
        fontweight="bold",
        color=PALETTE["primary"],
    )
    axes[1].text(
        1,
        df_tmp["rented_bike_count"].max() * 0.93,
        f"Ort: {rain_mean:.0f}",
        ha="center",
        fontweight="bold",
        color=PALETTE["secondary"],
    )

    fig.suptitle(
        "Hava Koşullarının (Sıcaklık ve Yağış) Bisiklet Kullanımına Etkisi",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "03_sicaklik_ve_hava_etkisi.png")


def _plot_correlation_matrix(df: pd.DataFrame) -> None:
    corr_cols = [
        "rented_bike_count",
        "hour",
        "temperature",
        "dew_point_temp",
        "humidity",
        "wind_speed",
        "visibility",
        "solar_radiation",
        "rainfall",
        "snowfall",
        "is_weekend",
        "is_holiday",
    ]
    corr = df[corr_cols].corr()
    labels = [DISPLAY_LABELS[c].replace(" (10m)", "").replace(" (MJ/m²)", "") for c in corr_cols]

    fig, ax = plt.subplots(figsize=(11.0, 8.6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.6,
        linecolor="white",
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 9},
        ax=ax,
    )
    ax.set_title(
        "Sayısal Değişkenler Korelasyon Isı Haritası\n"
        "(Not: Sıcaklık ile Çiy Noktası arasındaki yüksek çoklu doğrusal bağlantıya dikkat)",
        pad=14,
    )
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_figure(fig, "04_korelasyon_matrisi.png")


def run_eda() -> dict[str, Any]:
    """Tam EDA sürecini çalıştırır, tabloları ve 4 grafiği kaydeder."""
    configure_plot_style()
    raw_df = load_raw_data()
    audit = audit_data(raw_df)
    active_df = engineer_features(raw_df, filter_functioning=True)

    # Betimsel istatistikler
    desc_cols = [
        "rented_bike_count",
        "hour",
        "temperature",
        "humidity",
        "wind_speed",
        "visibility",
        "dew_point_temp",
        "solar_radiation",
        "rainfall",
        "snowfall",
    ]
    desc = active_df[desc_cols].describe().T.round(3)
    desc.insert(0, "degisken", [DISPLAY_LABELS[c] for c in desc.index])
    save_csv(desc, "descriptive_stats.csv", index=False)

    # Mevsimsel özet
    season_summary = (
        active_df.groupby("season_tr")
        .agg(
            kayit_sayisi=("rented_bike_count", "count"),
            ortalama_talep=("rented_bike_count", "mean"),
            medyan_talep=("rented_bike_count", "median"),
            yogun_saat_orani=("high_demand", "mean"),
            ort_sicaklik=("temperature", "mean"),
        )
        .round(2)
        .reset_index()
        .rename(columns={"season_tr": "mevsim"})
    )
    save_csv(season_summary, "season_summary.csv", index=False)

    dry_mean = float(active_df.loc[active_df["is_raining"] == 0, "rented_bike_count"].mean())
    rain_mean = float(active_df.loc[active_df["is_raining"] == 1, "rented_bike_count"].mean())
    audit["dry_mean_demand"] = round(dry_mean, 2)
    audit["rain_mean_demand"] = round(rain_mean, 2)
    audit["rain_drop_pct"] = round((1.0 - rain_mean / dry_mean) * 100.0, 2)
    audit["mean_demand_active"] = round(float(active_df["rented_bike_count"].mean()), 2)
    audit["median_demand_active"] = round(float(active_df["rented_bike_count"].median()), 2)
    audit["max_demand"] = int(active_df["rented_bike_count"].max())
    save_json(audit, "eda_summary.json")

    _plot_target_and_seasons(active_df)
    _plot_hourly_profile(active_df)
    _plot_weather_effects(active_df)
    _plot_correlation_matrix(active_df)

    return audit


if __name__ == "__main__":
    summary = run_eda()
    print(f"EDA tamamlandı: {summary['row_count']} ham satır, {summary['active_rows']} aktif saat.")
