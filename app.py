"""Seul Bisiklet Paylaşım Talebi & Yoğunluk Analizi — Etkileşimli Streamlit Uygulaması."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    FIGURES_DIR,
    HIGH_DEMAND_THRESHOLD,
    MODELS_DIR,
    SEASON_TR_MAP,
    TABLES_DIR,
)
from src.preprocessing import build_single_input_row, engineer_features, load_raw_data

st.set_page_config(
    page_title="Seul Bisiklet Talep Analizi",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_artifacts() -> dict:
    summary_path = TABLES_DIR / "summary_metrics.json"
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    rules_path = TABLES_DIR / "association_rules.csv"
    rules_df = pd.read_csv(rules_path) if rules_path.exists() else pd.DataFrame()

    tree_rules_path = TABLES_DIR / "decision_tree_rules.txt"
    tree_rules = tree_rules_path.read_text(encoding="utf-8") if tree_rules_path.exists() else ""

    return {
        "summary": summary,
        "season_summary": pd.read_csv(TABLES_DIR / "season_summary.csv"),
        "regression_results": pd.read_csv(TABLES_DIR / "regression_results.csv"),
        "classification_results": pd.read_csv(TABLES_DIR / "classification_results.csv"),
        "cluster_profiles": pd.read_csv(TABLES_DIR / "cluster_profiles.csv"),
        "association_rules": rules_df,
        "tree_rules": tree_rules,
    }


@st.cache_resource
def load_models() -> dict:
    return {
        "regressor": joblib.load(MODELS_DIR / "best_regressor.joblib"),
        "classifier": joblib.load(MODELS_DIR / "best_classifier.joblib"),
        "kmeans_bundle": joblib.load(MODELS_DIR / "kmeans_pipeline.joblib"),
    }


@st.cache_data
def load_active_dataset() -> pd.DataFrame:
    return engineer_features(load_raw_data(), filter_functioning=True)


def show_image_if_exists(filename: str, caption: str) -> None:
    path: Path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Grafik bulunamadı: `{filename}`. Önce `python run_all.py` çalıştırın.")


def main() -> None:
    if not (TABLES_DIR / "summary_metrics.json").exists():
        st.error("Model çıktıları henüz oluşturulmamış. Terminalde `python run_all.py` komutunu çalıştırın.")
        st.stop()

    artifacts = load_artifacts()
    models = load_models()
    summary = artifacts["summary"]
    eda = summary["eda"]
    reg = summary["regression"]
    clf = summary["classification"]
    clu = summary["clustering"]

    st.title("🚲 Şehir İçi Bisiklet Paylaşım Talebi & Yoğunluk Analizi")
    st.caption(
        "UCI Seoul Bike Sharing Demand (8.760 saatlik gerçek veri) · "
        "Caner Erden — *Python ile Veri Madenciliği* (Bölüm 3–12) kapsamlı uygulama"
    )

    # Üst KPI şeridi
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Ham / Aktif Kayıt", f"{eda['row_count']:,} / {eda['active_rows']:,}".replace(",", "."))
    k2.metric("En İyi Regresyon (R²)", f"{reg['best_test_r2']:.3f}", f"RMSE: {reg['best_test_rmse']:.1f}")
    k3.metric("Sınıflandırma ROC-AUC", f"{clf['best_test_roc_auc']:.3f}", f"F1: {clf['best_test_f1']:.3f}")
    k4.metric("K-Means Silhouette", f"{clu['silhouette']:.3f}", f"k = {clu['chosen_k']} küme")
    k5.metric("Apriori Kuralları", f"{summary['association']['rule_count']}", f"Maks Lift: {summary['association']['max_lift']:.2f}")

    st.divider()

    tab_overview, tab_sim, tab_models, tab_cluster = st.tabs(
        [
            "📊 Genel Bakış & Veri Keşfi",
            "🔮 Canlı Talep Simülatörü",
            "🧪 Model Karşılaştırmaları",
            "🧩 Kümeleme & Birliktelik Kuralları",
        ]
    )

    # --- SEKME 1: GENEL BAKIŞ & EDA ---
    with tab_overview:
        st.subheader("Veri Seti Özeti ve Mevsimsel Profil")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown(
                f"""
                - **Veri Kaynağı:** UCI Machine Learning Repository — *Seoul Bike Sharing Demand* ({eda['date_start']} – {eda['date_end']})
                - **Eksik / Tekrar Eden Kayıt:** {eda['missing_values_total']} eksik, {eda['duplicate_rows']} tekrar
                - **Sistem Kapalı Günler:** {eda['non_functioning_rows']} saat (`Functioning Day = No`, toplam kiralama = **{eda['non_functioning_rental_sum']}**) modellemeden çıkarıldı
                - **Çoklu Doğrusal Bağlantı:** Sıcaklık ile Çiy Noktası korelasyonu **r = {eda['temp_dew_point_correlation']:.2f}**
                - **Yağış Etkisi:** Kuru saatlerde ort. **{eda['dry_mean_demand']:.0f}**, yağışlı saatlerde **{eda['rain_mean_demand']:.0f}** (**%{eda['rain_drop_pct']:.1f} düşüş**)
                """
            )
        with c2:
            st.dataframe(artifacts["season_summary"], use_container_width=True, hide_index=True)

        show_image_if_exists("01_hedef_dagilimi_ve_mevsimler.png", "Hedef değişken dağılımı ve mevsimlere göre kiralama kutu grafikleri")
        show_image_if_exists("02_saatlik_talep_profili.png", "Hafta içi işe gidiş-dönüş zirveleri ve mevsimsel saatlik talep eğrileri")
        c_left, c_right = st.columns(2)
        with c_left:
            show_image_if_exists("03_sicaklik_ve_hava_etkisi.png", "Sıcaklık ve yağışın talebe etkisi")
        with c_right:
            show_image_if_exists("04_korelasyon_matrisi.png", "Sayısal değişkenler korelasyon ısı haritası")

        with st.expander("Aktif veri setinden örnek kayıtlar ve mevsim filtresi"):
            active_df = load_active_dataset()
            selected_season = st.selectbox("Mevsim seçin", ["Tümü", "Kış", "İlkbahar", "Yaz", "Sonbahar"])
            view_df = active_df if selected_season == "Tümü" else active_df[active_df["season_tr"] == selected_season]
            st.dataframe(
                view_df[
                    ["date", "hour", "season_tr", "temperature", "humidity", "wind_speed", "rainfall", "rented_bike_count", "high_demand"]
                ].head(50),
                use_container_width=True,
                hide_index=True,
            )

    # --- SEKME 2: CANLI TAHMİN SİMÜLATÖRÜ ---
    with tab_sim:
        st.subheader("Hava ve Zaman Koşullarına Göre Canlı Talep Tahmini")
        st.write(
            f"Aşağıdaki senaryo değerlerini değiştirerek **{reg['best_model']}** ile saatlik kiralama sayısını, "
            f"**{clf['best_model']}** ile **yoğun talep (≥{HIGH_DEMAND_THRESHOLD})** olasılığını ve "
            "K-Means hava/kullanım kümesini anında görün."
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            season_tr = st.selectbox("Mevsim", ["Yaz", "İlkbahar", "Sonbahar", "Kış"])
            inv_season = {v: k for k, v in SEASON_TR_MAP.items()}
            season_en = inv_season[season_tr]
            month_defaults = {"Kış": 1, "İlkbahar": 4, "Yaz": 7, "Sonbahar": 10}
            month = st.slider("Ay", 1, 12, month_defaults[season_tr])
            hour = st.slider("Saat", 0, 23, 18)
            day_names = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
            day_name = st.selectbox("Haftanın Günü", day_names, index=2)
            day_of_week = day_names.index(day_name)
            is_holiday = st.checkbox("Resmî Tatil Günü", value=False)

        with col_b:
            temperature = st.slider("Sıcaklık (°C)", -20.0, 40.0, 22.0, step=0.5)
            humidity = st.slider("Nem (%)", 0, 100, 50)
            dew_point_default = round(temperature - (100 - humidity) / 5.0, 1)
            dew_point_temp = st.number_input("Çiy Noktası (°C)", min_value=-35.0, max_value=30.0, value=float(dew_point_default), step=0.5)
            wind_speed = st.slider("Rüzgar Hızı (m/s)", 0.0, 8.0, 1.8, step=0.1)

        with col_c:
            visibility = st.slider("Görüş Mesafesi (10m)", 20, 2000, 1800, step=20)
            solar_radiation = st.slider("Güneş Radyasyonu (MJ/m²)", 0.0, 3.6, 0.8, step=0.05)
            rainfall = st.slider("Yağış (mm)", 0.0, 35.0, 0.0, step=0.5)
            snowfall = st.slider("Kar Yağışı (cm)", 0.0, 9.0, 0.0, step=0.2)

        input_df = build_single_input_row(
            hour=hour,
            month=month,
            day_of_week=day_of_week,
            is_holiday=is_holiday,
            temperature=temperature,
            humidity=humidity,
            wind_speed=wind_speed,
            visibility=visibility,
            dew_point_temp=dew_point_temp,
            solar_radiation=solar_radiation,
            rainfall=rainfall,
            snowfall=snowfall,
            seasons=season_en,
        )

        pred_count = max(0.0, float(models["regressor"].predict(input_df)[0]))
        pred_proba = float(models["classifier"].predict_proba(input_df)[0][1])
        is_peak = pred_proba >= 0.5

        km_bundle = models["kmeans_bundle"]
        km_row = pd.DataFrame(
            [
                {
                    "temperature": temperature,
                    "humidity": humidity,
                    "wind_speed": wind_speed,
                    "solar_radiation": solar_radiation,
                    "rainfall": rainfall,
                    "rented_bike_count": pred_count,
                }
            ]
        )[km_bundle["features"]]
        cluster_id = int(km_bundle["pipeline"].predict(km_row)[0])
        cluster_label = km_bundle["cluster_names"].get(cluster_id, f"Küme {cluster_id}")

        st.markdown("### Tahmin Sonucu")
        r1, r2, r3 = st.columns(3)
        r1.metric("Tahmini Saatlik Kiralama", f"{pred_count:.0f} bisiklet")
        r2.metric(
            "Yoğun Talep Olasılığı (≥1000)",
            f"%{pred_proba * 100:.1f}",
            "Yoğun Saat" if is_peak else "Normal Saat",
        )
        r3.metric("K-Means Profil Kümesi", f"Küme {cluster_id}", cluster_label)

        if is_peak:
            st.warning(f"⚠️ Bu koşullar altında yüksek talep bekleniyor (olasılık: %{pred_proba * 100:.1f}). İstasyonlarda ek bisiklet bulundurulması önerilir.")
        else:
            st.success(f"✅ Bu koşullar altında normal/düşük talep bekleniyor (yoğun olma olasılığı: %{pred_proba * 100:.1f}).")

    # --- SEKME 3: MODEL KARŞILAŞTIRMALARI ---
    with tab_models:
        st.subheader("Bölüm 8 — Regresyon Modelleri ve Sıfırdan Gradyan Azalma")
        st.dataframe(artifacts["regression_results"], use_container_width=True, hide_index=True)

        gd = reg["scratch_gd_comparison"]
        st.info(
            f"**Sıfırdan NumPy Doğrulaması:** {gd['iterations']} iterasyonda (`lr={gd['learning_rate']}`) "
            f"Eğitim RMSE **{gd['initial_train_rmse']:.1f}** → **{gd['final_train_rmse']:.1f}** seviyesine indi. "
            f"Test R² = **{gd['scratch_gd_r2']:.4f}** (Scikit-Learn OLS: **{gd['sklearn_ols_r2']:.4f}**, mutlak fark: **{gd['r2_abs_diff']:.6f}**)."
        )

        c1, c2 = st.columns(2)
        with c1:
            show_image_if_exists("05_regresyon_karsilastirma.png", "Regresyon modellerinin R² ve RMSE karşılaştırması")
        with c2:
            show_image_if_exists("06_regresyon_gercek_vs_tahmin.png", "En iyi modelin gerçek vs tahmin ve hata dağılımı")
        show_image_if_exists("07_gradyan_azalma_yakinsama.png", "Sıfırdan NumPy Gradyan Azalma yakınsama ve OLS karşılaştırması")

        st.divider()
        st.subheader("Bölüm 9–10 — Yoğun Talep Sınıflandırma Modelleri")
        st.dataframe(artifacts["classification_results"], use_container_width=True, hide_index=True)

        c3, c4 = st.columns(2)
        with c3:
            show_image_if_exists("08_siniflandirma_roc_ve_karsilastirma.png", "ROC eğrileri ve F1 / ROC-AUC karşılaştırması")
        with c4:
            show_image_if_exists("09_karisiklik_matrisi_ve_onem.png", "Karmaşıklık matrisi ve öznitelik önem sıralaması")
        show_image_if_exists("10_karar_agaci_gini_vs_entropi.png", "Gini vs Entropi karar ağaçlarında derinlik ve aşırı öğrenme")

        with st.expander("Karar Ağacı (Gini, derinlik=3) IF-THEN Kurallarını Göster"):
            st.code(artifacts["tree_rules"], language="text")

    # --- SEKME 4: KÜMELEME & BİRLİKTELİK KURALLARI ---
    with tab_cluster:
        st.subheader("Bölüm 11 — K-Means & Hiyerarşik Kümeleme Profilleri")
        comp = clu["comparison"]
        st.markdown(
            f"- **Seçilen Küme Sayısı:** `k = {comp['chosen_k']}` | **Silhouette:** `{comp['sklearn_silhouette']:.4f}`\n"
            f"- **Sıfırdan NumPy K-Means Doğrulaması:** Inertia farkı **%{comp['inertia_diff_pct']:.4f}**, "
            f"ARI = **{comp['ari_kmeans_vs_scratch']:.4f}**\n"
            f"- **Hiyerarşik Kümeleme (Ward) Uyumu:** ARI = **{comp['ari_kmeans_vs_hierarchical_ward']:.4f}**"
        )
        st.dataframe(artifacts["cluster_profiles"], use_container_width=True, hide_index=True)
        show_image_if_exists("11_kumeleme_elbow_silhouette.png", "Dirsek (Elbow) yöntemi ve Silhouette skoru")
        show_image_if_exists("12_kumeleme_profilleri_pca.png", "2B PCA küme dağılımı ve özellik yoğunluk ısı haritası")
        show_image_if_exists("12b_hiyerarsik_dendrogram.png", "Ward bağlantılı hiyerarşik kümeleme dendrogramı")

        st.divider()
        st.subheader("Bölüm 12 — Apriori Birliktelik Kuralları Keşfi")
        rules_df = artifacts["association_rules"]
        if not rules_df.empty:
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                target_filter = st.selectbox("Hedef Sonuç", ["Tümü", "Talep=Yogun", "Talep=Dusuk"])
            with fc2:
                min_lift = st.slider("Minimum Lift", 1.5, float(max(2.0, rules_df["lift"].max())), 1.5, step=0.1)
            with fc3:
                min_conf = st.slider("Minimum Güven (Confidence)", 0.50, 0.99, 0.55, step=0.05)

            filtered = rules_df[(rules_df["lift"] >= min_lift) & (rules_df["confidence"] >= min_conf)]
            if target_filter != "Tümü":
                filtered = filtered[filtered["sonuc"] == target_filter]

            st.write(f"Filtreye uyan **{len(filtered)}** kural listeleniyor:")
            st.dataframe(filtered, use_container_width=True, hide_index=True)
            show_image_if_exists("13_birliktelik_kurallari.png", "Apriori Support-Confidence dağılımı ve en yüksek Lift kuralları")
        else:
            st.info("Kural tablosu boş görünüyor.")


if __name__ == "__main__":
    main()
