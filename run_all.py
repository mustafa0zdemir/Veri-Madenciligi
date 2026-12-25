"""Uçtan uca veri madenciliği pipeline çalıştırıcısı."""

import json
import time
from pathlib import Path

from src.association import run_association
from src.classification import run_classification
from src.clustering import run_clustering
from src.config import TABLES_DIR
from src.eda import run_eda
from src.regression import run_regression
from src.utils import ensure_directories, save_json


def main() -> dict:
    start = time.time()
    ensure_directories()

    print("=" * 72)
    print("SEUL BİSİKLET PAYLAŞIM TALEBİ & YOĞUNLUK ANALİZİ — UÇTAN UCA PİPELINE")
    print("=" * 72)

    print("\n[1/5] Keşifsel Veri Analizi (EDA) ve Veri Denetimi çalıştırılıyor...")
    eda_summary = run_eda()
    print(
        f"  ✓ Ham: {eda_summary['row_count']} satır | Aktif: {eda_summary['active_rows']} saat | "
        f"Kapalı: {eda_summary['non_functioning_rows']} saat (toplam kiralama={eda_summary['non_functioning_rental_sum']})"
    )

    print("\n[2/5] Regresyon Modelleri + Sıfırdan NumPy Gradyan Azalma çalıştırılıyor...")
    reg_summary = run_regression()
    print(
        f"  ✓ En iyi regresyon: {reg_summary['best_model']} | "
        f"Test R² = {reg_summary['best_test_r2']:.4f} | RMSE = {reg_summary['best_test_rmse']:.2f}"
    )
    gd = reg_summary["scratch_gd_comparison"]
    print(
        f"  ✓ NumPy Gradyan Azalma R² = {gd['scratch_gd_r2']:.4f} vs "
        f"Scikit-Learn OLS R² = {gd['sklearn_ols_r2']:.4f} (fark={gd['r2_abs_diff']:.6f})"
    )

    print("\n[3/5] Yoğun Talep Sınıflandırma Modelleri çalıştırılıyor...")
    clf_summary = run_classification()
    print(
        f"  ✓ En iyi sınıflandırıcı: {clf_summary['best_model']} | "
        f"ROC-AUC = {clf_summary['best_test_roc_auc']:.4f} | F1 = {clf_summary['best_test_f1']:.4f} | "
        f"Doğruluk = {clf_summary['best_test_accuracy']:.4f}"
    )

    print("\n[4/5] K-Means, Sıfırdan K-Means ve Hiyerarşik Kümeleme çalıştırılıyor...")
    clu_summary = run_clustering(chosen_k=4)
    print(
        f"  ✓ Seçilen k = {clu_summary['chosen_k']} | Silhouette = {clu_summary['silhouette']:.4f} | "
        f"ARI (K-Means vs Scratch) = {clu_summary['ari_scratch']:.4f} | "
        f"ARI (K-Means vs Ward) = {clu_summary['ari_hierarchical']:.4f}"
    )

    print("\n[5/5] Apriori Birliktelik Kuralları Analizi çalıştırılıyor...")
    assoc_summary = run_association()
    print(
        f"  ✓ Keşfedilen kural sayısı: {assoc_summary['rule_count']} "
        f"({assoc_summary['high_demand_rules']} yoğun, {assoc_summary['low_demand_rules']} düşük) | "
        f"En yüksek Lift = {assoc_summary['max_lift']:.2f}"
    )

    elapsed = round(time.time() - start, 2)
    summary_metrics = {
        "runtime_seconds": elapsed,
        "eda": eda_summary,
        "regression": {
            "best_model": reg_summary["best_model"],
            "best_test_r2": reg_summary["best_test_r2"],
            "best_test_rmse": reg_summary["best_test_rmse"],
            "best_test_mae": reg_summary["best_test_mae"],
            "scratch_gd_comparison": reg_summary["scratch_gd_comparison"],
        },
        "classification": {
            "best_model": clf_summary["best_model"],
            "best_test_f1": clf_summary["best_test_f1"],
            "best_test_roc_auc": clf_summary["best_test_roc_auc"],
            "best_test_accuracy": clf_summary["best_test_accuracy"],
        },
        "clustering": {
            "chosen_k": clu_summary["chosen_k"],
            "silhouette": clu_summary["silhouette"],
            "ari_scratch": clu_summary["ari_scratch"],
            "ari_hierarchical": clu_summary["ari_hierarchical"],
            "cluster_names": {str(k): v for k, v in clu_summary["cluster_names"].items()},
            "comparison": clu_summary["comparison"],
        },
        "association": assoc_summary,
    }
    save_json(summary_metrics, "summary_metrics.json")

    print("\n" + "=" * 72)
    print(f"TÜM ADIMLAR TAMAMLANDI ({elapsed:.1f} saniye) → {Path(TABLES_DIR) / 'summary_metrics.json'}")
    print("=" * 72)
    return summary_metrics


if __name__ == "__main__":
    main()
