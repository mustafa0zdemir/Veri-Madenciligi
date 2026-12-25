"""Apriori algoritması ile birliktelik kuralları madenciliği (Bölüm 12)."""

from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import HIGH_DEMAND_THRESHOLD, PALETTE
from src.preprocessing import engineer_features, load_raw_data
from src.utils import configure_plot_style, save_csv, save_figure


def _discretize_transactions(df: pd.DataFrame) -> list[frozenset[str]]:
    """Her aktif saati okunabilir Türkçe kategorik öğe kümesine (transaction) dönüştürür."""
    transactions: list[frozenset[str]] = []

    for row in df.itertuples(index=False):
        items: list[str] = []

        # Saat dilimi
        h = row.hour
        if 7 <= h <= 9:
            items.append("Zaman=Sabah_Pik")
        elif 17 <= h <= 19:
            items.append("Zaman=Aksam_Pik")
        elif 10 <= h <= 16:
            items.append("Zaman=Gunduz")
        else:
            items.append("Zaman=Gece")

        # Sıcaklık
        t = row.temperature
        if t < 5:
            items.append("Sicaklik=Soguk")
        elif t < 18:
            items.append("Sicaklik=Iliman")
        else:
            items.append("Sicaklik=Sicak")

        # Nem
        hum = row.humidity
        if hum < 45:
            items.append("Nem=Dusuk")
        elif hum <= 70:
            items.append("Nem=Normal")
        else:
            items.append("Nem=Yuksek")

        # Hava durumu & gün tipi & mevsim
        items.append("Hava=Yagisli" if row.rainfall > 0 or row.snowfall > 0 else "Hava=Kuru")
        items.append("Gun=Hafta_Sonu" if row.is_weekend == 1 else "Gun=Hafta_Ici")
        items.append(f"Mevsim={row.season_tr}")

        # Talep seviyesi (hedef)
        bikes = row.rented_bike_count
        if bikes >= HIGH_DEMAND_THRESHOLD:
            items.append("Talep=Yogun")
        elif bikes >= 400:
            items.append("Talep=Orta")
        else:
            items.append("Talep=Dusuk")

        transactions.append(frozenset(items))

    return transactions


def find_frequent_itemsets(
    transactions: list[frozenset[str]],
    min_support: float = 0.04,
    max_len: int = 4,
) -> dict[frozenset[str], float]:
    """Saf Python ile Apriori sık öğe kümesi keşfi."""
    n_tx = len(transactions)
    min_count = min_support * n_tx

    # L1
    counts_1: dict[str, int] = defaultdict(int)
    for tx in transactions:
        for item in tx:
            counts_1[item] += 1

    frequent: dict[frozenset[str], float] = {
        frozenset([item]): cnt / n_tx
        for item, cnt in counts_1.items()
        if cnt >= min_count
    }
    current_level = sorted(frequent.keys(), key=lambda s: tuple(sorted(s)))

    k = 2
    while current_level and k <= max_len:
        candidates: set[frozenset[str]] = set()
        for i in range(len(current_level)):
            for j in range(i + 1, len(current_level)):
                union = current_level[i] | current_level[j]
                if len(union) == k:
                    # Apriori budama (pruning): tüm (k-1)-alt kümeler sık olmalı
                    if all((union - frozenset([x])) in frequent for x in union):
                        candidates.add(union)

        if not candidates:
            break

        cand_list = list(candidates)
        cand_counts: dict[frozenset[str], int] = defaultdict(int)
        for tx in transactions:
            for cand in cand_list:
                if cand.issubset(tx):
                    cand_counts[cand] += 1

        next_level: list[frozenset[str]] = []
        for cand, cnt in cand_counts.items():
            if cnt >= min_count:
                frequent[cand] = cnt / n_tx
                next_level.append(cand)

        current_level = next_level
        k += 1

    return frequent


def generate_association_rules(
    frequent_itemsets: dict[frozenset[str], float],
    min_confidence: float = 0.55,
    min_lift: float = 1.5,
    target_items: tuple[str, ...] = ("Talep=Yogun", "Talep=Dusuk"),
) -> pd.DataFrame:
    """Sık öğe kümelerinden hedef odaklı Support, Confidence ve Lift kuralları çıkarır."""
    rows: list[dict[str, Any]] = []
    target_set = set(target_items)

    for itemset, support_ab in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        for consequent_item in itemset:
            if consequent_item not in target_set:
                continue
            antecedent = itemset - frozenset([consequent_item])
            consequent = frozenset([consequent_item])
            support_a = frequent_itemsets.get(antecedent)
            support_b = frequent_itemsets.get(consequent)
            if not support_a or not support_b:
                continue

            confidence = support_ab / support_a
            lift = confidence / support_b
            if confidence >= min_confidence and lift >= min_lift:
                rows.append(
                    {
                        "kosul": " + ".join(sorted(antecedent)),
                        "sonuc": consequent_item,
                        "support": round(support_ab, 4),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 4),
                        "kosul_uzunlugu": len(antecedent),
                    }
                )

    if not rows:
        return pd.DataFrame(columns=["kosul", "sonuc", "support", "confidence", "lift", "kosul_uzunlugu"])

    return (
        pd.DataFrame(rows)
        .sort_values(["lift", "confidence"], ascending=False)
        .drop_duplicates(subset=["kosul", "sonuc"])
        .reset_index(drop=True)
    )


def _plot_association_rules(rules_df: pd.DataFrame) -> None:
    if rules_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5))

    for target, color, label in [
        ("Talep=Yogun", PALETTE["accent"], "Talep = Yoğun (≥1000)"),
        ("Talep=Dusuk", PALETTE["secondary"], "Talep = Düşük (<400)"),
    ]:
        sub = rules_df[rules_df["sonuc"] == target]
        if not sub.empty:
            axes[0].scatter(
                sub["support"] * 100,
                sub["confidence"] * 100,
                s=sub["lift"] * 55,
                alpha=0.72,
                color=color,
                edgecolors="white",
                linewidth=0.8,
                label=label,
            )
    axes[0].set_title("Apriori Kuralları: Support vs Confidence (Boyut = Lift)")
    axes[0].set_xlabel("Destek / Support (%)")
    axes[0].set_ylabel("Güven / Confidence (%)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)

    top_rules = rules_df.head(10).copy()
    top_rules["etiket"] = top_rules["kosul"] + " → " + top_rules["sonuc"]
    top_rules = top_rules.sort_values("lift", ascending=True)
    bar_colors = [
        PALETTE["accent"] if r == "Talep=Yogun" else PALETTE["secondary"]
        for r in top_rules["sonuc"]
    ]
    bars = axes[1].barh(top_rules["etiket"], top_rules["lift"], color=bar_colors, height=0.62)
    axes[1].set_title("En Yüksek Lift Değerine Sahip İlk 10 Kural")
    axes[1].set_xlabel("Lift Katsayısı")
    max_lift = float(top_rules["lift"].max())
    axes[1].set_xlim(0, max_lift * 1.18)
    for bar, val in zip(bars, top_rules["lift"]):
        axes[1].text(val + max_lift * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.8, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=8.3)

    fig.suptitle("Bölüm 12: Apriori ile Yoğun ve Düşük Talep Birliktelik Kuralları", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "13_birliktelik_kurallari.png")


def run_association(
    min_support: float = 0.04,
    min_confidence: float = 0.55,
    min_lift: float = 1.5,
) -> dict[str, Any]:
    """Apriori birliktelik kuralları analizini çalıştırır."""
    configure_plot_style()
    df = engineer_features(load_raw_data(), filter_functioning=True)
    transactions = _discretize_transactions(df)
    frequent = find_frequent_itemsets(transactions, min_support=min_support, max_len=4)
    rules_df = generate_association_rules(
        frequent,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )
    save_csv(rules_df, "association_rules.csv", index=False)
    _plot_association_rules(rules_df)

    high_count = int((rules_df["sonuc"] == "Talep=Yogun").sum()) if not rules_df.empty else 0
    low_count = int((rules_df["sonuc"] == "Talep=Dusuk").sum()) if not rules_df.empty else 0
    max_lift = float(rules_df["lift"].max()) if not rules_df.empty else 0.0

    return {
        "transaction_count": len(transactions),
        "frequent_itemset_count": len(frequent),
        "rule_count": int(len(rules_df)),
        "high_demand_rules": high_count,
        "low_demand_rules": low_count,
        "max_lift": round(max_lift, 4),
    }


if __name__ == "__main__":
    summary = run_association()
    print(
        f"Apriori tamamlandı: {summary['rule_count']} kural "
        f"({summary['high_demand_rules']} yoğun, {summary['low_demand_rules']} düşük), "
        f"en yüksek Lift = {summary['max_lift']:.2f}"
    )
