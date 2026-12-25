"""Ortak görselleştirme ve çıktı kaydetme yardımcıları."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, MODELS_DIR, TABLES_DIR


def ensure_directories() -> None:
    """Gerekli çıktı klasörlerinin mevcut olmasını sağlar."""
    for directory in (FIGURES_DIR, TABLES_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def configure_plot_style() -> None:
    """Tüm grafiklerde tutarlı ve okunaklı Türkçe uyumlu tema uygular."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.family": "DejaVu Sans",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "savefig.bbox": "tight",
            "savefig.dpi": 160,
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Grafiği yüksek çözünürlüklü PNG olarak kaydeder ve belleği temizler."""
    ensure_directories()
    output_path = FIGURES_DIR / filename
    fig.savefig(output_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def save_json(data: dict[str, Any], filename: str) -> Path:
    """Sözlük verisini UTF-8 JSON dosyası olarak kaydeder."""
    ensure_directories()
    output_path = TABLES_DIR / filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return output_path


def save_csv(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    """DataFrame nesnesini UTF-8 CSV dosyası olarak kaydeder."""
    ensure_directories()
    output_path = TABLES_DIR / filename
    df.to_csv(output_path, index=index, encoding="utf-8")
    return output_path
