"""Generación de 4 gráficos ejecutivos en alta resolución (docs/img/*.png)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve

from src.config import DOCS_IMG_DIR, ensure_directories

# Paleta corporativa sobria y limpia
COLOR_NAVY = "#1B365D"
COLOR_BLUE = "#2E86AB"
COLOR_TEAL = "#17A2B8"
COLOR_AMBER = "#F39C12"
COLOR_RED = "#C0392B"
COLOR_GRAY = "#6C757D"

TYPOLOGY_LABELS = {
    "velocidad_rafaga": "Velocidad / Ráfaga",
    "viaje_imposible": "Viaje Imposible",
    "monto_atipico_nocturno": "Monto Nocturno >5x",
    "card_testing": "Card-Testing",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def plot_imbalance_and_typologies(df: pd.DataFrame, out_dir: Path = DOCS_IMG_DIR) -> Path:
    """01_desbalance_y_tipologias.png: Tasa de fraude por canal y desglose por tipología."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    # Panel izquierdo: Tasa de fraude por canal (%)
    ch_stats = (
        df.groupby("channel", as_index=False)
        .agg(total=("tx_id", "count"), fraudes=("is_fraud", "sum"))
    )
    ch_stats["tasa_pct"] = ch_stats["fraudes"] / ch_stats["total"] * 100
    ch_stats = ch_stats.sort_values("tasa_pct", ascending=True)

    bars1 = axes[0].barh(ch_stats["channel"], ch_stats["tasa_pct"], color=COLOR_BLUE, edgecolor="none")
    axes[0].set_title("Tasa de Fraude por Canal Transaccional (%)")
    axes[0].set_xlabel("Tasa de fraude (%)")
    axes[0].set_xlim(0, ch_stats["tasa_pct"].max() * 1.25)
    for bar, (_, row) in zip(bars1, ch_stats.iterrows()):
        axes[0].text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{row['tasa_pct']:.2f}% ({int(row['fraudes'])})",
            va="center",
            fontsize=9,
            color="#222222",
        )

    # Panel derecho: Desglose de tipologías de fraude
    fraud_counts = (
        df.loc[df["is_fraud"] == 1, "fraud_type"]
        .value_counts()
        .rename(index=TYPOLOGY_LABELS)
        .sort_values(ascending=True)
    )
    palette = [COLOR_TEAL, COLOR_AMBER, COLOR_RED, COLOR_NAVY][: len(fraud_counts)]
    bars2 = axes[1].barh(fraud_counts.index, fraud_counts.values, color=palette)
    axes[1].set_title(
        f"Desglose por Tipología de Fraude (Total: {int(fraud_counts.sum()):,} | "
        f"{df['is_fraud'].mean() * 100:.2f}%)"
    )
    axes[1].set_xlabel("Número de transacciones fraudulentas")
    axes[1].set_xlim(0, fraud_counts.max() * 1.22)
    total_fraud = fraud_counts.sum()
    for bar, val in zip(bars2, fraud_counts.values):
        axes[1].text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val)} ({val / total_fraud * 100:.1f}%)",
            va="center",
            fontsize=9,
            color="#222222",
        )

    fig.suptitle(
        "Banco Pacífico Digital — Desbalance de Clases y Tipologías de Fraude",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "01_desbalance_y_tipologias.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hourly_and_amounts(df: pd.DataFrame, out_dir: Path = DOCS_IMG_DIR) -> Path:
    """02_patrones_horarios_montos.png: Tasa horaria de fraude y distribución de montos."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    # Panel izquierdo: Tasa de fraude por hora del día
    hourly = df.groupby("tx_hour", as_index=False)["is_fraud"].mean()
    hourly["tasa_pct"] = hourly["is_fraud"] * 100

    axes[0].axvspan(0, 4.5, color="#FADBD8", alpha=0.5, label="Franja nocturna crítica (00h–05h)")
    axes[0].plot(hourly["tx_hour"], hourly["tasa_pct"], color=COLOR_RED, marker="o", linewidth=2.2)
    axes[0].set_title("Tasa de Fraude por Hora del Día (%)")
    axes[0].set_xlabel("Hora del día (0–23)")
    axes[0].set_ylabel("Tasa de fraude (%)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(loc="upper right", fontsize=9)

    # Panel derecho: Distribución de montos en escala log10 (Legítima vs Fraude)
    legit_log = np.log10(df.loc[df["is_fraud"] == 0, "amount_cop"].clip(lower=100))
    fraud_log = np.log10(df.loc[df["is_fraud"] == 1, "amount_cop"].clip(lower=100))

    sns.kdeplot(legit_log, ax=axes[1], color=COLOR_BLUE, fill=True, alpha=0.35, linewidth=2, label="Legítima")
    sns.kdeplot(fraud_log, ax=axes[1], color=COLOR_RED, fill=True, alpha=0.35, linewidth=2, label="Fraude")
    axes[1].set_title("Distribución de Montos: Legítima vs Fraude (Escala Log10)")
    axes[1].set_xlabel("Monto en COP (escala logarítmica)")
    axes[1].set_ylabel("Densidad")
    ticks = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels(["$3K", "$10K", "$32K", "$100K", "$316K", "$1M", "$3.2M"])
    axes[1].legend(loc="upper left", fontsize=9)

    fig.suptitle(
        "Patrones Temporales y Distribución de Montos Transaccionales",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "02_patrones_horarios_montos.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison_pr(df: pd.DataFrame, summary: dict, out_dir: Path = DOCS_IMG_DIR) -> Path:
    """03_comparacion_modelos_pr.png: Curvas Precision-Recall y comparativa de métricas."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    y_true = df["is_fraud"].to_numpy(dtype=int)

    curves = [
        ("Reglas SQL", df["rule_score"].to_numpy(dtype=float) / 100.0, COLOR_AMBER, summary["modelos"]["reglas_sql"]["pr_auc"]),
        ("Isolation Forest", df["iso_score"].to_numpy(dtype=float), COLOR_BLUE, summary["modelos"]["isolation_forest"]["pr_auc"]),
        ("Híbrido (Reglas + IF)", df["hybrid_score"].to_numpy(dtype=float), COLOR_NAVY, summary["modelos"]["hibrido"]["pr_auc"]),
    ]

    for label, scores, color, pr_auc in curves:
        prec, rec, _ = precision_recall_curve(y_true, scores)
        axes[0].plot(rec, prec, label=f"{label} (PR-AUC = {pr_auc:.3f})", color=color, linewidth=2.3)

    baseline = y_true.mean()
    axes[0].axhline(baseline, color=COLOR_GRAY, linestyle="--", linewidth=1.2, label=f"Azar ({baseline:.3f})")
    axes[0].set_title("Curvas Precision-Recall (Clave en Clases Desbalanceadas)")
    axes[0].set_xlabel("Recall (Cobertura de fraude)")
    axes[0].set_ylabel("Precision (Confiabilidad de alerta)")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", fontsize=9)

    # Panel derecho: Barras agrupadas de Precision, Recall, F1 y PR-AUC
    metric_keys = ["precision", "recall", "f1", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.25

    model_defs = [
        ("Reglas SQL", "reglas_sql", COLOR_AMBER),
        ("Isolation Forest", "isolation_forest", COLOR_BLUE),
        ("Híbrido", "hibrido", COLOR_NAVY),
    ]
    for i, (label, key, color) in enumerate(model_defs):
        vals = [summary["modelos"][key][m] for m in metric_keys]
        bars = axes[1].bar(x + (i - 1) * width, vals, width=width, label=label, color=color)
        for bar, v in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[1].set_title("Comparación de Métricas Clave por Enfoque")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metric_labels)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Puntaje (0 a 1)")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "Evaluación Comparativa: Reglas SQL vs Isolation Forest vs Enfoque Híbrido",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "03_comparacion_modelos_pr.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_and_alert_fatigue(summary: dict, out_dir: Path = DOCS_IMG_DIR) -> Path:
    """04_matriz_alertas_fpr.png: Matriz de confusión del Híbrido y fatiga de alertas (FP/FPR)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)

    # Panel izquierdo: Matriz de confusión del modelo Híbrido
    hyb = summary["modelos"]["hibrido"]
    cm = np.array([[hyb["tn"], hyb["fp"]], [hyb["fn"], hyb["tp"]]])
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        ax=axes[0],
        xticklabels=["Pred: Legítima", "Pred: Alerta"],
        yticklabels=["Real: Legítima", "Real: Fraude"],
        annot_kws={"size": 11, "weight": "bold"},
    )
    axes[0].set_title(f"Matriz de Confusión — Enfoque Híbrido (FPR = {hyb['fpr_pct']:.2f}%)")

    # Panel derecho: Volumen de alertas (VP vs FP) y fatiga operativa
    labels = ["Reglas SQL", "Isolation Forest", "Híbrido"]
    keys = ["reglas_sql", "isolation_forest", "hibrido"]
    tps = [summary["modelos"][k]["tp"] for k in keys]
    fps = [summary["modelos"][k]["fp"] for k in keys]
    fprs = [summary["modelos"][k]["fpr_pct"] for k in keys]

    x = np.arange(len(labels))
    axes[1].bar(x, tps, color=COLOR_NAVY, label="Verdaderos Positivos (Fraude Detectado)")
    axes[1].bar(x, fps, bottom=tps, color=COLOR_RED, alpha=0.85, label="Falsos Positivos (Fatiga de Alertas)")

    for i, (tp, fp, fpr) in enumerate(zip(tps, fps, fprs)):
        total = tp + fp
        axes[1].text(
            i,
            total + max(tps + fps) * 0.03,
            f"Total: {total:,}\nFPR: {fpr:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    axes[1].set_title("Volumen de Alertas y Fatiga Operativa (90 días)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Número de alertas generadas")
    axes[1].set_ylim(0, max(tp + fp for tp, fp in zip(tps, fps)) * 1.25)
    axes[1].legend(loc="upper right", fontsize=9)

    fig.suptitle(
        "Impacto Operativo: Matriz de Confusión y Control de Falsos Positivos",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "04_matriz_alertas_fpr.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run(df: pd.DataFrame, summary: dict, out_dir: Path = DOCS_IMG_DIR) -> list[Path]:
    """Genera los 4 gráficos PNG en docs/img/."""
    ensure_directories()
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    paths = [
        plot_imbalance_and_typologies(df, out_dir=out_dir),
        plot_hourly_and_amounts(df, out_dir=out_dir),
        plot_model_comparison_pr(df, summary, out_dir=out_dir),
        plot_confusion_and_alert_fatigue(summary, out_dir=out_dir),
    ]
    print(f"[charts] Generados {len(paths)} gráficos en {out_dir}")
    return paths
