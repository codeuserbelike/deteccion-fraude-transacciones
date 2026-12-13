"""Dashboard interactivo de Simulación de Alertas de Fraude (Streamlit).

Entidad ficticia: Banco Pacífico Digital (datos 100% sintéticos, SEED = 42).
Permite explorar la comparación entre Reglas SQL, Isolation Forest y el Enfoque Híbrido,
y simular en tiempo real el trade-off entre Precision, Recall y Fatiga de Alertas (FPR)
frente a la capacidad diaria de los analistas de monitoreo.
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Asegurar que el directorio raíz del repositorio esté en sys.path al ejecutar
# `streamlit run app/dashboard.py` desde cualquier ubicación.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.charts import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GRAY,
    COLOR_NAVY,
    COLOR_RED,
    COLOR_TEAL,
    TYPOLOGY_LABELS,
)
from src.config import (
    CHANNELS,
    DB_PATH,
    HYBRID_ALERT_THRESHOLD,
    N_DAYS,
    SEED,
)
from src.generate_data import generate_transactions
from src.model import train_and_evaluate
from src.sql_rules import evaluate_sql_rules

ENGINE_HYBRID = "Híbrido (Reglas SQL + IF)"
ENGINE_RULES = "Reglas SQL"
ENGINE_ISO = "Isolation Forest"
ENGINE_OPTIONS = [ENGINE_HYBRID, ENGINE_RULES, ENGINE_ISO]

ALL_TYPOLOGY_LABELS = {
    **TYPOLOGY_LABELS,
    "legitima": "Legítima (Falso Positivo)",
}


def compute_engine_scores(df: pd.DataFrame, engine: str) -> np.ndarray:
    """Retorna el vector de puntaje normalizado en [0, 1] para el motor elegido."""
    if engine == ENGINE_HYBRID:
        return df["hybrid_score"].to_numpy(dtype=float)
    if engine == ENGINE_RULES:
        return df["rule_score"].to_numpy(dtype=float) / 100.0
    if engine == ENGINE_ISO:
        return df["iso_score"].to_numpy(dtype=float)
    raise ValueError(f"Motor de detección no soportado: {engine}")


def simulate_threshold(
    df: pd.DataFrame,
    engine: str,
    threshold: float,
    n_days: int = N_DAYS,
) -> dict:
    """Evalúa métricas operativas y matriz de confusión para un motor y umbral dados."""
    total_tx = int(len(df))
    if total_tx == 0:
        return {
            "total_tx": 0,
            "total_fraud": 0,
            "fraud_rate_pct": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "fpr": 0.0,
            "fpr_pct": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "alertas_totales": 0,
            "alertas_diarias_promedio": 0.0,
            "monto_detectado_cop": 0.0,
            "monto_perdido_cop": 0.0,
        }

    y_true = df["is_fraud"].to_numpy(dtype=int)
    scores = compute_engine_scores(df, engine)
    y_pred = (scores >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    total_alerts = int(tp + fp)
    total_fraud = int(y_true.sum())

    if len(np.unique(y_true)) > 1:
        pr_auc = float(average_precision_score(y_true, scores))
        roc_auc = float(roc_auc_score(y_true, scores))
    else:
        pr_auc = 0.0
        roc_auc = 0.0

    amounts = df["amount_cop"].to_numpy(dtype=float)
    detected_mask = (y_true == 1) & (y_pred == 1)
    missed_mask = (y_true == 1) & (y_pred == 0)

    return {
        "total_tx": total_tx,
        "total_fraud": total_fraud,
        "fraud_rate_pct": round(float(total_fraud / total_tx * 100.0), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "fpr": round(fpr, 4),
        "fpr_pct": round(fpr * 100.0, 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "alertas_totales": total_alerts,
        "alertas_diarias_promedio": round(total_alerts / max(n_days, 1), 1),
        "monto_detectado_cop": round(float(amounts[detected_mask].sum()), 2),
        "monto_perdido_cop": round(float(amounts[missed_mask].sum()), 2),
    }


def build_threshold_curve(
    df: pd.DataFrame,
    engine: str,
    thresholds: np.ndarray | None = None,
    n_days: int = N_DAYS,
) -> pd.DataFrame:
    """Construye curva de sensibilidad (Recall, Precision, FPR y alertas/día por umbral)."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 37)

    rows: list[dict] = []
    for thr in thresholds:
        res = simulate_threshold(df, engine=engine, threshold=float(thr), n_days=n_days)
        rows.append(
            {
                "threshold": round(float(thr), 3),
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "fpr_pct": res["fpr_pct"],
                "alertas_totales": res["alertas_totales"],
                "alertas_diarias_promedio": res["alertas_diarias_promedio"],
            }
        )
    return pd.DataFrame(rows)


def compute_typology_breakdown(
    df: pd.DataFrame,
    engine: str,
    threshold: float,
) -> pd.DataFrame:
    """Calcula cobertura (Recall) por tipología de fraude bajo el motor y umbral activos."""
    fraud_df = df[df["is_fraud"] == 1].copy()
    if fraud_df.empty:
        return pd.DataFrame(
            columns=["fraud_type", "tipologia", "casos", "detectados", "perdidos", "recall_pct"]
        )

    scores = compute_engine_scores(fraud_df, engine)
    fraud_df["pred_alert"] = (scores >= float(threshold)).astype(int)

    rows: list[dict] = []
    for ftype in ["viaje_imposible", "monto_atipico_nocturno", "velocidad_rafaga", "card_testing"]:
        grp = fraud_df[fraud_df["fraud_type"] == ftype]
        if grp.empty:
            continue
        total = int(len(grp))
        detected = int(grp["pred_alert"].sum())
        rows.append(
            {
                "fraud_type": ftype,
                "tipologia": TYPOLOGY_LABELS.get(ftype, ftype),
                "casos": total,
                "detectados": detected,
                "perdidos": total - detected,
                "recall_pct": round(detected / total * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


def build_approach_comparison(df: pd.DataFrame, n_days: int = N_DAYS) -> pd.DataFrame:
    """Calcula la tabla comparativa de los tres enfoques con sus alertas base."""
    if df.empty:
        return pd.DataFrame()

    y_true = df["is_fraud"].to_numpy(dtype=int)
    configs = [
        (ENGINE_RULES, df["rule_alert"].to_numpy(dtype=int), df["rule_score"].to_numpy(dtype=float) / 100.0),
        (ENGINE_ISO, df["iso_alert"].to_numpy(dtype=int), df["iso_score"].to_numpy(dtype=float)),
        (ENGINE_HYBRID, df["hybrid_alert"].to_numpy(dtype=int), df["hybrid_score"].to_numpy(dtype=float)),
    ]

    rows: list[dict] = []
    has_two_classes = len(np.unique(y_true)) > 1
    for name, y_pred, y_score in configs:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr_pct = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        total_alerts = int(tp + fp)
        rows.append(
            {
                "Enfoque": name,
                "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "PR-AUC": round(float(average_precision_score(y_true, y_score)), 4) if has_two_classes else 0.0,
                "FPR (%)": round(float(fpr_pct), 2),
                "VP": int(tp),
                "FP": int(fp),
                "Alertas / Día": round(total_alerts / max(n_days, 1), 1),
            }
        )
    return pd.DataFrame(rows)


def filter_priority_alerts(
    df: pd.DataFrame,
    engine: str,
    threshold: float,
    selected_typologies: list[str] | None = None,
    only_alerted: bool = True,
    top_n: int = 100,
) -> pd.DataFrame:
    """Retorna la bandeja de alertas prioritarias ordenadas por score de riesgo."""
    if df.empty:
        return pd.DataFrame()

    out = df.copy()
    out["score_activo"] = np.round(compute_engine_scores(out, engine), 4)
    out["alerta_simulada"] = (out["score_activo"] >= float(threshold)).astype(int)

    if only_alerted:
        out = out[out["alerta_simulada"] == 1]

    if selected_typologies:
        out = out[out["fraud_type"].isin(selected_typologies)]

    out = out.sort_values(["score_activo", "amount_cop"], ascending=[False, False]).head(top_n)
    cols = [
        "tx_id",
        "timestamp",
        "account_id",
        "channel",
        "city",
        "amount_cop",
        "reglas_disparadas",
        "rule_score",
        "iso_score",
        "hybrid_score",
        "score_activo",
        "fraud_type",
    ]
    available_cols = [c for c in cols if c in out.columns]
    return out[available_cols].reset_index(drop=True)


def _load_or_build_scored_df() -> pd.DataFrame:
    """Carga `alertas_reglas` desde SQLite si existe; si no, ejecuta todo en memoria."""
    if DB_PATH.exists():
        try:
            with closing(sqlite3.connect(str(DB_PATH))) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "alertas_reglas" in tables:
                    return pd.read_sql_query("SELECT * FROM alertas_reglas", conn)
        except sqlite3.Error:
            pass

    raw_df = generate_transactions(seed=SEED)
    return evaluate_sql_rules(raw_df, db_path=None)


@st.cache_data(show_spinner="Cargando transacciones y ejecutando motor antifraude...")
def load_fraud_data() -> tuple[pd.DataFrame, dict]:
    """Carga el dataset sintético, aplica reglas SQL y entrena Isolation Forest (cacheado)."""
    scored_df = _load_or_build_scored_df()
    final_df, summary = train_and_evaluate(scored_df, save_summary_path=None)
    return final_df, summary


def _configure_matplotlib() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
        }
    )


def _plot_comparison_and_channels(comp_df: pd.DataFrame, filtered_df: pd.DataFrame) -> plt.Figure:
    """Gráfico Tab 1: Comparación Precision/Recall/F1 + Tasa de fraude por canal."""
    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=130)

    # Panel izquierdo: Precision, Recall, F1 por enfoque
    metric_cols = ["Precision", "Recall", "F1-Score"]
    x = np.arange(len(metric_cols))
    width = 0.25
    colors = [COLOR_AMBER, COLOR_BLUE, COLOR_NAVY]

    for i, (_, row) in enumerate(comp_df.iterrows()):
        vals = [row[m] for m in metric_cols]
        bars = axes[0].bar(x + (i - 1) * width, vals, width=width, label=row["Enfoque"], color=colors[i])
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[0].set_title("Precision, Recall y F1-Score por Enfoque")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_cols)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Puntaje (0 a 1)")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel derecho: Tasa de fraude por canal
    ch_stats = (
        filtered_df.groupby("channel", as_index=False)
        .agg(total=("tx_id", "count"), fraudes=("is_fraud", "sum"))
    )
    ch_stats["tasa_pct"] = ch_stats["fraudes"] / ch_stats["total"] * 100.0
    ch_stats = ch_stats.sort_values("tasa_pct", ascending=True)

    bars2 = axes[1].barh(ch_stats["channel"], ch_stats["tasa_pct"], color=COLOR_TEAL)
    axes[1].set_title("Tasa de Fraude por Canal Seleccionado (%)")
    axes[1].set_xlabel("Tasa de fraude (%)")
    max_rate = max(float(ch_stats["tasa_pct"].max()), 0.5)
    axes[1].set_xlim(0, max_rate * 1.28)
    for bar, (_, row) in zip(bars2, ch_stats.iterrows()):
        axes[1].text(
            bar.get_width() + max_rate * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{row['tasa_pct']:.2f}% ({int(row['fraudes'])})",
            va="center",
            fontsize=8.5,
        )

    plt.tight_layout()
    return fig


def _plot_threshold_and_confusion(
    sim: dict,
    curve_df: pd.DataFrame,
    engine: str,
    threshold: float,
    analyst_capacity: int,
) -> plt.Figure:
    """Gráfico Tab 2: Matriz de confusión + Curva de volumen de alertas vs Recall."""
    _configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=130)

    # Panel izquierdo: Matriz de confusión del umbral activo
    cm = np.array([[sim["tn"], sim["fp"]], [sim["fn"], sim["tp"]]])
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
    axes[0].set_title(f"Matriz de Confusión — {engine}\n(Umbral = {threshold:.2f} | FPR = {sim['fpr_pct']:.2f}%)")

    # Panel derecho: Trade-off Alertas/día vs Recall y Precision
    ax1 = axes[1]
    ax1.plot(
        curve_df["threshold"],
        curve_df["recall"] * 100.0,
        color=COLOR_NAVY,
        linewidth=2.2,
        label="Recall (%)",
    )
    ax1.plot(
        curve_df["threshold"],
        curve_df["precision"] * 100.0,
        color=COLOR_TEAL,
        linewidth=2.0,
        linestyle="-.",
        label="Precision (%)",
    )
    ax1.axvline(threshold, color=COLOR_AMBER, linestyle="--", linewidth=1.8, label=f"Umbral actual ({threshold:.2f})")
    ax1.set_title("Trade-off: Sensibilidad (Recall/Precision) vs. Carga Operativa")
    ax1.set_xlabel("Umbral de alerta (Score)")
    ax1.set_ylabel("Recall / Precision (%)")
    ax1.set_ylim(0, 105)

    ax2 = ax1.twinx()
    ax2.plot(
        curve_df["threshold"],
        curve_df["alertas_diarias_promedio"],
        color=COLOR_RED,
        linewidth=1.8,
        alpha=0.85,
        label="Alertas / día",
    )
    ax2.axhline(
        analyst_capacity,
        color=COLOR_GRAY,
        linestyle=":",
        linewidth=1.6,
        label=f"Capacidad ({analyst_capacity}/día)",
    )
    ax2.set_ylabel("Alertas diarias promedio", color=COLOR_RED)
    ax2.tick_params(axis="y", labelcolor=COLOR_RED)
    ax2.grid(False)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best", fontsize=7.8)

    plt.tight_layout()
    return fig


def _plot_typology_recall(typology_df: pd.DataFrame, threshold: float) -> plt.Figure:
    """Gráfico horizontal de Recall (%) por tipología de fraude."""
    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 3.3), dpi=130)
    ordered = typology_df.sort_values("recall_pct", ascending=True)
    palette = [COLOR_TEAL, COLOR_AMBER, COLOR_RED, COLOR_NAVY][: len(ordered)]

    bars = ax.barh(ordered["tipologia"], ordered["recall_pct"], color=palette)
    ax.set_title(f"Cobertura (Recall %) por Tipología de Fraude — Umbral {threshold:.2f}")
    ax.set_xlabel("Recall (%)")
    ax.set_xlim(0, 118)
    for bar, (_, row) in zip(bars, ordered.iterrows()):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{row['recall_pct']:.1f}% ({int(row['detectados'])}/{int(row['casos'])})",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    return fig


def main() -> None:
    """Renderiza el dashboard interactivo de Streamlit."""
    st.set_page_config(
        page_title="Simulador Antifraude — Banco Pacífico Digital",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Simulador de Alertas de Fraude Bancario")
    st.caption(
        "Banco Pacífico Digital (datos 100% sintéticos, SEED = 42) · "
        "SQL Window Functions + Isolation Forest + Enfoque Híbrido"
    )

    df, _summary = load_fraud_data()

    # --- Barra lateral de controles ---
    with st.sidebar:
        st.header("⚙️ Parámetros de Simulación")

        selected_channels = st.multiselect(
            "Canales transaccionales",
            options=CHANNELS,
            default=CHANNELS,
            help="Filtra el universo de transacciones por canal operativo.",
        )

        engine = st.selectbox(
            "Motor de detección",
            options=ENGINE_OPTIONS,
            index=0,
            help="Selecciona qué puntaje de riesgo se evalúa con el umbral interactivo.",
        )

        threshold = st.slider(
            "Umbral de sensibilidad (Score de alerta)",
            min_value=0.05,
            max_value=0.95,
            value=float(HYBRID_ALERT_THRESHOLD),
            step=0.01,
            help=(
                "Umbral sobre el score normalizado [0, 1]. "
                "Menos umbral = mayor Recall pero más falsos positivos (fatiga de alertas)."
            ),
        )

        analyst_capacity = st.slider(
            "Capacidad diaria del equipo (alertas/día)",
            min_value=5,
            max_value=60,
            value=15,
            step=1,
            help="Límite operativo de alertas que los analistas pueden investigar por día.",
        )

        st.divider()
        st.markdown(
            "**Referencias de operación:**\n"
            "- Híbrido por defecto: `0.44`\n"
            "- Reglas SQL por defecto: `0.40`\n"
            "- Isolation Forest típico: `~0.50`"
        )

    if not selected_channels:
        st.warning("Selecciona al menos un canal transaccional en la barra lateral para simular.")
        st.stop()

    filtered_df = df[df["channel"].isin(selected_channels)].copy()
    sim = simulate_threshold(filtered_df, engine=engine, threshold=threshold, n_days=N_DAYS)
    delta_capacity = round(sim["alertas_diarias_promedio"] - analyst_capacity, 1)

    # --- 5 Tarjetas KPI superiores ---
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Transacciones filtradas",
        f"{sim['total_tx']:,}",
        f"{sim['fraud_rate_pct']:.2f}% fraude ({sim['total_fraud']:,})",
        delta_color="off",
    )
    c2.metric(
        "Fraudes detectados (Recall)",
        f"{sim['recall'] * 100:.1f}%",
        f"{sim['tp']:,} / {sim['total_fraud']:,} casos",
        delta_color="normal",
    )
    c3.metric(
        "Precisión",
        f"{sim['precision'] * 100:.1f}%",
        f"F1: {sim['f1']:.3f}",
        delta_color="normal",
    )
    c4.metric(
        "Tasa de Falsos Positivos (FPR)",
        f"{sim['fpr_pct']:.2f}%",
        f"{sim['fp']:,} falsas alertas",
        delta_color="inverse",
    )
    c5.metric(
        "Alertas diarias promedio",
        f"{sim['alertas_diarias_promedio']:.1f} / día",
        f"{delta_capacity:+.1f} vs capacidad ({analyst_capacity}/día)",
        delta_color="inverse",
    )

    if sim["alertas_diarias_promedio"] > analyst_capacity:
        st.warning(
            f"⚠️ Sobrecarga operativa: el umbral **{threshold:.2f}** genera "
            f"**{sim['alertas_diarias_promedio']:.1f} alertas/día**, superando la capacidad del equipo "
            f"({analyst_capacity}/día). Sube el umbral para reducir la fatiga de alertas."
        )
    else:
        st.success(
            f"✅ Operación dentro de capacidad: **{sim['alertas_diarias_promedio']:.1f} alertas/día** "
            f"(margen disponible de {abs(delta_capacity):.1f}/día) con **{sim['recall'] * 100:.1f}%** de Recall."
        )

    # --- 3 Pestañas interactivas ---
    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Comparación de Enfoques",
            "🎚️ Simulador de Umbral y Fatiga de Alertas",
            "🚨 Bandeja de Alertas Prioritarias",
        ]
    )

    with tab1:
        st.subheader("Reglas SQL vs. Isolation Forest vs. Enfoque Híbrido")
        comp_df = build_approach_comparison(filtered_df, n_days=N_DAYS)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        fig1 = _plot_comparison_and_channels(comp_df, filtered_df)
        st.pyplot(fig1)
        plt.close(fig1)

    with tab2:
        st.subheader(f"Impacto Operativo del Umbral ({engine} @ {threshold:.2f})")
        curve_df = build_threshold_curve(filtered_df, engine=engine, n_days=N_DAYS)
        fig2 = _plot_threshold_and_confusion(
            sim=sim,
            curve_df=curve_df,
            engine=engine,
            threshold=threshold,
            analyst_capacity=analyst_capacity,
        )
        st.pyplot(fig2)
        plt.close(fig2)

        st.markdown("#### Desglose de Detección por Tipología de Fraude")
        typology_df = compute_typology_breakdown(filtered_df, engine=engine, threshold=threshold)
        if not typology_df.empty:
            col_chart, col_tbl = st.columns([3, 2])
            with col_chart:
                fig3 = _plot_typology_recall(typology_df, threshold=threshold)
                st.pyplot(fig3)
                plt.close(fig3)
            with col_tbl:
                st.dataframe(
                    typology_df[["tipologia", "casos", "detectados", "perdidos", "recall_pct"]].rename(
                        columns={
                            "tipologia": "Tipología",
                            "casos": "Casos",
                            "detectados": "Detectados",
                            "perdidos": "Perdidos",
                            "recall_pct": "Recall (%)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

    with tab3:
        st.subheader("Bandeja de Alertas Prioritarias para Analistas")
        f_col1, f_col2, f_col3 = st.columns([3, 1, 1])
        available_types = sorted(filtered_df["fraud_type"].unique().tolist())
        with f_col1:
            selected_typologies = st.multiselect(
                "Filtrar por tipología",
                options=available_types,
                default=available_types,
                format_func=lambda k: ALL_TYPOLOGY_LABELS.get(k, k),
            )
        with f_col2:
            only_alerted = st.checkbox("Solo alertas sobre umbral", value=True)
        with f_col3:
            top_n = st.selectbox("Máx. filas", options=[50, 100, 250], index=1)

        alerts_df = filter_priority_alerts(
            filtered_df,
            engine=engine,
            threshold=threshold,
            selected_typologies=selected_typologies,
            only_alerted=only_alerted,
            top_n=top_n,
        )

        st.caption(
            f"Mostrando **{len(alerts_df):,}** transacciones prioritarias ordenadas por score de `{engine}`."
        )
        st.dataframe(
            alerts_df.rename(
                columns={
                    "tx_id": "ID Tx",
                    "timestamp": "Fecha y Hora",
                    "account_id": "Cuenta",
                    "channel": "Canal",
                    "city": "Ciudad",
                    "amount_cop": "Monto (COP)",
                    "reglas_disparadas": "Reglas SQL Disparadas",
                    "rule_score": "Score Reglas",
                    "iso_score": "Score IF",
                    "hybrid_score": "Score Híbrido",
                    "score_activo": "Score Activo",
                    "fraud_type": "Tipología Real",
                }
            ),
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    main()
