"""Ingeniería de variables conductuales, Isolation Forest y evaluación comparativa.

Compara tres enfoques sobre las etiquetas sintéticas de fraude:
  1. Motor de Reglas SQL (determinista)
  2. Isolation Forest (detección de anomalías no supervisada)
  3. Enfoque Híbrido (Reglas SQL + Isolation Forest)

Métricas clave en fraude bancario: Precision, Recall, F1, PR-AUC, FPR y volumen de alertas.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    CARD_TEST_MAX_AMOUNT,
    HYBRID_ALERT_THRESHOLD,
    HYBRID_ISO_WEIGHT,
    HYBRID_RULE_WEIGHT,
    ISO_CONTAMINATION,
    ISO_N_ESTIMATORS,
    N_DAYS,
    NIGHT_END_HOUR,
    NIGHT_START_HOUR,
    SEED,
    SUMMARY_JSON_PATH,
    ensure_directories,
)

FEATURE_COLUMNS = [
    "amount_ratio",
    "log_amount",
    "inv_mins_since_prev",
    "city_change_flag",
    "rapid_city_change",
    "night_hour_flag",
    "rolling_1h_tx_count",
    "rolling_1h_amount_ratio",
    "is_international",
    "is_ecommerce",
    "is_micro_tx",
]


def _compute_rolling_1h_features(
    account_ids: np.ndarray,
    ts_epochs: np.ndarray,
    amounts: np.ndarray,
    window_seconds: int = 3600,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula conteo y suma móvil de 1 hora por cuenta usando dos punteros O(n)."""
    n = len(ts_epochs)
    counts = np.zeros(n, dtype=np.int32)
    sums = np.zeros(n, dtype=np.float64)
    if n == 0:
        return counts, sums

    # Asume que el arreglo viene ordenado por (account_id, ts_epoch)
    boundaries = np.flatnonzero(account_ids[:-1] != account_ids[1:]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for start, end in zip(starts, ends):
        left = start
        running_sum = 0.0
        for right in range(start, end):
            running_sum += amounts[right]
            t_right = ts_epochs[right]
            while ts_epochs[left] < t_right - window_seconds:
                running_sum -= amounts[left]
                left += 1
            counts[right] = right - left + 1
            sums[right] = running_sum

    return counts, sums


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construye variables conductuales a nivel de cuenta y ventana temporal."""
    out = df.copy()
    if "ts_epoch" not in out.columns:
        ts = pd.to_datetime(out["timestamp"])
        out["ts_epoch"] = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
        out["tx_hour"] = ts.dt.hour.astype(int)

    out = out.sort_values(["account_id", "ts_epoch", "tx_id"]).reset_index(drop=True)

    # Promedio histórico por cuenta
    if "account_avg_amount" not in out.columns:
        out["account_avg_amount"] = out.groupby("account_id")["amount_cop"].transform("mean")

    out["amount_ratio"] = out["amount_cop"] / out["account_avg_amount"].clip(lower=1.0)
    out["log_amount"] = np.log1p(out["amount_cop"].clip(lower=0.0))

    # Delta temporal y cambio de ciudad respecto a la transacción previa de la cuenta
    prev_ts = out.groupby("account_id")["ts_epoch"].shift(1)
    prev_city = out.groupby("account_id")["city"].shift(1)
    mins_since_prev = (out["ts_epoch"] - prev_ts) / 60.0

    out["mins_since_prev_filled"] = mins_since_prev.fillna(1440.0).clip(lower=0.0, upper=1440.0)
    out["inv_mins_since_prev"] = 1.0 / (out["mins_since_prev_filled"] + 1.0)
    out["city_change_flag"] = (prev_city.notna() & (out["city"] != prev_city)).astype(int)
    out["rapid_city_change"] = (
        (out["city_change_flag"] == 1) & (out["mins_since_prev_filled"] < 60.0)
    ).astype(int)

    # Horario nocturno (00:00 - 05:00) y señales de canal/monto
    out["night_hour_flag"] = (
        (out["tx_hour"] >= NIGHT_START_HOUR) & (out["tx_hour"] < NIGHT_END_HOUR)
    ).astype(int)
    out["is_ecommerce"] = (out["channel"] == "E-commerce").astype(int)
    out["is_micro_tx"] = (out["amount_cop"] <= CARD_TEST_MAX_AMOUNT).astype(int)

    # Ventana móvil de 1 hora: número de transacciones y monto acumulado
    r_cnt, r_sum = _compute_rolling_1h_features(
        out["account_id"].to_numpy(),
        out["ts_epoch"].to_numpy(dtype=np.int64),
        out["amount_cop"].to_numpy(dtype=np.float64),
        window_seconds=3600,
    )
    out["rolling_1h_tx_count"] = r_cnt
    out["rolling_1h_amount_sum"] = np.round(r_sum, 2)
    out["rolling_1h_amount_ratio"] = out["rolling_1h_amount_sum"] / out["account_avg_amount"].clip(lower=1.0)

    # Restaurar orden cronológico global
    out = out.sort_values(["ts_epoch", "tx_id"]).reset_index(drop=True)
    return out


def _evaluate_approach(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    n_days: int = N_DAYS,
) -> dict:
    """Calcula métricas estándar de detección de fraude y carga operativa."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    total_alerts = int(tp + fp)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "fpr": round(fpr, 4),
        "fpr_pct": round(fpr * 100, 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "alertas_totales": total_alerts,
        "alertas_diarias_promedio": round(total_alerts / max(n_days, 1), 1),
    }


def train_and_evaluate(
    scored_df: pd.DataFrame,
    save_summary_path: Path | None = SUMMARY_JSON_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Entrena Isolation Forest no supervisado, construye el score híbrido y evalúa."""
    df = engineer_features(scored_df)

    # Entrenamiento NO supervisado (no utiliza `is_fraud`)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLUMNS].to_numpy(dtype=float))

    iso = IsolationForest(
        n_estimators=ISO_N_ESTIMATORS,
        contamination=ISO_CONTAMINATION,
        random_state=SEED,
        n_jobs=-1,
    )
    iso.fit(X_scaled)

    # Mayor valor = más anómalo; normalizamos robustamente a [0, 1]
    raw_anomaly = -iso.decision_function(X_scaled)
    p_low, p_high = np.percentile(raw_anomaly, [1.0, 99.8])
    denom = max(float(p_high - p_low), 1e-9)
    iso_score = np.clip((raw_anomaly - p_low) / denom, 0.0, 1.0)

    df["iso_score"] = np.round(iso_score, 4)
    df["iso_alert"] = (iso.predict(X_scaled) == -1).astype(int)

    # Enfoque Híbrido: combina reglas de negocio + anomalía estadística
    rule_norm = df["rule_score"].to_numpy(dtype=float) / 100.0
    hybrid_score = HYBRID_RULE_WEIGHT * rule_norm + HYBRID_ISO_WEIGHT * iso_score
    df["hybrid_score"] = np.round(hybrid_score, 4)
    df["hybrid_alert"] = (df["hybrid_score"] >= HYBRID_ALERT_THRESHOLD).astype(int)

    # Evaluación comparativa contra etiquetas sintéticas reales
    y_true = df["is_fraud"].to_numpy(dtype=int)
    metrics = {
        "reglas_sql": _evaluate_approach(y_true, df["rule_alert"].to_numpy(dtype=int), rule_norm),
        "isolation_forest": _evaluate_approach(y_true, df["iso_alert"].to_numpy(dtype=int), iso_score),
        "hibrido": _evaluate_approach(y_true, df["hybrid_alert"].to_numpy(dtype=int), hybrid_score),
    }

    # Recall por tipología de fraude para analizar fortalezas de cada enfoque
    typology_recall: dict[str, dict] = {}
    fraud_only = df[df["is_fraud"] == 1]
    for ftype, grp in fraud_only.groupby("fraud_type"):
        typology_recall[str(ftype)] = {
            "casos": int(len(grp)),
            "recall_reglas_sql": round(float(grp["rule_alert"].mean()), 4),
            "recall_isolation_forest": round(float(grp["iso_alert"].mean()), 4),
            "recall_hibrido": round(float(grp["hybrid_alert"].mean()), 4),
        }

    # Tasa de fraude por canal
    channel_summary = {}
    for ch, grp in df.groupby("channel"):
        channel_summary[str(ch)] = {
            "transacciones": int(len(grp)),
            "fraudes": int(grp["is_fraud"].sum()),
            "tasa_fraude_pct": round(float(grp["is_fraud"].mean() * 100), 2),
        }

    summary = {
        "entidad": "Banco Pacífico Digital (Datos 100% Sintéticos)",
        "seed": SEED,
        "dataset": {
            "total_transacciones": int(len(df)),
            "cuentas_unicas": int(df["account_id"].nunique()),
            "dias_observados": N_DAYS,
            "total_fraudes": int(y_true.sum()),
            "tasa_fraude_pct": round(float(y_true.mean() * 100), 2),
            "monto_total_fraude_cop": round(float(df.loc[df["is_fraud"] == 1, "amount_cop"].sum()), 2),
        },
        "modelos": metrics,
        "recall_por_tipologia": typology_recall,
        "fraude_por_canal": channel_summary,
    }

    if save_summary_path is not None:
        save_summary_path.parent.mkdir(parents=True, exist_ok=True)
        save_summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return df, summary


def run(scored_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ejecuta el pipeline de modelado y guarda el resumen JSON."""
    ensure_directories()
    df_final, summary = train_and_evaluate(scored_df, save_summary_path=SUMMARY_JSON_PATH)
    for name, m in summary["modelos"].items():
        print(
            f"[model] {name:16s} | Prec={m['precision']:.3f} | Rec={m['recall']:.3f} | "
            f"F1={m['f1']:.3f} | PR-AUC={m['pr_auc']:.3f} | FPR={m['fpr_pct']:.2f}% | "
            f"Alertas={m['alertas_totales']:,}"
        )
    return df_final, summary
