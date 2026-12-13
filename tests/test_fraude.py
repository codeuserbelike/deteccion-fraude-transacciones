"""Pruebas unitarias para el pipeline de detección de fraude bancario."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from app.dashboard import (
    ENGINE_HYBRID,
    ENGINE_ISO,
    ENGINE_RULES,
    build_threshold_curve,
    compute_typology_breakdown,
    filter_priority_alerts,
    simulate_threshold,
)
from src.generate_data import generate_transactions
from src.model import FEATURE_COLUMNS, engineer_features, train_and_evaluate
from src.report import generate_excel_report
from src.sql_rules import evaluate_sql_rules


def test_synthetic_schema_and_imbalance():
    """Verifica columnas esperadas, reproducibilidad y tasa realista de desbalance."""
    df = generate_transactions(n_accounts=250, n_legit=6000, n_days=30, seed=42)
    expected_cols = {
        "tx_id",
        "account_id",
        "timestamp",
        "amount_cop",
        "channel",
        "city",
        "merchant_category",
        "is_international",
        "is_fraud",
        "fraud_type",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) > 6000

    fraud_rate = df["is_fraud"].mean()
    assert 0.010 <= fraud_rate <= 0.030, f"Tasa de fraude inesperada: {fraud_rate:.4f}"

    # Reproducibilidad exacta con misma semilla
    df2 = generate_transactions(n_accounts=250, n_legit=6000, n_days=30, seed=42)
    pd.testing.assert_frame_equal(df, df2)


def test_sql_window_rules_detect_velocity_and_geojump():
    """Valida que sql/reglas_fraude.sql detecte ráfaga de velocidad y viaje imposible."""
    fixture = pd.DataFrame(
        [
            # Cuenta 1: 4 transacciones en 6 minutos -> debe disparar flag_velocidad
            {"tx_id": "TX-1", "account_id": "CTA-001", "timestamp": "2026-01-10 10:00:00", "amount_cop": 100000.0, "channel": "Web", "city": "Bogotá", "merchant_category": "Tecnología", "is_international": 0, "is_fraud": 1, "fraud_type": "velocidad_rafaga"},
            {"tx_id": "TX-2", "account_id": "CTA-001", "timestamp": "2026-01-10 10:02:00", "amount_cop": 110000.0, "channel": "Web", "city": "Bogotá", "merchant_category": "Tecnología", "is_international": 0, "is_fraud": 1, "fraud_type": "velocidad_rafaga"},
            {"tx_id": "TX-3", "account_id": "CTA-001", "timestamp": "2026-01-10 10:04:00", "amount_cop": 120000.0, "channel": "Web", "city": "Bogotá", "merchant_category": "Tecnología", "is_international": 0, "is_fraud": 1, "fraud_type": "velocidad_rafaga"},
            {"tx_id": "TX-4", "account_id": "CTA-001", "timestamp": "2026-01-10 10:06:00", "amount_cop": 130000.0, "channel": "Web", "city": "Bogotá", "merchant_category": "Tecnología", "is_international": 0, "is_fraud": 1, "fraud_type": "velocidad_rafaga"},
            # Cuenta 2: salto de Bogotá a Miami en 12 minutos -> debe disparar flag_viaje_imposible
            {"tx_id": "TX-5", "account_id": "CTA-002", "timestamp": "2026-01-10 14:00:00", "amount_cop": 80000.0, "channel": "POS/Tarjeta", "city": "Bogotá", "merchant_category": "Restaurantes", "is_international": 0, "is_fraud": 0, "fraud_type": "legitima"},
            {"tx_id": "TX-6", "account_id": "CTA-002", "timestamp": "2026-01-10 14:12:00", "amount_cop": 450000.0, "channel": "POS/Tarjeta", "city": "Miami (INTL)", "merchant_category": "Viajes y Aerolíneas", "is_international": 1, "is_fraud": 1, "fraud_type": "viaje_imposible"},
        ]
    )

    scored = evaluate_sql_rules(fixture, db_path=None)
    tx4 = scored.loc[scored["tx_id"] == "TX-4"].iloc[0]
    tx6 = scored.loc[scored["tx_id"] == "TX-6"].iloc[0]

    assert tx4["flag_velocidad"] == 1
    assert tx4["rule_alert"] == 1
    assert tx6["flag_viaje_imposible"] == 1
    assert tx6["rule_alert"] == 1


def test_feature_engineering_columns_and_values():
    """Comprueba que las variables conductuales se calculen sin nulos y con rangos válidos."""
    raw = generate_transactions(n_accounts=80, n_legit=1200, n_days=15, seed=42)
    scored = evaluate_sql_rules(raw, db_path=None)
    feats = engineer_features(scored)

    for col in FEATURE_COLUMNS:
        assert col in feats.columns, f"Falta variable: {col}"
        assert feats[col].isna().sum() == 0, f"Hay nulos en {col}"

    assert (feats["rolling_1h_tx_count"] >= 1).all()
    assert (feats["rolling_1h_amount_sum"] >= feats["amount_cop"] - 1e-6).all()


def test_isolation_forest_and_hybrid_metrics_bounds():
    """Valida rangos de métricas [0, 1] y mejora operativa del enfoque híbrido."""
    raw = generate_transactions(n_accounts=150, n_legit=3000, n_days=20, seed=42)
    scored = evaluate_sql_rules(raw, db_path=None)
    final_df, summary = train_and_evaluate(scored, save_summary_path=None)

    assert {"iso_score", "iso_alert", "hybrid_score", "hybrid_alert"}.issubset(final_df.columns)
    for model_key in ("reglas_sql", "isolation_forest", "hibrido"):
        m = summary["modelos"][model_key]
        for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc", "fpr"):
            assert 0.0 <= m[metric] <= 1.0, f"{model_key}.{metric} fuera de rango: {m[metric]}"
        assert m["alertas_totales"] > 0

    assert summary["modelos"]["hibrido"]["pr_auc"] >= 0.40


def test_excel_report_generation(tmp_path: Path):
    """Verifica que el reporte Excel se cree con las 3 hojas y formato esperado."""
    raw = generate_transactions(n_accounts=80, n_legit=1000, n_days=15, seed=42)
    scored = evaluate_sql_rules(raw, db_path=None)
    final_df, summary = train_and_evaluate(scored, save_summary_path=None)

    xlsx_path = tmp_path / "reporte_test.xlsx"
    generate_excel_report(final_df, summary, output_path=xlsx_path)

    assert xlsx_path.exists()
    wb = load_workbook(xlsx_path)
    assert wb.sheetnames == [
        "Resumen Ejecutivo",
        "Comparación de Enfoques",
        "Top 100 Alertas Prioritarias",
    ]
    ws_top = wb["Top 100 Alertas Prioritarias"]
    # Fila 3 es encabezado + 100 filas de alertas -> 103 filas
    assert ws_top.max_row == 103


def test_dashboard_threshold_simulation_monotonicity():
    """Verifica que subir el umbral reduzca el volumen de alertas y mantenga métricas válidas."""
    raw = generate_transactions(n_accounts=80, n_legit=1000, n_days=15, seed=42)
    scored = evaluate_sql_rules(raw, db_path=None)
    final_df, _ = train_and_evaluate(scored, save_summary_path=None)

    for engine in (ENGINE_HYBRID, ENGINE_ISO, ENGINE_RULES):
        low = simulate_threshold(final_df, engine=engine, threshold=0.25, n_days=15)
        high = simulate_threshold(final_df, engine=engine, threshold=0.75, n_days=15)
        assert low["alertas_totales"] >= high["alertas_totales"]
        assert low["recall"] >= high["recall"]
        assert 0.0 <= low["fpr"] <= 1.0
        assert 0.0 <= high["precision"] <= 1.0

    curve = build_threshold_curve(final_df, engine=ENGINE_HYBRID, n_days=15)
    assert len(curve) > 10
    assert {"threshold", "precision", "recall", "fpr_pct", "alertas_diarias_promedio"}.issubset(curve.columns)


def test_dashboard_typology_and_priority_alerts_helpers():
    """Valida el desglose por tipología y el filtrado de la bandeja de alertas prioritarias."""
    raw = generate_transactions(n_accounts=80, n_legit=1000, n_days=15, seed=42)
    scored = evaluate_sql_rules(raw, db_path=None)
    final_df, _ = train_and_evaluate(scored, save_summary_path=None)

    typology_df = compute_typology_breakdown(final_df, engine=ENGINE_HYBRID, threshold=0.44)
    assert not typology_df.empty
    assert (typology_df["casos"] == typology_df["detectados"] + typology_df["perdidos"]).all()

    alerts_df = filter_priority_alerts(
        final_df,
        engine=ENGINE_HYBRID,
        threshold=0.44,
        selected_typologies=["viaje_imposible", "card_testing"],
        only_alerted=True,
        top_n=25,
    )
    assert len(alerts_df) <= 25
    assert set(alerts_df["fraud_type"]).issubset({"viaje_imposible", "card_testing"})
    assert alerts_df["score_activo"].is_monotonic_decreasing
