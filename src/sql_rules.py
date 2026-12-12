"""Carga de transacciones en SQLite y ejecución del motor de reglas SQL.

Utiliza exclusivamente la biblioteca estándar `sqlite3` y lee la consulta
desde `sql/reglas_fraude.sql` (compatible con SQLite y PostgreSQL).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.config import DB_PATH, RAW_CSV_PATH, SQL_RULES_PATH, ensure_directories


def _prepare_transactions_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas auxiliares `ts_epoch` y `tx_hour` para SQL portable."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    # Segundos UNIX en int64 (independiente de unidad ns/us en pandas)
    out["ts_epoch"] = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    out["tx_hour"] = ts.dt.hour.astype(int)
    return out


def _describe_triggered_rules(row: pd.Series) -> str:
    """Construye una etiqueta legible con las reglas disparadas."""
    rules: list[str] = []
    if row["flag_velocidad"]:
        rules.append("VELOCIDAD_RAFAGA")
    if row["flag_viaje_imposible"]:
        rules.append("VIAJE_IMPOSIBLE")
    if row["flag_monto_nocturno"]:
        rules.append("MONTO_NOCTURNO")
    if row["flag_card_testing"]:
        rules.append("CARD_TESTING")
    return ", ".join(rules) if rules else "NINGUNA"


def evaluate_sql_rules(
    df: pd.DataFrame,
    db_path: Path | None = DB_PATH,
    sql_path: Path = SQL_RULES_PATH,
) -> pd.DataFrame:
    """Carga `df` en SQLite, ejecuta `reglas_fraude.sql` y retorna el resultado."""
    prepared = _prepare_transactions_for_sql(df)
    sql_query = sql_path.read_text(encoding="utf-8")

    conn_target = str(db_path) if db_path is not None else ":memory:"
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(conn_target)) as conn:
        with conn:
            prepared.to_sql("transacciones", conn, if_exists="replace", index=False)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_acc_ts ON transacciones (account_id, ts_epoch, tx_id)"
            )
            scored_df = pd.read_sql_query(sql_query, conn)
            scored_df["reglas_disparadas"] = scored_df.apply(_describe_triggered_rules, axis=1)
            scored_df.to_sql("alertas_reglas", conn, if_exists="replace", index=False)

    return scored_df


def run(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ejecuta la evaluación de reglas SQL sobre el CSV generado y persiste fraude.db."""
    ensure_directories()
    if df is None:
        df = pd.read_csv(RAW_CSV_PATH)
    scored_df = evaluate_sql_rules(df, db_path=DB_PATH, sql_path=SQL_RULES_PATH)
    n_alerts = int(scored_df["rule_alert"].sum())
    print(
        f"[sql_rules] Evaluadas {len(scored_df):,} transacciones en {DB_PATH.name} | "
        f"Alertas por reglas SQL: {n_alerts:,} ({n_alerts / len(scored_df) * 100:.2f}%)"
    )
    return scored_df


if __name__ == "__main__":
    run()
