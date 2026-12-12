"""Punto de entrada único del pipeline de detección de fraude bancario.

Ejecuta en secuencia:
  1. generate_data: genera dataset sintético reproducible (~60,000 tx, ~1.7% fraude)
  2. sql_rules: carga SQLite y evalúa reglas con Window Functions (sql/reglas_fraude.sql)
  3. model: ingeniaría de variables + Isolation Forest + score Híbrido + métricas JSON
  4. charts: genera 4 gráficos ejecutivos en docs/img/
  5. report: genera reporte Excel de alertas prioritarias en output/
"""

from __future__ import annotations

from src import charts, generate_data, model, report, sql_rules


def main() -> None:
    print("=== Pipeline de Detección de Fraude — Banco Pacífico Digital ===")
    raw_df = generate_data.run()
    scored_df = sql_rules.run(raw_df)
    final_df, summary = model.run(scored_df)
    charts.run(final_df, summary)
    report.run(final_df, summary)
    print("=== Pipeline finalizado correctamente ===")


if __name__ == "__main__":
    main()
