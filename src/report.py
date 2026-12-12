"""Generación de reporte ejecutivo automatizado de alertas en Excel (openpyxl).

Hojas generadas en `output/reporte_alertas_fraude.xlsx`:
  1. Resumen Ejecutivo
  2. Comparación de Enfoques
  3. Top 100 Alertas Prioritarias
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.config import EXCEL_REPORT_PATH, ensure_directories

HEADER_FILL = PatternFill("solid", fgColor="1B365D")
SUBHEADER_FILL = PatternFill("solid", fgColor="D9E2EC")
ZEBRA_FILL = PatternFill("solid", fgColor="F7F9FC")
HIGH_ALERT_FILL = PatternFill("solid", fgColor="FADBD8")
MED_ALERT_FILL = PatternFill("solid", fgColor="FCF3CF")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1B365D")
BOLD_FONT = Font(name="Calibri", size=11, bold=True, color="1B365D")
REGULAR_FONT = Font(name="Calibri", size=10, color="222222")

THIN_BORDER = Border(
    left=Side(style="thin", color="D0D7DE"),
    right=Side(style="thin", color="D0D7DE"),
    top=Side(style="thin", color="D0D7DE"),
    bottom=Side(style="thin", color="D0D7DE"),
)


def _auto_fit_columns(ws, max_width: int = 38) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        lengths = [len(str(cell.value)) if cell.value is not None else 0 for cell in col]
        ws.column_dimensions[col_letter].width = min(max(lengths, default=10) + 4, max_width)


def _style_header_row(ws, row_idx: int, n_cols: int) -> None:
    for col_idx in range(1, n_cols + 1):
        cell = ws.cell(row=row_idx, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[row_idx].height = 24


def _build_executive_sheet(wb: Workbook, summary: dict) -> None:
    ws = wb.active
    ws.title = "Resumen Ejecutivo"
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Banco Pacífico Digital — Reporte de Detección de Fraude Transaccional"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Datos 100% sintéticos | Motor de Reglas SQL + Isolation Forest (Enfoque Híbrido)"
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="555555")

    ds = summary["dataset"]
    hyb = summary["modelos"]["hibrido"]

    # Tabla de KPIs principales
    ws["A4"] = "Indicador Clave"
    ws["B4"] = "Valor"
    _style_header_row(ws, 4, 2)

    kpis = [
        ("Total de transacciones analizadas (90 días)", f"{ds['total_transacciones']:,}"),
        ("Cuentas únicas monitoreadas", f"{ds['cuentas_unicas']:,}"),
        ("Transacciones fraudulentas (ground truth sintético)", f"{ds['total_fraudes']:,}"),
        ("Tasa de fraude (%)", f"{ds['tasa_fraude_pct']:.2f}%"),
        ("Monto total expuesto a fraude (COP)", f"${ds['monto_total_fraude_cop']:,.0f}"),
        ("Precision — Enfoque Híbrido", f"{hyb['precision']:.3f}"),
        ("Recall — Enfoque Híbrido", f"{hyb['recall']:.3f}"),
        ("F1-Score — Enfoque Híbrido", f"{hyb['f1']:.3f}"),
        ("PR-AUC — Enfoque Híbrido", f"{hyb['pr_auc']:.3f}"),
        ("Tasa de Falsos Positivos (FPR) — Híbrido", f"{hyb['fpr_pct']:.2f}%"),
        ("Alertas promedio por día (carga operativa)", f"{hyb['alertas_diarias_promedio']:.1f}"),
    ]

    for idx, (label, val) in enumerate(kpis, start=5):
        c1 = ws.cell(row=idx, column=1, value=label)
        c2 = ws.cell(row=idx, column=2, value=val)
        c1.font = REGULAR_FONT
        c2.font = BOLD_FONT
        c2.alignment = Alignment(horizontal="right")
        for c in (c1, c2):
            c.border = THIN_BORDER
            if idx % 2 == 0:
                c.fill = ZEBRA_FILL

    # Tabla de Recall por tipología
    start_row = 18
    ws.cell(row=start_row - 1, column=1, value="Cobertura (Recall) por Tipología de Fraude").font = BOLD_FONT
    headers = ["Tipología", "Casos", "Recall Reglas SQL", "Recall Isolation Forest", "Recall Híbrido"]
    for col_i, h in enumerate(headers, start=1):
        ws.cell(row=start_row, column=col_i, value=h)
    _style_header_row(ws, start_row, len(headers))

    for offset, (ftype, stats) in enumerate(summary["recall_por_tipologia"].items(), start=1):
        r = start_row + offset
        row_vals = [
            ftype,
            stats["casos"],
            stats["recall_reglas_sql"],
            stats["recall_isolation_forest"],
            stats["recall_hibrido"],
        ]
        for col_i, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r, column=col_i, value=val)
            cell.font = REGULAR_FONT
            cell.border = THIN_BORDER
            if col_i >= 3:
                cell.number_format = "0.0%"
                cell.alignment = Alignment(horizontal="right")
            elif col_i == 2:
                cell.alignment = Alignment(horizontal="right")

    _auto_fit_columns(ws)


def _build_comparison_sheet(wb: Workbook, summary: dict) -> None:
    ws = wb.create_sheet(title="Comparación de Enfoques")
    ws["A1"] = "Comparación Técnica y Operativa: Reglas SQL vs Isolation Forest vs Híbrido"
    ws["A1"].font = TITLE_FONT

    headers = [
        "Enfoque",
        "Precision",
        "Recall",
        "F1-Score",
        "PR-AUC",
        "ROC-AUC",
        "FPR (%)",
        "VP (Fraudes)",
        "FP (Falsas Alertas)",
        "FN (No Detectados)",
        "Alertas Totales",
        "Alertas / Día",
    ]
    for col_i, h in enumerate(headers, start=1):
        ws.cell(row=3, column=col_i, value=h)
    _style_header_row(ws, 3, len(headers))

    model_rows = [
        ("Reglas SQL (Window Functions)", summary["modelos"]["reglas_sql"]),
        ("Isolation Forest (No Supervisado)", summary["modelos"]["isolation_forest"]),
        ("Híbrido (Reglas SQL + Isolation Forest)", summary["modelos"]["hibrido"]),
    ]

    for row_i, (label, m) in enumerate(model_rows, start=4):
        vals = [
            label,
            m["precision"],
            m["recall"],
            m["f1"],
            m["pr_auc"],
            m["roc_auc"],
            m["fpr_pct"] / 100.0,
            m["tp"],
            m["fp"],
            m["fn"],
            m["alertas_totales"],
            m["alertas_diarias_promedio"],
        ]
        for col_i, v in enumerate(vals, start=1):
            cell = ws.cell(row=row_i, column=col_i, value=v)
            cell.font = BOLD_FONT if row_i == 6 else REGULAR_FONT
            cell.border = THIN_BORDER
            if col_i in (2, 3, 4, 5, 6):
                cell.number_format = "0.000"
                cell.alignment = Alignment(horizontal="right")
            elif col_i == 7:
                cell.number_format = "0.00%"
                cell.alignment = Alignment(horizontal="right")
            elif col_i >= 8:
                cell.number_format = "#,##0" if col_i < 12 else "0.0"
                cell.alignment = Alignment(horizontal="right")

    # Formato condicional verde/amarillo/rojo en F1-Score y PR-AUC (mayor = mejor)
    ws.conditional_formatting.add(
        "D4:E6",
        ColorScaleRule(
            start_type="min", start_color="FADBD8",
            mid_type="percentile", mid_value=50, mid_color="FCF3CF",
            end_type="max", end_color="D4EFDF",
        ),
    )
    # Formato condicional inverso en FPR (menor = mejor)
    ws.conditional_formatting.add(
        "G4:G6",
        ColorScaleRule(
            start_type="min", start_color="D4EFDF",
            mid_type="percentile", mid_value=50, mid_color="FCF3CF",
            end_type="max", end_color="FADBD8",
        ),
    )

    _auto_fit_columns(ws)


def _build_top_alerts_sheet(wb: Workbook, df: pd.DataFrame, top_n: int = 100) -> None:
    ws = wb.create_sheet(title="Top 100 Alertas Prioritarias")
    ws["A1"] = f"Cola de Revisión — Top {top_n} Alertas Prioritarias (Ordenadas por Score Híbrido)"
    ws["A1"].font = TITLE_FONT

    cols = [
        ("tx_id", "ID Transacción"),
        ("account_id", "Cuenta"),
        ("timestamp", "Fecha y Hora"),
        ("amount_cop", "Monto (COP)"),
        ("channel", "Canal"),
        ("city", "Ciudad"),
        ("rule_score", "Score Reglas"),
        ("iso_score", "Score IF"),
        ("hybrid_score", "Score Híbrido"),
        ("reglas_disparadas", "Reglas Disparadas"),
    ]
    headers = [h for _, h in cols] + ["Prioridad"]
    for col_i, h in enumerate(headers, start=1):
        ws.cell(row=3, column=col_i, value=h)
    _style_header_row(ws, 3, len(headers))

    top_df = df.sort_values(["hybrid_score", "amount_cop"], ascending=[False, False]).head(top_n)
    for offset, (_, row) in enumerate(top_df.iterrows(), start=1):
        r = 3 + offset
        h_score = float(row["hybrid_score"])
        priority = "CRÍTICA" if h_score >= 0.70 else ("ALTA" if h_score >= 0.50 else "MEDIA")

        for col_i, (col_key, _) in enumerate(cols, start=1):
            val = row[col_key]
            cell = ws.cell(row=r, column=col_i, value=val)
            cell.font = REGULAR_FONT
            cell.border = THIN_BORDER
            if col_key == "amount_cop":
                cell.number_format = "$#,##0"
                cell.alignment = Alignment(horizontal="right")
            elif col_key in ("iso_score", "hybrid_score"):
                cell.number_format = "0.000"
                cell.alignment = Alignment(horizontal="right")
            elif col_key == "rule_score":
                cell.number_format = "0"
                cell.alignment = Alignment(horizontal="right")

        p_cell = ws.cell(row=r, column=len(headers), value=priority)
        p_cell.font = BOLD_FONT
        p_cell.alignment = Alignment(horizontal="center")
        p_cell.border = THIN_BORDER

    last_row = 3 + len(top_df)
    if last_row >= 4:
        # Formato condicional por escala en Score Híbrido (columna I)
        ws.conditional_formatting.add(
            f"I4:I{last_row}",
            ColorScaleRule(
                start_type="min", start_color="FCF3CF",
                mid_type="percentile", mid_value=50, mid_color="F5B7B1",
                end_type="max", end_color="E74C3C",
            ),
        )
        # Resaltado de prioridad CRÍTICA / ALTA (columna K)
        ws.conditional_formatting.add(
            f"K4:K{last_row}",
            CellIsRule(operator="equal", formula=['"CRÍTICA"'], fill=HIGH_ALERT_FILL),
        )
        ws.conditional_formatting.add(
            f"K4:K{last_row}",
            CellIsRule(operator="equal", formula=['"ALTA"'], fill=MED_ALERT_FILL),
        )

    ws.freeze_panes = "A4"
    _auto_fit_columns(ws)


def generate_excel_report(
    df: pd.DataFrame,
    summary: dict,
    output_path: Path = EXCEL_REPORT_PATH,
) -> Path:
    """Construye y guarda el archivo Excel con las 3 hojas de gestión de alertas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    _build_executive_sheet(wb, summary)
    _build_comparison_sheet(wb, summary)
    _build_top_alerts_sheet(wb, df, top_n=100)
    wb.save(output_path)
    return output_path


def run(df: pd.DataFrame, summary: dict) -> Path:
    """Genera el reporte Excel en output/reporte_alertas_fraude.xlsx."""
    ensure_directories()
    out_path = generate_excel_report(df, summary, output_path=EXCEL_REPORT_PATH)
    print(f"[report] Reporte Excel generado -> {out_path}")
    return out_path
