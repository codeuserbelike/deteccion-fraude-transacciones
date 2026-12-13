# Detección de Fraude en Transacciones Bancarias (SQL Window Functions + Reglas + Isolation Forest)

[![CI](https://github.com/codeuserbelike/deteccion-fraude-transacciones/actions/workflows/ci.yml/badge.svg)](https://github.com/codeuserbelike/deteccion-fraude-transacciones/actions/workflows/ci.yml)

Pipeline end-to-end de analítica antifraude sobre transacciones bancarias sintéticas (**Banco Pacífico Digital**, 60,056 operaciones en 90 días, 2,500 cuentas, desbalance extremo de **1.76%** de fraude). Compara un **Motor de Reglas en SQL** (Window Functions), un modelo no supervisado de **Isolation Forest** y un **Enfoque Híbrido** enfocado en maximizar la detección mientras se controla la **fatiga de alertas (FPR)**.

---

## Problema de Negocio

En banca digital, el fraude transaccional representa menos del 2% del volumen total, pero concentra pérdidas millonarias y riesgo reputacional. Los equipos de monitoreo enfrentan dos desafíos críticos:

1. **Desbalance extremo de clases:** un modelo trivial que clasifique todo como legítimo tendría **98.24% de accuracy** y **0% de detección de fraude**. Por eso evaluamos con **Precision, Recall, F1-Score, PR-AUC y FPR**.
2. **Fatiga de alertas (Alert Fatigue):** si un modelo genera demasiados falsos positivos, los analistas de monitoreo se saturan y los clientes legítimos sufren bloqueos innecesarios.

El objetivo del proyecto es demostrar cómo combinar **reglas deterministas auditables en SQL** con **detección de anomalías conductuales (Isolation Forest)** para capturar patrones rígidos y sutiles reduciendo falsas alertas.

---

## Arquitectura del Pipeline

```mermaid
flowchart LR
    A[generate_data.py<br/>60,056 tx sintéticas<br/>4 tipologías de fraude] --> B[(SQLite fraude.db)]
    B --> C[sql/reglas_fraude.sql<br/>CTEs + LAG + AVG OVER<br/>+ RANGE BETWEEN]
    C --> D[model.py<br/>Variables conductuales<br/>+ Isolation Forest<br/>+ Score Híbrido]
    D --> E[reports/resumen_fraude.json<br/>Métricas PR-AUC / F1 / FPR]
    D --> F[charts.py<br/>4 gráficos PNG en docs/img/]
    D --> G[report.py<br/>reporte_alertas_fraude.xlsx<br/>Top 100 Alertas Prioritarias]
```

---

## Stack Tecnológico

- **Lenguaje:** Python 3.14
- **SQL Analítico:** SQLite (`sqlite3` stdlib) con consulta compatible con **PostgreSQL y SQLite** (`LAG()`, `AVG() OVER (PARTITION BY ...)`, `RANGE BETWEEN ... PRECEDING`).
- **Analítica y ML:** `pandas`, `numpy`, `scikit-learn` (`IsolationForest`, `StandardScaler`, curvas Precision-Recall).
- **Visualización y Reporting:** `matplotlib`, `seaborn`, `openpyxl` (formato condicional ejecutivo), `streamlit` (simulador interactivo), Jupyter Notebook (`nbformat`).
- **Calidad y CI:** `pytest` (7 pruebas unitarias) + GitHub Actions CI.

---

## Resultados Reales (Comparación de Enfoques)

Evaluación sobre **60,056 transacciones** (**1,056 fraudes | 1.76%**, exposición total **$672,194,902 COP**) en 90 días:

| Enfoque | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | FPR (%) | VP | FP | Alertas / Día |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reglas SQL (Window Functions)** | **0.951** | 0.551 | 0.698 | 0.582 | 0.796 | **0.05%** | 582 | **30** | 6.8 |
| **Isolation Forest (No Supervisado)** | 0.744 | **0.931** | 0.827 | **0.942** | **0.990** | 0.57% | **983** | 339 | 14.7 |
| **Híbrido (Reglas SQL + IF)** | 0.819 | 0.928 | **0.870** | 0.932 | **0.990** | 0.37% | 980 | 217 | 13.3 |

### Hallazgos Clave

- **Reglas SQL** entregan altísima precisión (**95.1%**) y mínima fricción (**0.05% FPR**), pero dejan escapar el **44.9%** del fraude (especialmente micro-transacciones previas de *card-testing* y los primeros eventos de una ráfaga).
- **Isolation Forest** captura el **93.1%** del fraude sin usar etiquetas durante el entrenamiento, pero dispara **339 falsos positivos** (FPR **0.57%**).
- **El Enfoque Híbrido** logra el mejor equilibrio operativo (**F1 = 0.870**): conserva el **92.8% de Recall** mientras **reduce en 36% los falsos positivos** respecto a Isolation Forest solo (de 339 a 217 FP; FPR baja de 0.57% a **0.37%**).
- **Canal de mayor riesgo:** `E-commerce` concentra una tasa de fraude de **6.82%** (590 de 8,653 tx), muy por encima de `POS/Tarjeta` (**0.44%**) y `App Móvil` (**0.97%**).

---

## Visualizaciones del Proyecto

### 1. Desbalance de Clases y Tipologías de Fraude
![Desbalance y Tipologías](docs/img/01_desbalance_y_tipologias.png)

### 2. Patrones Horarios y Distribución de Montos
![Patrones Horarios y Montos](docs/img/02_patrones_horarios_montos.png)

### 3. Comparación Precision-Recall por Enfoque
![Comparación Precision-Recall](docs/img/03_comparacion_modelos_pr.png)

### 4. Matriz de Confusión y Control de Fatiga de Alertas
![Matriz de Confusión y Fatiga de Alertas](docs/img/04_matriz_alertas_fpr.png)

---

## Cómo Ejecutar Localmente

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar el pipeline completo (datos -> SQL -> ML -> gráficos -> Excel)
python main.py

# 4. Ejecutar pruebas unitarias
python -m pytest -v
```

---

## Dashboard interactivo (Streamlit)

El proyecto incluye un **Simulador de Alertas de Fraude** en `app/dashboard.py` (ejecutable de inmediato sin pasos previos: si `output/fraude.db` no existe, genera el dataset sintético `SEED = 42` y ejecuta las reglas SQL + Isolation Forest en memoria):

```bash
streamlit run app/dashboard.py
```

Desde el dashboard interactivo puedes simular y explorar:
- **Filtros operativos:** selección múltiple de canales (`E-commerce`, `Web`, `ATM`, `App Móvil`, `POS/Tarjeta`) y motor de detección (`Híbrido (Reglas SQL + IF)`, `Reglas SQL` o `Isolation Forest`).
- **Trade-off Precision vs. Recall vs. Fatiga de Alertas (FPR):** deslizador de umbral de sensibilidad y deslizador de capacidad diaria del equipo de analistas (alertas/día) con KPIs en vivo y alertas de sobrecarga operativa.
- **Tres vistas interactivas:** comparación de enfoques y tasa de fraude por canal, matriz de confusión + curva de carga operativa y cobertura por tipología (`viaje_imposible`, `monto_atipico_nocturno`, `velocidad_rafaga`, `card_testing`), y bandeja de alertas prioritarias con reglas SQL disparadas y puntaje de anomalía.

---

## Estructura del Repositorio

```text
deteccion-fraude-transacciones/
├── .github/workflows/ci.yml              # Integración continua con pytest
├── app/
│   └── dashboard.py                      # Simulador interactivo de alertas en Streamlit
├── data/raw/                             # CSV sintético generado localmente (ignorado en git)
├── docs/img/                             # 4 gráficos PNG de alta resolución
├── notebooks/
│   └── 01_deteccion_fraude_sql_ml.ipynb  # Notebook ejecutado paso a paso
├── output/                               # SQLite fraude.db y reporte Excel (ignorados en git)
├── reports/
│   └── resumen_fraude.json               # Métricas reales consolidadas
├── sql/
│   └── reglas_fraude.sql                 # Motor de reglas con CTEs + Window Functions
├── src/
│   ├── config.py                         # Rutas, SEED=42, catálogos y umbrales
│   ├── generate_data.py                  # Generador sintético de 4 tipologías de fraude
│   ├── sql_rules.py                      # Carga SQLite y ejecución de reglas SQL
│   ├── model.py                          # Ingeniería de variables + Isolation Forest + Híbrido
│   ├── charts.py                         # Generación de 4 gráficos PNG
│   └── report.py                         # Reporte automatizado en Excel (openpyxl)
├── tests/
│   └── test_fraude.py                    # 7 pruebas unitarias con pytest
├── GUIA_APRENDIZAJE.md                   # Guía de estudio y preparación de entrevistas
├── main.py                               # Punto de entrada único
└── requirements.txt                      # Dependencias fijadas multiplataforma
```

---

## Aviso sobre Datos Sintéticos

Todos los datos, cuentas, transacciones y montos de **Banco Pacífico Digital** son **100% sintéticos**, generados de forma reproducible (`SEED = 42`) con fines estrictamente educativos y de portafolio. No corresponden a ninguna entidad financiera real ni contienen información sensible de clientes.
