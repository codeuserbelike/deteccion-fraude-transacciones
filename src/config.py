"""Configuración central de rutas, semilla, catálogo y umbrales de negocio.

Proyecto: Detección de Fraude en Transacciones Bancarias (Banco Pacífico Digital)
Nota: Todos los datos son 100% sintéticos y reproducibles con SEED = 42.
"""

from pathlib import Path

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "output"
DOCS_IMG_DIR = BASE_DIR / "docs" / "img"
REPORTS_DIR = BASE_DIR / "reports"
SQL_DIR = BASE_DIR / "sql"

# Archivos principales
RAW_CSV_PATH = DATA_RAW_DIR / "transacciones_banco_pacifico.csv"
DB_PATH = OUTPUT_DIR / "fraude.db"
SQL_RULES_PATH = SQL_DIR / "reglas_fraude.sql"
SUMMARY_JSON_PATH = REPORTS_DIR / "resumen_fraude.json"
EXCEL_REPORT_PATH = OUTPUT_DIR / "reporte_alertas_fraude.xlsx"

# Semilla fija para reproducibilidad total
SEED = 42

# Parámetros del dataset sintético
N_ACCOUNTS = 2_500
N_DAYS = 90
TARGET_LEGIT_TX = 59_000
START_DATE = "2026-01-01"

# Canales transaccionales y pesos base para transacciones legítimas
CHANNELS = ["App Móvil", "Web", "POS/Tarjeta", "ATM", "E-commerce"]
CHANNEL_WEIGHTS = [0.34, 0.18, 0.24, 0.10, 0.14]

# Ciudades colombianas (actividad doméstica) y ubicaciones internacionales de alto riesgo
COLOMBIAN_CITIES = [
    "Bogotá",
    "Medellín",
    "Cali",
    "Barranquilla",
    "Cartagena",
    "Bucaramanga",
    "Pereira",
    "Santa Marta",
]
COLOMBIAN_CITY_WEIGHTS = [0.32, 0.18, 0.14, 0.10, 0.08, 0.07, 0.06, 0.05]

INTERNATIONAL_HIGH_RISK_CITIES = [
    "Miami (INTL)",
    "Madrid (INTL)",
    "Ciudad de Panamá (INTL)",
    "Lagos (INTL)",
    "Bucarest (INTL)",
]

# Categorías de comercio para contexto realista
MERCHANT_CATEGORIES = [
    "Supermercados",
    "Restaurantes",
    "Transferencia P2P",
    "Servicios Públicos",
    "Tecnología",
    "Viajes y Aerolíneas",
    "Farmacias",
    "Entretenimiento",
    "Retiro Efectivo",
]

# Umbrales de reglas de negocio (alineados con sql/reglas_fraude.sql)
VELOCITY_WINDOW_MIN = 10          # Ventana de ráfaga en minutos
VELOCITY_MIN_TX = 4               # 4 o más transacciones en 10 minutos
GEO_JUMP_MAX_MIN = 30             # Cambio de ciudad/país en menos de 30 minutos
NIGHT_START_HOUR = 0              # 00:00
NIGHT_END_HOUR = 5                # hasta las 05:00 (hora < 5)
HIGH_AMOUNT_RATIO = 5.0           # Monto > 5x promedio histórico de la cuenta
CARD_TEST_MAX_AMOUNT = 15_000.0   # Micro-transacción <= $15.000 COP
CARD_TEST_LARGE_AMOUNT = 800_000.0  # Compra grande posterior >= $800.000 COP
CARD_TEST_WINDOW_MIN = 20         # Ventana entre micro-tx y compra grande (min)

# Umbral de puntaje de reglas (0-100) para disparar alerta
RULE_SCORE_THRESHOLD = 40

# Parámetros de Isolation Forest y enfoque híbrido
ISO_CONTAMINATION = 0.022
ISO_N_ESTIMATORS = 200
HYBRID_RULE_WEIGHT = 0.35
HYBRID_ISO_WEIGHT = 0.65
HYBRID_ALERT_THRESHOLD = 0.44


def ensure_directories() -> None:
    """Crea los directorios de salida requeridos si aún no existen."""
    for folder in (DATA_RAW_DIR, OUTPUT_DIR, DOCS_IMG_DIR, REPORTS_DIR, SQL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
