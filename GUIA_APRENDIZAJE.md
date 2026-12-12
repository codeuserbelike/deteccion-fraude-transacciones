# Guía de Aprendizaje y Preparación de Entrevistas — Detección de Fraude Bancario

Esta guía está diseñada para que domines cada componente de `deteccion-fraude-transacciones` y puedas explicarlo con claridad, criterio de negocio y rigor técnico en entrevistas de **Analítica de Datos, Riesgo y Ciencia de Datos** (por ejemplo, prácticas y roles junior en banca).

---

## 1. Recorrido Archivo por Archivo

| Archivo | Qué hace | Qué destacar en entrevista |
| :--- | :--- | :--- |
| `src/config.py` | Centraliza rutas, semilla fija (`SEED = 42`), canales, ciudades colombianas + destinos internacionales y umbrales de reglas. | Evita *números mágicos* dispersos y garantiza **100% de reproducibilidad**. |
| `src/generate_data.py` | Genera **60,056 transacciones** en 90 días para 2,500 cuentas con **1.76% de fraude (1,056 casos)** en 4 tipologías: ráfaga de velocidad, viaje imposible, monto nocturno >5x y *card-testing*. | Incluye casos sutiles justo debajo de los umbrales rígidos para reflejar cómo los defraudadores intentan evadir reglas estáticas. |
| `sql/reglas_fraude.sql` | Consulta SQL portable (SQLite + PostgreSQL) con **CTEs y Window Functions**: `LAG()`, `AVG() OVER (PARTITION BY account_id)` y ventanas móviles `RANGE BETWEEN 600 PRECEDING AND CURRENT ROW`. | Muestra dominio de SQL analítico avanzado sin traer toda la tabla a memoria ni hacer *self-joins* costosos. |
| `src/sql_rules.py` | Carga el CSV en `output/fraude.db` usando `sqlite3` estándar, crea un índice compuesto `(account_id, ts_epoch, tx_id)` y ejecuta `reglas_fraude.sql`. | Uso de índices para acelerar particiones por cuenta y orden temporal. |
| `src/model.py` | Calcula variables conductuales (`amount_ratio`, `rolling_1h_tx_count`, `rapid_city_change`, etc.), entrena **Isolation Forest** (sin usar `is_fraud`) y combina ambos mundos en un `hybrid_score`. | Separación clara entre entrenamiento no supervisado y evaluación posterior con etiquetas reales. |
| `src/charts.py` | Genera 4 gráficos ejecutivos en `docs/img/` orientados a negocio (desbalance, horarios/montos, curvas Precision-Recall y fatiga de alertas). | Visualizaciones pensadas para audiencias técnicas y de negocio. |
| `src/report.py` | Produce `output/reporte_alertas_fraude.xlsx` con 3 hojas (Resumen Ejecutivo, Comparación de Enfoques y Top 100 Alertas Prioritarias) y formato condicional. | Entrega accionable para un equipo real de monitoreo antifraude. |
| `tests/test_fraude.py` | 5 pruebas unitarias con `pytest` que validan esquema, reglas SQL sobre un *fixture* controlado, *feature engineering*, métricas y reporte Excel. | Buenas prácticas de ingeniería de software y CI en GitHub Actions. |

---

## 2. Conceptos Clave que Debes Dominar

### A. ¿Por qué falla el Accuracy en detección de fraude? (Paradoja del Accuracy)
En nuestro dataset hay **1,056 fraudes** sobre **60,056 transacciones** (**1.76%**).
Si construyes un modelo "tonto" que siempre predice `0` (legítima), obtiene:
- **Accuracy = 98.24%** (parece excelente)
- **Recall = 0.00%** (no detectó un solo fraude y el banco perdió **$672 millones COP**)

Por eso en fraude bancario miramos **Precision**, **Recall**, **F1-Score**, **PR-AUC** y **FPR**.

### B. PR-AUC vs ROC-AUC
- **ROC-AUC** grafica *True Positive Rate* vs *False Positive Rate*. Cuando hay 59,000 transacciones legítimas (`TN` enorme), cientos de falsos positivos apenas mueven el eje X (`FPR`), haciendo que ROC-AUC parezca artificialmente optimista (por ejemplo, Isolation Forest e Híbrido tienen ambos **ROC-AUC = 0.990**).
- **PR-AUC** (área bajo la curva Precision-Recall) ignora los verdaderos negativos (`TN`) y se concentra en la clase minoritaria (fraude). Por eso distingue mucho mejor el costo real de los falsos positivos: **Reglas SQL = 0.582** vs **Híbrido = 0.932** vs **Isolation Forest = 0.942**.

### C. Fatiga de Alertas (Alert Fatigue) y FPR
En un banco real cada alerta implica costo: llamadas al cliente, bloqueos temporales de tarjeta o tiempo de un analista de fraude.
- **Isolation Forest solo** generó **1,322 alertas** (14.7/día), de las cuales **339 eran falsos positivos** (FPR = **0.57%**).
- **El Enfoque Híbrido** bajó los falsos positivos de **339 a 217** (**-36% de falsas alertas**, FPR = **0.37%**, 13.3 alertas/día) manteniendo casi intacto el Recall (**92.8%** vs **93.1%**).

### D. Cómo funcionan las Window Functions en `sql/reglas_fraude.sql`
1. `LAG(ts_epoch) OVER (PARTITION BY account_id ORDER BY ts_epoch, tx_id)`: trae el tiempo de la transacción anterior **de la misma cuenta** sin colapsar filas (a diferencia de `GROUP BY`). Así calculamos `mins_since_prev` y detectamos **viajes imposibles** (< 30 min en distinta ciudad).
2. `AVG(amount_cop) OVER (PARTITION BY account_id)`: calcula el ticket promedio histórico personal de cada cuenta para detectar picos nocturnos mayores a **5x** el comportamiento habitual del cliente (no un umbral fijo igual para todos).
3. `COUNT(*) OVER (PARTITION BY account_id ORDER BY ts_epoch RANGE BETWEEN 600 PRECEDING AND CURRENT ROW)`: cuenta cuántas transacciones ocurrieron en los últimos **600 segundos (10 minutos)** exactos, disparando la regla de **velocidad/ráfaga** si `>= 4`.

### E. Intuición de Isolation Forest
A diferencia de modelos supervisados (como XGBoost o Random Forest), **Isolation Forest es no supervisado**: no necesita etiquetas de fraude para entrenarse.
- Construye múltiples árboles dividiendo aleatoriamente las variables conductuales (`amount_ratio`, `rolling_1h_tx_count`, `rapid_city_change`, `night_hour_flag`, etc.).
- Los puntos **normales** (densos y agrupados) requieren **muchos cortes** para quedar aislados.
- Las **anomalías** (raras y extremas) quedan aisladas en **muy pocos cortes** (camino promedio corto en los árboles).
- Ventaja bancaria: puede detectar **nuevas modalidades de fraude** que todavía no existen en las reglas SQL ni en los históricos etiquetados.

---

## 3. 10 Preguntas de Entrevista (con Respuestas Basadas en tus Datos Reales)

### 1. ¿Por qué usaste un enfoque híbrido en lugar de quedarte solo con Isolation Forest o solo con Reglas SQL?
> "Las reglas SQL lograron **95.1% de precisión** y apenas **30 falsos positivos** (FPR 0.05%), pero solo detectaron el **55.1%** del fraude porque son rígidas. Isolation Forest subió la cobertura al **93.1%**, pero multiplicó por 11 los falsos positivos (339 FP). Al combinar ambos en un puntaje híbrido, mantuve **92.8% de Recall**, subí el **F1-Score a 0.870** (el más alto de los tres) y reduje los falsos positivos en **36%** frente a Isolation Forest solo."

### 2. ¿Por qué las reglas SQL tuvieron solo 33.3% de recall en *card-testing* y 41.1% en *velocidad_rafaga*?
> "En *card-testing* inyectamos 2 micro-transacciones seguidas de 1 compra grande en E-commerce. La regla SQL dispara la alerta exactamente en la compra grande (1 de 3 = 33.3%), mientras que las micro-transacciones previas aún no completaban el patrón. Algo similar pasa en ráfagas de velocidad: la regla `tx_count_10m >= 4` dispara a partir de la 4ª transacción. Isolation Forest, al evaluar el conjunto de variables en ventana de 1 hora, identifica también las transacciones vecinas del ataque."

### 3. ¿Usaste la columna `is_fraud` para entrenar Isolation Forest?
> "No. Isolation Forest se entrenó de forma estrictamente **no supervisada** usando únicamente las 11 variables conductuales escaladas con `StandardScaler`. La etiqueta `is_fraud` se utilizó únicamente al final para auditar y comparar el desempeño de los tres enfoques."

### 4. ¿Cuál es la diferencia entre `GROUP BY` y una Window Function como `AVG() OVER (PARTITION BY account_id)`?
> "`GROUP BY` colapsa todas las transacciones de una cuenta en una sola fila resumen. La Window Function calcula el promedio de la cuenta **manteniendo el detalle fila a fila de cada transacción**, lo que me permite dividir inmediatamente `amount_cop / account_avg_amount` en la misma consulta."

### 5. ¿Existe algún riesgo de *data leakage* en `AVG(amount_cop) OVER (PARTITION BY account_id)`?
> "Excelente pregunta. En este prototipo batch sobre 90 días usé el promedio completo de la cuenta por simplicidad de lectura. En producción en tiempo real, lo correcto es restringir la ventana a transacciones estrictamente anteriores (`ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` o una tabla de perfiles históricos calculados hasta el día `t-1`) para evitar que un pico fraudulento infle el promedio del propio cliente."

### 6. ¿Por qué `E-commerce` tuvo la tasa de fraude más alta (6.82%)?
> "En el dataset sintético —reflejando el comportamiento real de banca digital— los ataques de *card-testing* y gran parte de las ráfagas de velocidad y viajes imposibles ocurren en transacciones no presentes (*Card-Not-Present*), donde no hay chip EMV ni biometría física. Eso explica que `E-commerce` tenga **6.82%** de fraude frente a **0.44%** en `POS/Tarjeta`."

### 7. ¿Cómo ajustarías el umbral del modelo híbrido si el equipo de monitoreo solo puede revisar 8 alertas diarias?
> "El modelo híbrido produce un `hybrid_score` continuo entre 0 y 1. En lugar de reentrenar el modelo, subiría el umbral de corte (`HYBRID_ALERT_THRESHOLD`, actualmente 0.44) utilizando la curva Precision-Recall hasta que el volumen promedio diario coincida con la capacidad operativa del equipo (8 alertas/día), priorizando siempre las alertas `CRÍTICA` del Top 100."

### 8. ¿Qué mejorarías si llevaras este proyecto a producción en un banco real como Bancolombia?
> "Cuatro cosas: (1) usar ventanas estrictamente causales (`t-1`) para evitar fuga de información; (2) añadir un modelo **supervisado** (LightGBM/XGBoost) entrenado con los casos confirmados por analistas manteniendo Isolation Forest como detector de anomalías nuevas (*zero-day*); (3) validar temporalmente con *out-of-time split* (entrenar en meses 1–2, evaluar en mes 3); y (4) monitorear *data drift* en distribución de montos y canales."

### 9. ¿Cómo aseguraste que el código sea mantenible y confiable?
> "Separé el proyecto en módulos con responsabilidad única (`generate_data`, `sql_rules`, `model`, `charts`, `report`), centralicé parámetros en `config.py`, fijé `SEED = 42` para reproducibilidad, y escribí 5 pruebas unitarias en `pytest` que corren automáticamente en GitHub Actions en cada `push`."

### 10. ¿Qué le dirías a un gerente no técnico sobre el valor de este proyecto?
> "Con el motor híbrido detectamos **980 de 1,056 fraudes** (92.8% de cobertura) revisando apenas **13 alertas diarias** sobre más de 660 transacciones por día, reduciendo en un **36%** las falsas alarmas que incomodan a los clientes legítimos y saturan al equipo de monitoreo."
