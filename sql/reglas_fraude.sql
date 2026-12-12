-- ============================================================================
-- Motor de Reglas de Fraude en SQL (Compatible con SQLite 3.28+ y PostgreSQL)
-- Entidad sintética: Banco Pacífico Digital
-- Técnica: CTEs + Window Functions (LAG, AVG OVER, rolling RANGE BETWEEN)
-- ============================================================================

WITH base_ventana AS (
    SELECT
        tx_id,
        account_id,
        timestamp,
        ts_epoch,
        tx_hour,
        amount_cop,
        channel,
        city,
        merchant_category,
        is_international,
        is_fraud,
        fraud_type,

        -- 1. Referencia de transacción inmediatamente anterior por cuenta
        LAG(ts_epoch) OVER (
            PARTITION BY account_id
            ORDER BY ts_epoch, tx_id
        ) AS prev_ts_epoch,

        LAG(city) OVER (
            PARTITION BY account_id
            ORDER BY ts_epoch, tx_id
        ) AS prev_city,

        -- 2. Promedio histórico personal de la cuenta (baseline)
        AVG(amount_cop) OVER (
            PARTITION BY account_id
        ) AS account_avg_amount,

        -- 3. Conteo móvil en ventana de 10 minutos (600 s) -> Regla de velocidad
        COUNT(*) OVER (
            PARTITION BY account_id
            ORDER BY ts_epoch
            RANGE BETWEEN 600 PRECEDING AND CURRENT ROW
        ) AS tx_count_10m,

        -- 4. Conteo de micro-transacciones E-commerce (<= $15.000 COP) en últimos 20 min
        SUM(
            CASE
                WHEN amount_cop <= 15000.0 AND channel = 'E-commerce' THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY account_id
            ORDER BY ts_epoch
            RANGE BETWEEN 1200 PRECEDING AND CURRENT ROW
        ) AS micro_tx_20m
    FROM transacciones
),
metricas_derivadas AS (
    SELECT
        *,
        CASE
            WHEN prev_ts_epoch IS NULL THEN NULL
            ELSE (ts_epoch - prev_ts_epoch) / 60.0
        END AS mins_since_prev,
        CASE
            WHEN account_avg_amount > 0 THEN amount_cop / account_avg_amount
            ELSE 1.0
        END AS amount_ratio_sql
    FROM base_ventana
),
banderas AS (
    SELECT
        *,
        -- Regla 1: Velocidad / ráfaga (4+ transacciones en <= 10 minutos)
        CASE
            WHEN tx_count_10m >= 4 THEN 1
            ELSE 0
        END AS flag_velocidad,

        -- Regla 2: Viaje imposible / geo-jump (cambio de ciudad en < 30 minutos)
        CASE
            WHEN prev_city IS NOT NULL
             AND city <> prev_city
             AND mins_since_prev IS NOT NULL
             AND mins_since_prev < 30.0 THEN 1
            ELSE 0
        END AS flag_viaje_imposible,

        -- Regla 3: Monto atípico nocturno (> 5x promedio personal entre 00:00 y 05:00)
        CASE
            WHEN tx_hour >= 0 AND tx_hour < 5
             AND amount_ratio_sql > 5.0 THEN 1
            ELSE 0
        END AS flag_monto_nocturno,

        -- Regla 4: Card-testing (micro-transacción previa + compra >= $800.000 en E-commerce)
        CASE
            WHEN channel = 'E-commerce'
             AND amount_cop >= 800000.0
             AND micro_tx_20m >= 1 THEN 1
            ELSE 0
        END AS flag_card_testing,

        -- Señal auxiliar: operación internacional con monto >= 2.5x promedio personal
        CASE
            WHEN is_international = 1 AND amount_ratio_sql >= 2.5 THEN 1
            ELSE 0
        END AS flag_intl_alto
    FROM metricas_derivadas
),
puntaje AS (
    SELECT
        *,
        (
            flag_velocidad * 45
            + flag_viaje_imposible * 45
            + flag_monto_nocturno * 45
            + flag_card_testing * 50
            + flag_intl_alto * 15
        ) AS raw_rule_score
    FROM banderas
)
SELECT
    tx_id,
    account_id,
    timestamp,
    ts_epoch,
    tx_hour,
    amount_cop,
    channel,
    city,
    merchant_category,
    is_international,
    is_fraud,
    fraud_type,
    ROUND(account_avg_amount, 2) AS account_avg_amount,
    ROUND(amount_ratio_sql, 3) AS amount_ratio_sql,
    ROUND(mins_since_prev, 2) AS mins_since_prev,
    tx_count_10m,
    micro_tx_20m,
    flag_velocidad,
    flag_viaje_imposible,
    flag_monto_nocturno,
    flag_card_testing,
    CASE WHEN raw_rule_score > 100 THEN 100 ELSE raw_rule_score END AS rule_score,
    CASE WHEN raw_rule_score >= 40 THEN 1 ELSE 0 END AS rule_alert
FROM puntaje
ORDER BY ts_epoch, tx_id;
