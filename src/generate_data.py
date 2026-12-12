"""Generador reproducible de transacciones bancarias sintéticas con fraude.

Entidad ficticia: Banco Pacífico Digital (100% sintético, sin datos reales).
Genera ~60,000 transacciones en 90 días para 2,500 cuentas con desbalance
extremo (~1.5% - 2.0% de fraude) e inyecta 4 tipologías realistas:
  1. velocidad_rafaga: 4+ transacciones en menos de 10 minutos.
  2. viaje_imposible: cambio de ciudad/país en menos de 30 minutos.
  3. monto_atipico_nocturno: monto > 5x promedio histórico en madrugada (00:00-05:00).
  4. card_testing: micro-transacciones seguidas de una compra grande en E-commerce.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CHANNELS,
    CHANNEL_WEIGHTS,
    COLOMBIAN_CITIES,
    COLOMBIAN_CITY_WEIGHTS,
    INTERNATIONAL_HIGH_RISK_CITIES,
    MERCHANT_CATEGORIES,
    N_ACCOUNTS,
    N_DAYS,
    RAW_CSV_PATH,
    SEED,
    START_DATE,
    TARGET_LEGIT_TX,
    ensure_directories,
)


def _sample_legit_hours(rng: np.random.Generator, size: int) -> np.ndarray:
    """Muestrea horas del día con baja actividad en madrugada y pico diurno."""
    hour_probs = np.array(
        [
            0.008, 0.006, 0.005, 0.005, 0.006, 0.015,  # 00-05
            0.032, 0.050, 0.064, 0.070, 0.072, 0.074,  # 06-11
            0.076, 0.072, 0.068, 0.066, 0.064, 0.062,  # 12-17
            0.055, 0.045, 0.035, 0.025, 0.015, 0.010,  # 18-23
        ],
        dtype=float,
    )
    hour_probs /= hour_probs.sum()
    return rng.choice(np.arange(24), size=size, p=hour_probs)


def generate_accounts(rng: np.random.Generator, n_accounts: int = N_ACCOUNTS) -> pd.DataFrame:
    """Crea el maestro sintético de cuentas con ciudad base y ticket promedio."""
    account_ids = [f"CTA-{i:05d}" for i in range(1, n_accounts + 1)]
    home_cities = rng.choice(COLOMBIAN_CITIES, size=n_accounts, p=COLOMBIAN_CITY_WEIGHTS)
    # Ticket promedio por cuenta (log-normal entre ~$45.000 y ~$650.000 COP)
    avg_amounts = np.clip(rng.lognormal(mean=11.9, sigma=0.55, size=n_accounts), 45_000, 650_000)
    return pd.DataFrame(
        {
            "account_id": account_ids,
            "home_city": home_cities,
            "base_avg_amount": np.round(avg_amounts, -2),
        }
    )


def generate_transactions(
    n_accounts: int = N_ACCOUNTS,
    n_legit: int = TARGET_LEGIT_TX,
    n_days: int = N_DAYS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Genera el dataset completo de transacciones legítimas + tipologías de fraude."""
    rng = np.random.default_rng(seed)
    accounts = generate_accounts(rng, n_accounts=n_accounts)
    base_ts = pd.Timestamp(START_DATE)

    # 1. Transacciones legítimas
    acc_idx = rng.integers(0, n_accounts, size=n_legit)
    acc_ids = accounts["account_id"].to_numpy()[acc_idx]
    home_cities = accounts["home_city"].to_numpy()[acc_idx]
    base_avgs = accounts["base_avg_amount"].to_numpy()[acc_idx]

    day_offsets = rng.integers(0, n_days, size=n_legit)
    hours = _sample_legit_hours(rng, n_legit)
    minutes = rng.integers(0, 60, size=n_legit)
    seconds = rng.integers(0, 60, size=n_legit)
    timestamps = (
        base_ts
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )

    # 95% en ciudad base, 4.5% en otra ciudad colombiana (viaje normal), 0.5% internacional
    loc_draw = rng.random(size=n_legit)
    cities = home_cities.copy()
    domestic_travel_mask = (loc_draw >= 0.95) & (loc_draw < 0.995)
    intl_legit_mask = loc_draw >= 0.995
    cities[domestic_travel_mask] = rng.choice(
        COLOMBIAN_CITIES, size=int(domestic_travel_mask.sum()), p=COLOMBIAN_CITY_WEIGHTS
    )
    cities[intl_legit_mask] = rng.choice(
        INTERNATIONAL_HIGH_RISK_CITIES[:3], size=int(intl_legit_mask.sum())
    )

    channels = rng.choice(CHANNELS, size=n_legit, p=CHANNEL_WEIGHTS)
    merchants = rng.choice(MERCHANT_CATEGORIES, size=n_legit)
    # Monto legítimo centrado alrededor del promedio del cliente (con cola moderada)
    multipliers = np.clip(rng.lognormal(mean=-0.08, sigma=0.45, size=n_legit), 0.15, 3.8)
    amounts = np.round(base_avgs * multipliers, 2)

    legit_df = pd.DataFrame(
        {
            "account_id": acc_ids,
            "timestamp": timestamps,
            "amount_cop": amounts,
            "channel": channels,
            "city": cities,
            "merchant_category": merchants,
            "is_international": np.isin(cities, INTERNATIONAL_HIGH_RISK_CITIES).astype(int),
            "is_fraud": 0,
            "fraud_type": "legitima",
        }
    )

    # 2. Inyección de fraude (~1.75% del total: ~1,050 transacciones fraudulentas)
    fraud_rows: list[dict] = []

    # Escala proporcional cuando se usa en tests con n_legit pequeño
    scale = max(n_legit / TARGET_LEGIT_TX, 0.05)

    # Tipología A: Velocidad / ráfaga (4 a 6 transacciones en < 10 minutos)
    n_burst_events = max(3, int(round(65 * scale)))
    for _ in range(n_burst_events):
        acc = accounts.iloc[int(rng.integers(0, n_accounts))]
        start_t = base_ts + pd.Timedelta(
            days=int(rng.integers(5, n_days - 1)),
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 45)),
        )
        n_tx = int(rng.integers(4, 7))
        channel = str(rng.choice(["E-commerce", "App Móvil", "Web"], p=[0.50, 0.30, 0.20]))
        city = str(acc["home_city"]) if rng.random() < 0.7 else str(rng.choice(INTERNATIONAL_HIGH_RISK_CITIES))
        elapsed_sec = 0
        for _k in range(n_tx):
            elapsed_sec += int(rng.integers(30, 110))
            amt = round(float(acc["base_avg_amount"]) * float(rng.uniform(1.2, 3.2)), 2)
            fraud_rows.append(
                {
                    "account_id": acc["account_id"],
                    "timestamp": start_t + pd.Timedelta(seconds=elapsed_sec),
                    "amount_cop": amt,
                    "channel": channel,
                    "city": city,
                    "merchant_category": "Tecnología" if channel == "E-commerce" else "Transferencia P2P",
                    "is_international": int(city in INTERNATIONAL_HIGH_RISK_CITIES),
                    "is_fraud": 1,
                    "fraud_type": "velocidad_rafaga",
                }
            )

    # Tipología B: Viaje imposible / geo-jump (< 30 minutos entre ciudades distintas)
    n_geo_events = max(3, int(round(230 * scale)))
    # Tomamos transacciones legítimas existentes como ancla para crear saltos reales
    anchor_sample = legit_df.sample(n=min(n_geo_events, len(legit_df)), random_state=seed + 1)
    for _, anchor in anchor_sample.iterrows():
        origin_city = str(anchor["city"])
        if rng.random() < 0.65:
            dest_city = str(rng.choice(INTERNATIONAL_HIGH_RISK_CITIES))
        else:
            other_cities = [c for c in COLOMBIAN_CITIES if c != origin_city]
            dest_city = str(rng.choice(other_cities))

        # 85% dentro de <30 min (regla exacta), 15% entre 31 y 45 min (sutil para ML)
        delta_min = int(rng.integers(4, 28)) if rng.random() < 0.85 else int(rng.integers(31, 46))
        acc_avg = float(accounts.loc[accounts["account_id"] == anchor["account_id"], "base_avg_amount"].iloc[0])
        amt = round(acc_avg * float(rng.uniform(1.8, 4.8)), 2)
        fraud_rows.append(
            {
                "account_id": anchor["account_id"],
                "timestamp": anchor["timestamp"] + pd.Timedelta(minutes=delta_min),
                "amount_cop": amt,
                "channel": str(rng.choice(["POS/Tarjeta", "ATM", "E-commerce", "Web"], p=[0.30, 0.20, 0.35, 0.15])),
                "city": dest_city,
                "merchant_category": "Viajes y Aerolíneas" if "(INTL)" in dest_city else "Tecnología",
                "is_international": int(dest_city in INTERNATIONAL_HIGH_RISK_CITIES),
                "is_fraud": 1,
                "fraud_type": "viaje_imposible",
            }
        )

    # Tipología C: Pico de monto atípico en horario nocturno (00:00 - 05:00)
    n_spike_events = max(3, int(round(240 * scale)))
    for _ in range(n_spike_events):
        acc = accounts.iloc[int(rng.integers(0, n_accounts))]
        # 85% entre 00:00-04:59 y >5x (regla exacta); 15% sutil (23h o 4.2x-4.9x) para ML
        if rng.random() < 0.85:
            hour = int(rng.integers(0, 5))
            ratio = float(rng.uniform(5.2, 11.5))
        else:
            hour = int(rng.choice([0, 1, 2, 3, 4, 23]))
            ratio = float(rng.uniform(4.2, 4.95))

        ts = base_ts + pd.Timedelta(
            days=int(rng.integers(5, n_days - 1)),
            hours=hour,
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )
        city = str(acc["home_city"]) if rng.random() < 0.6 else str(rng.choice(INTERNATIONAL_HIGH_RISK_CITIES))
        fraud_rows.append(
            {
                "account_id": acc["account_id"],
                "timestamp": ts,
                "amount_cop": round(float(acc["base_avg_amount"]) * ratio, 2),
                "channel": str(rng.choice(["Web", "App Móvil", "E-commerce", "ATM"], p=[0.35, 0.30, 0.25, 0.10])),
                "city": city,
                "merchant_category": "Transferencia P2P",
                "is_international": int(city in INTERNATIONAL_HIGH_RISK_CITIES),
                "is_fraud": 1,
                "fraud_type": "monto_atipico_nocturno",
            }
        )

    # Tipología D: Card-testing (2 micro-transacciones seguidas de una compra grande en E-commerce)
    n_card_test_events = max(2, int(round(85 * scale)))
    for _ in range(n_card_test_events):
        acc = accounts.iloc[int(rng.integers(0, n_accounts))]
        start_t = base_ts + pd.Timedelta(
            days=int(rng.integers(5, n_days - 1)),
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 40)),
        )
        city = str(rng.choice(INTERNATIONAL_HIGH_RISK_CITIES)) if rng.random() < 0.55 else str(acc["home_city"])
        # 2 micro-transacciones de prueba ($3.000 - $12.000 COP)
        for step in range(2):
            fraud_rows.append(
                {
                    "account_id": acc["account_id"],
                    "timestamp": start_t + pd.Timedelta(minutes=step * 2, seconds=int(rng.integers(10, 50))),
                    "amount_cop": round(float(rng.uniform(3_000, 12_000)), 2),
                    "channel": "E-commerce",
                    "city": city,
                    "merchant_category": "Entretenimiento",
                    "is_international": int(city in INTERNATIONAL_HIGH_RISK_CITIES),
                    "is_fraud": 1,
                    "fraud_type": "card_testing",
                }
            )
        # Compra grande en E-commerce 4 a 15 minutos después
        large_amt = round(max(950_000.0, float(acc["base_avg_amount"]) * float(rng.uniform(4.5, 9.0))), 2)
        fraud_rows.append(
            {
                "account_id": acc["account_id"],
                "timestamp": start_t + pd.Timedelta(minutes=int(rng.integers(6, 16))),
                "amount_cop": large_amt,
                "channel": "E-commerce",
                "city": city,
                "merchant_category": "Tecnología",
                "is_international": int(city in INTERNATIONAL_HIGH_RISK_CITIES),
                "is_fraud": 1,
                "fraud_type": "card_testing",
            }
        )

    fraud_df = pd.DataFrame(fraud_rows)
    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sort_values(["timestamp", "account_id"]).reset_index(drop=True)
    df.insert(0, "tx_id", [f"TX-{i:07d}" for i in range(1, len(df) + 1)])
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def run() -> pd.DataFrame:
    """Genera y guarda el dataset sintético en data/raw/transacciones_banco_pacifico.csv."""
    ensure_directories()
    df = generate_transactions()
    df.to_csv(RAW_CSV_PATH, index=False)
    fraud_rate = df["is_fraud"].mean() * 100
    print(
        f"[generate_data] Generadas {len(df):,} transacciones "
        f"({df['is_fraud'].sum():,} fraudes | {fraud_rate:.2f}%) -> {RAW_CSV_PATH}"
    )
    return df


if __name__ == "__main__":
    run()
