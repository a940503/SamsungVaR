from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


CSV_PATH = Path(r"C:\Users\a9405\Downloads\Samsung Electronics Co Stock Price History (1).csv")
TARGET_PRICE = 200_000.0
TRADING_DAYS = 252
YEARS = 1.0


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def load_prices(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")

    for col in ["Price", "Open", "High", "Low"]:
        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex=False))

    return df.sort_values("Date").reset_index(drop=True)


def estimate_gbm_params(df: pd.DataFrame) -> tuple[float, float, float]:
    log_returns = np.log(df["Price"] / df["Price"].shift(1)).dropna()

    daily_log_mean = float(log_returns.mean())
    daily_log_vol = float(log_returns.std(ddof=1))

    sigma = daily_log_vol * math.sqrt(TRADING_DAYS)
    log_drift = daily_log_mean * TRADING_DAYS

    # In GBM, log return drift = mu - 0.5 * sigma^2.
    mu = log_drift + 0.5 * sigma**2
    return mu, sigma, log_drift


def probability_below_target(
    spot: float,
    target: float,
    mu: float,
    sigma: float,
    years: float = YEARS,
) -> float:
    z = (math.log(target / spot) - (mu - 0.5 * sigma**2) * years) / (
        sigma * math.sqrt(years)
    )
    return normal_cdf(z)


def main() -> None:
    df = load_prices(CSV_PATH)
    mu, sigma, log_drift = estimate_gbm_params(df)

    spot = float(df["Price"].iloc[-1])
    probability = probability_below_target(spot, TARGET_PRICE, mu, sigma)

    print(f"data_start: {df['Date'].iloc[0].date()}")
    print(f"data_end: {df['Date'].iloc[-1].date()}")
    print(f"spot: {spot:,.0f}")
    print(f"target_price: {TARGET_PRICE:,.0f}")
    print(f"mu_annual_gbm: {mu:.6f} ({mu * 100:.2f}%)")
    print(f"volatility_annual: {sigma:.6f} ({sigma * 100:.2f}%)")
    print(f"annual_log_drift: {log_drift:.6f} ({log_drift * 100:.2f}%)")
    print(f"probability_1y_below_target: {probability:.8f} ({probability * 100:.4f}%)")


if __name__ == "__main__":
    main()
