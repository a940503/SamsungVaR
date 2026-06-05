# BS Model and Samsung GBM Estimator

This repository contains Python code for option pricing and stock price probability estimation.

## Files

- `bs_model.py`  
  Black-Scholes model for European call/put options. It calculates option price, Greeks, and implied volatility.

- `estimate_samsung_gbm.py`  
  Estimates Samsung Electronics' annualized drift (`mu`) and volatility from historical prices, then calculates the probability that the stock price will be below a target price after one year.

## Requirements

The Samsung estimator uses:

```bash
pip install numpy pandas
```

`bs_model.py` uses only the Python standard library.

## How to Run

### 1. Black-Scholes Model

```bash
python bs_model.py --spot 100 --strike 100 --time 1 --rate 0.05 --vol 0.2 --type call
```

Example with implied volatility:

```bash
python bs_model.py --spot 100 --strike 100 --time 1 --rate 0.05 --vol 0.2 --type call --market-price 10.450584
```

### 2. Samsung GBM Estimator

Update the `CSV_PATH` variable in `estimate_samsung_gbm.py` if your CSV file is in a different location.

```bash
python estimate_samsung_gbm.py
```

## Method

The Samsung estimator uses daily log returns:

```text
log_return_t = ln(Price_t / Price_{t-1})
```

Annualized volatility is estimated as:

```text
sigma = std(daily log returns) * sqrt(252)
```

The GBM drift is estimated as:

```text
mu = mean(daily log returns) * 252 + 0.5 * sigma^2
```

The one-year probability is calculated using the Geometric Brownian Motion distribution:

```text
ln(S_T / S_0) ~ Normal((mu - 0.5 * sigma^2)T, sigma^2 T)
```

## Current Result From Provided CSV

Using the Samsung Electronics CSV file:

- Data period: `2025-01-06` to `2026-06-05`
- Current price: `329,000 KRW`
- Annualized GBM drift `mu`: `142.30%`
- Annualized volatility: `49.15%`
- Probability that price is below or equal to `200,000 KRW` after one year: `0.0125%`

## Notes

This is a historical statistical estimate, not investment advice. The result is highly sensitive to the selected data period, especially because the provided CSV includes a very large price increase.
