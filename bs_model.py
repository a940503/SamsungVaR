"""
Modern Black-Scholes option pricing model.

Features:
- European call/put valuation
- Standard Greeks: delta, gamma, vega, theta, rho
- Implied volatility solver
- Small command-line interface

This module intentionally uses only the Python standard library so it can run
in constrained environments without installing dependencies.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Literal, Optional


OptionType = Literal["call", "put"]


SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def normal_cdf(x: float) -> float:
    """Cumulative distribution function for the standard normal distribution."""
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def normal_pdf(x: float) -> float:
    """Probability density function for the standard normal distribution."""
    return math.exp(-0.5 * x * x) / SQRT_2PI


@dataclass(frozen=True)
class BlackScholesInput:
    """Inputs for a European Black-Scholes option."""

    spot: float
    strike: float
    time_to_expiry: float
    risk_free_rate: float
    volatility: float
    dividend_yield: float = 0.0
    option_type: OptionType = "call"

    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise ValueError("spot must be greater than 0")
        if self.strike <= 0:
            raise ValueError("strike must be greater than 0")
        if self.time_to_expiry < 0:
            raise ValueError("time_to_expiry cannot be negative")
        if self.volatility < 0:
            raise ValueError("volatility cannot be negative")
        if self.option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


class BlackScholesModel:
    """Black-Scholes pricer for European options."""

    def __init__(self, params: BlackScholesInput) -> None:
        self.params = params

    @property
    def _discount_factor(self) -> float:
        return math.exp(-self.params.risk_free_rate * self.params.time_to_expiry)

    @property
    def _dividend_factor(self) -> float:
        return math.exp(-self.params.dividend_yield * self.params.time_to_expiry)

    def d1(self) -> float:
        p = self.params
        if p.time_to_expiry == 0 or p.volatility == 0:
            return math.inf if p.spot > p.strike else -math.inf

        numerator = math.log(p.spot / p.strike)
        numerator += (
            p.risk_free_rate - p.dividend_yield + 0.5 * p.volatility * p.volatility
        ) * p.time_to_expiry
        denominator = p.volatility * math.sqrt(p.time_to_expiry)
        return numerator / denominator

    def d2(self) -> float:
        p = self.params
        return self.d1() - p.volatility * math.sqrt(p.time_to_expiry)

    def price(self) -> float:
        p = self.params
        if p.time_to_expiry == 0 or p.volatility == 0:
            forward = p.spot * math.exp((p.risk_free_rate - p.dividend_yield) * p.time_to_expiry)
            payoff = forward - p.strike if p.option_type == "call" else p.strike - forward
            return max(payoff, 0.0) * self._discount_factor

        d1 = self.d1()
        d2 = self.d2()
        discounted_spot = p.spot * self._dividend_factor
        discounted_strike = p.strike * self._discount_factor

        if p.option_type == "call":
            return discounted_spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2)
        return discounted_strike * normal_cdf(-d2) - discounted_spot * normal_cdf(-d1)

    def greeks(self) -> Greeks:
        p = self.params
        if p.time_to_expiry == 0 or p.volatility == 0:
            return Greeks(delta=0.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)

        d1 = self.d1()
        d2 = self.d2()
        sqrt_t = math.sqrt(p.time_to_expiry)
        dividend_factor = self._dividend_factor
        discount_factor = self._discount_factor

        gamma = dividend_factor * normal_pdf(d1) / (p.spot * p.volatility * sqrt_t)
        vega = p.spot * dividend_factor * normal_pdf(d1) * sqrt_t / 100.0

        if p.option_type == "call":
            delta = dividend_factor * normal_cdf(d1)
            theta = (
                -p.spot * dividend_factor * normal_pdf(d1) * p.volatility / (2 * sqrt_t)
                - p.risk_free_rate * p.strike * discount_factor * normal_cdf(d2)
                + p.dividend_yield * p.spot * dividend_factor * normal_cdf(d1)
            ) / 365.0
            rho = p.strike * p.time_to_expiry * discount_factor * normal_cdf(d2) / 100.0
        else:
            delta = dividend_factor * (normal_cdf(d1) - 1.0)
            theta = (
                -p.spot * dividend_factor * normal_pdf(d1) * p.volatility / (2 * sqrt_t)
                + p.risk_free_rate * p.strike * discount_factor * normal_cdf(-d2)
                - p.dividend_yield * p.spot * dividend_factor * normal_cdf(-d1)
            ) / 365.0
            rho = -p.strike * p.time_to_expiry * discount_factor * normal_cdf(-d2) / 100.0

        return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def implied_volatility(
    market_price: float,
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    option_type: OptionType = "call",
    tolerance: float = 1e-8,
    max_iterations: int = 200,
    low: float = 1e-8,
    high: float = 5.0,
) -> Optional[float]:
    """Estimate implied volatility with bisection."""
    if market_price <= 0:
        raise ValueError("market_price must be greater than 0")

    def price_at(volatility: float) -> float:
        params = BlackScholesInput(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            dividend_yield=dividend_yield,
            option_type=option_type,
        )
        return BlackScholesModel(params).price()

    low_price = price_at(low)
    high_price = price_at(high)
    if not low_price <= market_price <= high_price:
        return None

    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        mid_price = price_at(mid)
        if abs(mid_price - market_price) <= tolerance:
            return mid
        if mid_price < market_price:
            low = mid
        else:
            high = mid

    return (low + high) / 2.0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Black-Scholes option pricer")
    parser.add_argument("--spot", type=float, required=True, help="Current underlying price")
    parser.add_argument("--strike", type=float, required=True, help="Option strike price")
    parser.add_argument("--time", type=float, required=True, help="Time to expiry in years")
    parser.add_argument("--rate", type=float, required=True, help="Risk-free rate as decimal")
    parser.add_argument("--vol", type=float, required=True, help="Volatility as decimal")
    parser.add_argument("--dividend", type=float, default=0.0, help="Dividend yield as decimal")
    parser.add_argument("--type", choices=("call", "put"), default="call", help="Option type")
    parser.add_argument("--market-price", type=float, default=None, help="Market price for IV")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    params = BlackScholesInput(
        spot=args.spot,
        strike=args.strike,
        time_to_expiry=args.time,
        risk_free_rate=args.rate,
        volatility=args.vol,
        dividend_yield=args.dividend,
        option_type=args.type,
    )
    model = BlackScholesModel(params)
    greeks = model.greeks()

    print(f"price: {model.price():.6f}")
    print(f"delta: {greeks.delta:.6f}")
    print(f"gamma: {greeks.gamma:.6f}")
    print(f"vega: {greeks.vega:.6f}")
    print(f"theta: {greeks.theta:.6f}")
    print(f"rho: {greeks.rho:.6f}")

    if args.market_price is not None:
        iv = implied_volatility(
            args.market_price,
            spot=args.spot,
            strike=args.strike,
            time_to_expiry=args.time,
            risk_free_rate=args.rate,
            dividend_yield=args.dividend,
            option_type=args.type,
        )
        print(f"implied_volatility: {iv:.6f}" if iv is not None else "implied_volatility: n/a")


if __name__ == "__main__":
    main()
