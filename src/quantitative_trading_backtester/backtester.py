"""Reusable portfolio backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantitative_trading_backtester.strategies.base import Strategy


@dataclass(frozen=True)
class BacktestConfig:
    """Portfolio simulation settings."""

    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 5.0


@dataclass(frozen=True)
class BacktestResult:
    """Backtest time series and metadata."""

    ticker: str
    strategy_name: str
    data: pd.DataFrame
    trades: pd.DataFrame
    benchmark_returns: pd.Series
    config: BacktestConfig

    @property
    def daily_returns(self) -> pd.Series:
        return self.data["daily_return"]

    @property
    def equity_curve(self) -> pd.Series:
        return self.data["portfolio_value"]


class Backtester:
    """Run long-only target-allocation strategies against daily OHLCV data."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, data: pd.DataFrame, strategy: Strategy, ticker: str) -> BacktestResult:
        """Simulate trading at each day's close using strategy target allocations."""

        if data.empty:
            raise ValueError("Cannot backtest an empty data frame.")
        if self.config.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")

        prices = data["Adj Close"].astype(float)
        targets = strategy.generate_signals(data).reindex(data.index).fillna(0.0)
        cost_rate = self.config.transaction_cost_bps / 10_000

        cash = self.config.initial_capital
        shares = 0.0
        rows: list[dict[str, float]] = []
        trades: list[dict[str, float | pd.Timestamp]] = []

        previous_value = self.config.initial_capital
        for date, price in prices.items():
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f"Invalid adjusted close price on {date}: {price}")

            starting_value = cash + shares * price
            target_value = starting_value * float(targets.loc[date])
            current_value = shares * price
            trade_value = target_value - current_value
            trade_shares = trade_value / price
            transaction_cost = abs(trade_value) * cost_rate

            cash -= trade_value + transaction_cost
            shares += trade_shares
            portfolio_value = cash + shares * price
            daily_return = portfolio_value / previous_value - 1 if previous_value else 0.0

            if abs(trade_value) > 1e-8:
                trades.append(
                    {
                        "date": date,
                        "price": price,
                        "shares": trade_shares,
                        "trade_value": trade_value,
                        "transaction_cost": transaction_cost,
                    }
                )

            rows.append(
                {
                    "price": price,
                    "target_allocation": float(targets.loc[date]),
                    "cash": cash,
                    "shares": shares,
                    "position_value": shares * price,
                    "portfolio_value": portfolio_value,
                    "daily_return": daily_return,
                    "transaction_cost": transaction_cost,
                }
            )
            previous_value = portfolio_value

        result_frame = pd.DataFrame(rows, index=data.index)
        trades_frame = pd.DataFrame(trades)
        if not trades_frame.empty:
            trades_frame["date"] = pd.to_datetime(trades_frame["date"])
            trades_frame = trades_frame.set_index("date")

        benchmark_returns = prices.pct_change().fillna(0.0)
        return BacktestResult(
            ticker=ticker,
            strategy_name=strategy.config.name,
            data=result_frame,
            trades=trades_frame,
            benchmark_returns=benchmark_returns,
            config=self.config,
        )
