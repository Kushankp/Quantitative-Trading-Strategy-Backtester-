"""Momentum strategy."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantitative_trading_backtester.strategies.base import Strategy, StrategyConfig, bounded_allocation


@dataclass(frozen=True)
class MomentumStrategy(Strategy):
    """Go long when short moving average is above long moving average."""

    short_window: int = 50
    long_window: int = 200
    allocation: float = 1.0

    @property
    def config(self) -> StrategyConfig:
        return StrategyConfig(
            name=f"momentum_{self.short_window}_{self.long_window}",
            allocation=self.allocation,
        )

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        if self.short_window >= self.long_window:
            raise ValueError("short_window must be less than long_window.")

        prices = data["Adj Close"]
        short_ma = prices.rolling(self.short_window, min_periods=self.short_window).mean()
        long_ma = prices.rolling(self.long_window, min_periods=self.long_window).mean()
        signal = (short_ma > long_ma).astype(float) * self.allocation
        return bounded_allocation(signal, self.allocation)
