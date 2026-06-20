"""Volatility-based strategy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantitative_trading_backtester.strategies.base import Strategy, StrategyConfig, bounded_allocation


@dataclass(frozen=True)
class VolatilityStrategy(Strategy):
    """Scale exposure down when realized volatility is above a target."""

    window: int = 21
    target_volatility: float = 0.18
    max_allocation: float = 1.0

    @property
    def config(self) -> StrategyConfig:
        return StrategyConfig(name=f"volatility_target_{self.window}", allocation=self.max_allocation)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        returns = data["Adj Close"].pct_change()
        realized_vol = returns.rolling(self.window, min_periods=self.window).std() * np.sqrt(252)
        target = self.target_volatility / realized_vol
        signal = target.clip(upper=self.max_allocation)
        return bounded_allocation(signal, self.max_allocation)
