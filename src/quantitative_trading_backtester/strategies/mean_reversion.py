"""Mean reversion strategy."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantitative_trading_backtester.strategies.base import Strategy, StrategyConfig, bounded_allocation


@dataclass(frozen=True)
class MeanReversionStrategy(Strategy):
    """Buy oversold prices and exit when prices revert above their mean."""

    window: int = 20
    entry_z: float = -1.0
    exit_z: float = 0.0
    allocation: float = 1.0

    @property
    def config(self) -> StrategyConfig:
        return StrategyConfig(name=f"mean_reversion_{self.window}", allocation=self.allocation)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        prices = data["Adj Close"]
        rolling_mean = prices.rolling(self.window, min_periods=self.window).mean()
        rolling_std = prices.rolling(self.window, min_periods=self.window).std()
        z_score = (prices - rolling_mean) / rolling_std

        invested = False
        targets: list[float] = []
        for value in z_score:
            if pd.isna(value):
                targets.append(0.0)
                continue
            if not invested and value <= self.entry_z:
                invested = True
            elif invested and value >= self.exit_z:
                invested = False
            targets.append(self.allocation if invested else 0.0)

        signal = pd.Series(targets, index=data.index, name="target_allocation")
        return bounded_allocation(signal, self.allocation)
