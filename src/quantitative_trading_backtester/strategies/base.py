"""Strategy interfaces and shared helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyConfig:
    """Common strategy configuration."""

    name: str
    allocation: float = 1.0


class Strategy(ABC):
    """Base class for strategies that emit daily target allocations."""

    config: StrategyConfig

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Return target allocations indexed by date, usually between 0 and 1."""


def bounded_allocation(signal: pd.Series, allocation: float) -> pd.Series:
    """Clean a target allocation series and constrain it to long-only exposure."""

    cleaned = signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return cleaned.clip(lower=0.0, upper=allocation)
