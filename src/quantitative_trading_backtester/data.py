"""Market data loading utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


@dataclass(frozen=True)
class DataRequest:
    """Parameters used to request historical market data."""

    ticker: str
    start: str
    end: str | None = None


def download_ohlcv(request: DataRequest) -> pd.DataFrame:
    """Download and validate historical OHLCV data from Yahoo Finance."""

    import yfinance as yf

    data = yf.download(
        request.ticker,
        start=request.start,
        end=request.end,
        auto_adjust=False,
        progress=False,
        group_by="column",
    )
    if data.empty:
        raise ValueError(f"No data returned for ticker {request.ticker!r}.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {', '.join(missing)}")

    return clean_ohlcv(data[REQUIRED_COLUMNS])


def clean_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    """Return normalized OHLCV data with a DatetimeIndex and no missing prices."""

    cleaned = data.copy()
    cleaned.index = pd.to_datetime(cleaned.index)
    cleaned = cleaned.sort_index()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=["Open", "High", "Low", "Close", "Adj Close"])
    cleaned["Volume"] = cleaned["Volume"].fillna(0)
    return cleaned


def generate_sample_ohlcv(periods: int = 756, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic OHLCV data for offline examples and tests."""

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)

    returns = rng.normal(loc=0.00045, scale=0.012, size=periods)
    trend = 0.00025 * np.sin(np.linspace(0, 12 * np.pi, periods))
    close = 100 * np.exp(np.cumsum(returns + trend))
    open_ = close * (1 + rng.normal(0, 0.003, periods))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.018, periods))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.018, periods))
    volume = rng.integers(1_000_000, 5_000_000, periods)

    data = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": volume,
        },
        index=dates,
    )
    return clean_ohlcv(data)
