"""Plotting utilities for backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from quantitative_trading_backtester.backtester import BacktestResult


def _prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_equity_curve(result: BacktestResult, output_path: str | Path) -> Path:
    """Save an equity curve plot."""

    path = _prepare_output_path(output_path)
    fig, ax = plt.subplots(figsize=(11, 6))
    result.equity_curve.plot(ax=ax, color="#1f77b4", linewidth=2)
    ax.set_title(f"Equity Curve: {result.ticker} {result.strategy_name}")
    ax.set_ylabel("Portfolio Value ($)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_drawdown(result: BacktestResult, output_path: str | Path) -> Path:
    """Save a drawdown plot."""

    path = _prepare_output_path(output_path)
    drawdown = result.equity_curve / result.equity_curve.cummax() - 1
    fig, ax = plt.subplots(figsize=(11, 5))
    drawdown.plot(ax=ax, color="#d62728", linewidth=1.8)
    ax.fill_between(drawdown.index, drawdown.to_numpy(), 0, color="#d62728", alpha=0.2)
    ax.set_title(f"Drawdown: {result.ticker} {result.strategy_name}")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_strategy_comparison(results: list[BacktestResult], output_path: str | Path) -> Path:
    """Save a normalized equity comparison plot for multiple strategies."""

    if not results:
        raise ValueError("At least one result is required for comparison.")

    path = _prepare_output_path(output_path)
    normalized = pd.DataFrame(
        {
            result.strategy_name: result.equity_curve / result.equity_curve.iloc[0]
            for result in results
        }
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    normalized.plot(ax=ax, linewidth=2)
    ax.set_title(f"Strategy Comparison: {results[0].ticker}")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
