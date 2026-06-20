"""Performance metric calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantitative_trading_backtester.backtester import BacktestResult


TRADING_DAYS = 252


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate annualized Sharpe Ratio from daily returns."""

    excess = returns.dropna() - risk_free_rate / TRADING_DAYS
    if excess.std(ddof=0) == 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS) * excess.mean() / excess.std(ddof=0))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown as a negative percentage."""

    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1
    return float(drawdown.min())


def cagr(equity_curve: pd.Series) -> float:
    """Calculate compound annual growth rate."""

    if len(equity_curve) < 2:
        return 0.0
    years = (equity_curve.index[-1] - equity_curve.index[0]).days / 365.25
    if years <= 0:
        return 0.0
    return float((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / years) - 1)


def beta(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Calculate strategy beta relative to benchmark daily returns."""

    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    aligned.columns = ["strategy", "benchmark"]
    benchmark_var = aligned["benchmark"].var(ddof=0)
    if benchmark_var == 0:
        return 0.0
    covariance = aligned["strategy"].cov(aligned["benchmark"], ddof=0)
    return float(covariance / benchmark_var)


def alpha(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
) -> float:
    """Calculate annualized CAPM alpha."""

    strategy_mean = strategy_returns.mean() * TRADING_DAYS
    benchmark_mean = benchmark_returns.mean() * TRADING_DAYS
    strategy_beta = beta(strategy_returns, benchmark_returns)
    return float(strategy_mean - (risk_free_rate + strategy_beta * (benchmark_mean - risk_free_rate)))


def annualized_volatility(returns: pd.Series) -> float:
    """Calculate annualized return volatility."""

    return float(returns.dropna().std(ddof=0) * np.sqrt(TRADING_DAYS))


def win_rate(returns: pd.Series) -> float:
    """Calculate percentage of positive-return trading days."""

    valid_returns = returns.dropna()
    active_returns = valid_returns[valid_returns != 0]
    if active_returns.empty:
        return 0.0
    return float((active_returns > 0).mean())


def summarize_performance(result: BacktestResult, risk_free_rate: float = 0.0) -> pd.Series:
    """Return a named series containing the primary performance statistics."""

    returns = result.daily_returns.fillna(0.0)
    benchmark = result.benchmark_returns.fillna(0.0)
    equity = result.equity_curve

    summary = {
        "ticker": result.ticker,
        "strategy": result.strategy_name,
        "initial_capital": result.config.initial_capital,
        "final_value": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate),
        "max_drawdown": max_drawdown(equity),
        "alpha": alpha(returns, benchmark, risk_free_rate),
        "beta": beta(returns, benchmark),
        "volatility": annualized_volatility(returns),
        "win_rate": win_rate(returns),
        "trades": int(len(result.trades)),
        "transaction_costs": float(result.data["transaction_cost"].sum()),
    }
    return pd.Series(summary, name=result.strategy_name)
