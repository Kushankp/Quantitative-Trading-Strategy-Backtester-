from __future__ import annotations

from quantitative_trading_backtester.backtester import BacktestConfig, Backtester
from quantitative_trading_backtester.data import generate_sample_ohlcv
from quantitative_trading_backtester.metrics import summarize_performance
from quantitative_trading_backtester.strategies import MomentumStrategy


def test_backtester_produces_portfolio_series() -> None:
    data = generate_sample_ohlcv(periods=260)
    strategy = MomentumStrategy(short_window=20, long_window=60)
    result = Backtester(BacktestConfig(initial_capital=10_000)).run(data, strategy, "TEST")

    assert len(result.data) == len(data)
    assert result.equity_curve.iloc[-1] > 0
    assert {"cash", "shares", "portfolio_value", "daily_return"}.issubset(result.data.columns)


def test_metrics_include_required_statistics() -> None:
    data = generate_sample_ohlcv(periods=260)
    strategy = MomentumStrategy(short_window=20, long_window=60)
    result = Backtester().run(data, strategy, "TEST")
    summary = summarize_performance(result)

    for metric in ["sharpe_ratio", "max_drawdown", "cagr", "alpha", "beta", "volatility", "win_rate"]:
        assert metric in summary.index
