"""Command line interface for running strategy backtests."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from quantitative_trading_backtester.backtester import BacktestConfig, BacktestResult, Backtester
from quantitative_trading_backtester.data import DataRequest, download_ohlcv, generate_sample_ohlcv
from quantitative_trading_backtester.metrics import summarize_performance
from quantitative_trading_backtester.plots import plot_drawdown, plot_equity_curve, plot_strategy_comparison
from quantitative_trading_backtester.strategies import (
    MeanReversionStrategy,
    MomentumStrategy,
    Strategy,
    VolatilityStrategy,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="qt-backtester",
        description="Run quantitative trading strategy backtests.",
    )
    parser.add_argument(
        "strategy",
        choices=["momentum", "mean-reversion", "volatility", "all"],
        help="Strategy to run.",
    )
    parser.add_argument("--ticker", default="SPY", help="Ticker symbol to download.")
    parser.add_argument("--start", default="2018-01-01", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default=None, help="Optional end date in YYYY-MM-DD format.")
    parser.add_argument("--initial-capital", type=float, default=100_000.0)
    parser.add_argument("--transaction-cost-bps", type=float, default=5.0)
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--output-dir", default="examples/outputs")
    parser.add_argument(
        "--use-sample-data",
        action="store_true",
        help="Use deterministic generated data instead of downloading from Yahoo Finance.",
    )
    parser.add_argument("--short-window", type=int, default=50, help="Momentum short MA window.")
    parser.add_argument("--long-window", type=int, default=200, help="Momentum long MA window.")
    parser.add_argument("--mean-window", type=int, default=20, help="Mean reversion z-score window.")
    parser.add_argument("--entry-z", type=float, default=-1.0, help="Mean reversion entry z-score.")
    parser.add_argument("--exit-z", type=float, default=0.0, help="Mean reversion exit z-score.")
    parser.add_argument("--vol-window", type=int, default=21, help="Volatility lookback window.")
    parser.add_argument("--target-volatility", type=float, default=0.18)
    return parser


def load_data(args: argparse.Namespace) -> pd.DataFrame:
    """Load either generated sample data or Yahoo Finance OHLCV data."""

    if args.use_sample_data:
        return generate_sample_ohlcv()
    return download_ohlcv(DataRequest(ticker=args.ticker, start=args.start, end=args.end))


def build_strategies(args: argparse.Namespace) -> list[Strategy]:
    """Build strategy instances requested by the CLI."""

    strategies: dict[str, Strategy] = {
        "momentum": MomentumStrategy(
            short_window=args.short_window,
            long_window=args.long_window,
        ),
        "mean-reversion": MeanReversionStrategy(
            window=args.mean_window,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
        ),
        "volatility": VolatilityStrategy(
            window=args.vol_window,
            target_volatility=args.target_volatility,
        ),
    }
    if args.strategy == "all":
        return list(strategies.values())
    return [strategies[args.strategy]]


def write_outputs(
    result: BacktestResult,
    output_dir: Path,
    risk_free_rate: float,
) -> pd.Series:
    """Write result CSVs, metrics, and single-strategy plots."""

    prefix = f"{result.ticker.lower()}_{result.strategy_name}"
    result.data.to_csv(output_dir / f"{prefix}_portfolio.csv")
    result.trades.to_csv(output_dir / f"{prefix}_trades.csv")

    summary = summarize_performance(result, risk_free_rate=risk_free_rate)
    summary.to_csv(output_dir / f"{prefix}_metrics.csv", header=["value"])
    plot_equity_curve(result, output_dir / f"{prefix}_equity.png")
    plot_drawdown(result, output_dir / f"{prefix}_drawdown.png")
    return summary


def run(args: argparse.Namespace) -> pd.DataFrame:
    """Run requested backtests and persist outputs."""

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(args)
    backtester = Backtester(
        BacktestConfig(
            initial_capital=args.initial_capital,
            transaction_cost_bps=args.transaction_cost_bps,
        )
    )

    results = [
        backtester.run(data=data, strategy=strategy, ticker=args.ticker.upper())
        for strategy in build_strategies(args)
    ]
    summaries = [write_outputs(result, output_dir, args.risk_free_rate) for result in results]

    if len(results) > 1:
        plot_strategy_comparison(results, output_dir / f"{args.ticker.lower()}_strategy_comparison.png")

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(output_dir / f"{args.ticker.lower()}_summary.csv", index=False)
    return summary_frame


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    summary = run(args)
    display_columns = [
        "ticker",
        "strategy",
        "final_value",
        "total_return",
        "cagr",
        "sharpe_ratio",
        "max_drawdown",
        "alpha",
        "beta",
        "volatility",
        "win_rate",
        "trades",
    ]
    print(summary[display_columns].to_string(index=False))


if __name__ == "__main__":
    main()
