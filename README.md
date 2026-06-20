# Quantitative Trading Backtester

A production-oriented Python project for downloading historical OHLCV data, running reusable trading strategies, simulating a portfolio, calculating performance metrics, and generating plots.

## Features

- Historical OHLCV downloads with `yfinance`
- Momentum, mean reversion, and volatility-target strategies
- Reusable backtesting engine with cash, shares, portfolio value, transaction costs, and daily returns
- Metrics: Sharpe Ratio, Max Drawdown, CAGR, Alpha, Beta, annualized volatility, win rate, total return, and trade count
- Plots: equity curve, drawdown, and multi-strategy comparison
- CLI commands for every strategy
- Deterministic sample-data mode for offline testing and example output generation

## Project Structure

```text
quantitative-trading-backtester/
  src/quantitative_trading_backtester/
    backtester.py
    cli.py
    data.py
    metrics.py
    plots.py
    strategies/
  tests/
  examples/outputs/
  pyproject.toml
  requirements.txt
  README.md
```

## Setup

```bash
cd quantitative-trading-backtester
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## CLI Usage

Run a momentum strategy:

```bash
qt-backtester momentum --ticker SPY --start 2018-01-01
```

Run a mean reversion strategy:

```bash
qt-backtester mean-reversion --ticker MSFT --start 2020-01-01 --mean-window 20 --entry-z -1.2
```

Run a volatility-target strategy:

```bash
qt-backtester volatility --ticker QQQ --start 2019-01-01 --target-volatility 0.16
```

Run every strategy and create a comparison plot:

```bash
qt-backtester all --ticker SPY --start 2018-01-01
```

Generate outputs without network access:

```bash
qt-backtester all --ticker SAMPLE --use-sample-data --output-dir examples/outputs
```

## Outputs

Each run writes:

- `*_portfolio.csv`: daily price, target allocation, cash, shares, position value, portfolio value, returns, and transaction costs
- `*_trades.csv`: executed trades and costs
- `*_metrics.csv`: single-strategy metric summary
- `*_equity.png`: equity curve
- `*_drawdown.png`: drawdown plot
- `*_strategy_comparison.png`: normalized equity comparison when running `all`
- `*_summary.csv`: combined strategy summary

Example output files are generated in `examples/outputs` using deterministic sample data.

## Development

Run tests with:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The core engine is intentionally strategy-agnostic: any class implementing `generate_signals(data: pd.DataFrame) -> pd.Series` can be passed to `Backtester.run`.
