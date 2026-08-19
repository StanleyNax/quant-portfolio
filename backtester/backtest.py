"""
QuantBacktest — a minimal, honest strategy backtesting engine.

What it does
------------
Given a price series, it simulates a simple trading strategy (moving-average
crossover), then reports how that strategy would have performed versus simply
buying and holding: total return, CAGR, annualised Sharpe ratio, maximum
drawdown, number of trades, and win rate.

Design choices worth knowing (these are your interview talking points)
----------------------------------------------------------------------
1. NO LOOKAHEAD BIAS. We decide a signal from data up to and including day t,
   but only act on it at day t+1 (`position = signal.shift(1)`). If you trade
   on the same bar you computed the signal from, your backtest "sees the
   future" and every result is a lie. This shift is the single most important
   line in the file.
2. VECTORISED P&L. Daily strategy return = position(t) * asset_return(t),
   computed across the whole series with pandas — no Python loop — so a
   parameter sweep over many fast/slow combinations is fast.
3. RUNS OFFLINE. With no data file it generates synthetic geometric-Brownian-
   motion prices so the project runs anywhere. Point it at a real CSV
   (Date,Close) to backtest real data.

This is an MVP and deliberately simple. Known limitations are listed in the
README under "What I'd add next" — read them, because you'll be asked.

Usage
-----
    python backtest.py                        # synthetic data, default params
    python backtest.py --csv AAPL.csv         # real data (needs Date,Close)
    python backtest.py --fast 20 --slow 100   # tune the strategy
    python backtest.py --plot equity.png      # save an equity-curve chart
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252  # convention for annualising daily stats


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_prices(csv_path: str | None, n_days: int = 1000, seed: int = 42) -> pd.Series:
    """Return a Close-price series indexed by date.

    If `csv_path` is given, read it (expects columns Date, Close). Otherwise
    generate synthetic geometric-Brownian-motion prices so the demo runs with
    no external dependencies.
    """
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date")
        prices = df.set_index("Date")["Close"].astype(float)
        prices.name = "Close"
        return prices

    rng = np.random.default_rng(seed)
    mu, sigma = 0.08 / TRADING_DAYS, 0.20 / np.sqrt(TRADING_DAYS)  # ~8% drift, 20% vol
    daily_returns = rng.normal(mu, sigma, n_days)
    prices = 100.0 * np.exp(np.cumsum(daily_returns))
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    return pd.Series(prices, index=dates, name="Close")


# ----------------------------------------------------------------------
# Strategy
# ----------------------------------------------------------------------
def moving_average_crossover(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    """Long-only MA crossover signal (1 = hold the asset, 0 = in cash).

    Signal is 1 when the fast SMA is above the slow SMA. It is computed from
    data through day t; acting on it happens later, in `run_backtest`.
    """
    if fast >= slow:
        raise ValueError(f"fast ({fast}) must be < slow ({slow})")
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(int)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    win_rate: float

    def as_row(self, label: str) -> str:
        return (
            f"{label:<14}"
            f"{self.total_return:>12.1%}"
            f"{self.cagr:>10.1%}"
            f"{self.sharpe:>10.2f}"
            f"{self.max_drawdown:>12.1%}"
            f"{self.n_trades:>9d}"
            f"{self.win_rate:>10.1%}"
        )


def _max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough drop of the equity curve (a negative number)."""
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    return float(drawdown.min())


def _sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio of a daily return series (risk-free = 0)."""
    std = returns.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS))


def _trade_stats(position: pd.Series, asset_returns: pd.Series) -> tuple[int, float]:
    """Count completed trades and the fraction that were profitable.

    A trade is a stretch where position == 1. We sum the strategy returns over
    each such stretch and call it a win if that sum is positive.
    """
    pos = position.fillna(0).to_numpy()
    rets = (position * asset_returns).fillna(0).to_numpy()

    trades: list[float] = []
    current = 0.0
    in_trade = False
    for holding, r in zip(pos, rets):
        if holding == 1:
            current += r
            in_trade = True
        elif in_trade:  # just closed a position
            trades.append(current)
            current = 0.0
            in_trade = False
    if in_trade:  # trade still open at the end of the series
        trades.append(current)
    if not trades:
        return 0, 0.0
    wins = sum(1 for t in trades if t > 0)
    return len(trades), wins / len(trades)


def evaluate(strategy_returns: pd.Series, position: pd.Series,
             asset_returns: pd.Series) -> Metrics:
    equity = (1 + strategy_returns.fillna(0)).cumprod()
    n = len(strategy_returns.dropna())
    total = float(equity.iloc[-1] - 1)
    cagr = float(equity.iloc[-1] ** (TRADING_DAYS / max(n, 1)) - 1) if n else 0.0
    n_trades, win_rate = _trade_stats(position, asset_returns)
    return Metrics(total, cagr, _sharpe(strategy_returns), _max_drawdown(equity),
                   n_trades, win_rate)


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------
def run_backtest(prices: pd.Series, fast: int, slow: int):
    """Run the strategy and return (strategy_metrics, benchmark_metrics, equity_df)."""
    asset_returns = prices.pct_change()

    signal = moving_average_crossover(prices, fast, slow)
    # THE KEY LINE: act on yesterday's signal today. No lookahead.
    position = signal.shift(1)

    strategy_returns = position * asset_returns

    strat = evaluate(strategy_returns, position, asset_returns)
    # Benchmark = always invested (buy & hold).
    benchmark = evaluate(asset_returns, pd.Series(1, index=prices.index), asset_returns)

    equity = pd.DataFrame({
        "strategy": (1 + strategy_returns.fillna(0)).cumprod(),
        "buy_hold": (1 + asset_returns.fillna(0)).cumprod(),
    })
    return strat, benchmark, equity


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Minimal strategy backtester.")
    p.add_argument("--csv", help="CSV with Date,Close columns. Omit for synthetic data.")
    p.add_argument("--fast", type=int, default=20, help="Fast SMA window.")
    p.add_argument("--slow", type=int, default=100, help="Slow SMA window.")
    p.add_argument("--plot", help="Path to save an equity-curve PNG (optional).")
    args = p.parse_args()

    prices = load_prices(args.csv)
    strat, bench, equity = run_backtest(prices, args.fast, args.slow)

    print(f"\nQuantBacktest — MA crossover ({args.fast}/{args.slow}) on "
          f"{len(prices)} days of {'real' if args.csv else 'synthetic'} data\n")
    header = (f"{'':<14}{'TotalRet':>12}{'CAGR':>10}{'Sharpe':>10}"
              f"{'MaxDD':>12}{'Trades':>9}{'WinRate':>10}")
    print(header)
    print("-" * len(header))
    print(strat.as_row("Strategy"))
    print(bench.as_row("Buy & Hold"))
    print()

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ax = equity.plot(figsize=(10, 5), title=f"Equity curve — MA {args.fast}/{args.slow}")
            ax.set_ylabel("Growth of $1")
            ax.set_xlabel("Date")
            plt.tight_layout()
            plt.savefig(args.plot, dpi=120)
            print(f"Saved chart to {args.plot}")
        except ImportError:
            print("matplotlib not installed — run: pip install matplotlib")


if __name__ == "__main__":
    main()
