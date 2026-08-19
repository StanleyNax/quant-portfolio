"""
MarketPipeline — fetch, cache, and analyse market data.

What it does
------------
Pulls daily price history for a ticker from Yahoo Finance (via the free, no-key
`yfinance` library), stores it in a local SQLite database so repeat runs don't
re-hit the network, then computes rolling statistics (moving average, annualised
volatility, and cumulative return) and prints a summary.

Why it's built this way (interview talking points)
--------------------------------------------------
1. CACHE-FIRST. The database is the source of truth. We only hit the network for
   tickers we don't already have, so the second run is instant and offline.
2. IDEMPOTENT WRITES. Inserts use `INSERT OR REPLACE` on a (symbol, day) primary
   key, so running twice never creates duplicate rows.
3. GRACEFUL DEGRADATION. If the network or yfinance is unavailable, it falls back
   to synthetic data and says so, so the tool always runs.
4. PARAMETERISED SQL. Every query uses `?` placeholders — never string-formatted
   SQL — so it's injection-safe by construction.

Usage
-----
    python pipeline.py --symbol AAPL            # Apple, default 20-day window
    python pipeline.py --symbol MSFT --window 50
    python pipeline.py --symbol SPY --refresh   # force a re-fetch
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

DB_PATH = "market.db"
TRADING_DAYS = 252


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------
def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            symbol TEXT NOT NULL,
            day    TEXT NOT NULL,
            close  REAL NOT NULL,
            PRIMARY KEY (symbol, day)
        )
        """
    )
    conn.commit()


def cached_rows(conn: sqlite3.Connection, symbol: str) -> int:
    cur = conn.execute("SELECT COUNT(*) FROM prices WHERE symbol = ?", (symbol,))
    return cur.fetchone()[0]


def save_prices(conn: sqlite3.Connection, symbol: str, frame: pd.DataFrame) -> int:
    rows = [(symbol, d.strftime("%Y-%m-%d"), float(c))
            for d, c in zip(frame.index, frame["Close"])]
    conn.executemany(
        "INSERT OR REPLACE INTO prices (symbol, day, close) VALUES (?, ?, ?)",
        rows,
    )
    conn.commit()
    return len(rows)


def load_from_db(conn: sqlite3.Connection, symbol: str) -> pd.Series:
    df = pd.read_sql_query(
        "SELECT day, close FROM prices WHERE symbol = ? ORDER BY day",
        conn, params=(symbol,), parse_dates=["day"],
    )
    return df.set_index("day")["close"].rename("Close")


# ----------------------------------------------------------------------
# Fetch (network, with offline fallback)
# ----------------------------------------------------------------------
def fetch_from_yfinance(symbol: str, period: str = "5y") -> pd.DataFrame:
    """Download daily history as a DataFrame indexed by date with a Close column."""
    import yfinance as yf  # imported lazily so the tool still loads without it

    data = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise ValueError(f"No data returned for {symbol!r}")

    close = data["Close"]
    # yfinance returns multi-index columns even for one ticker; flatten to a Series.
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename("Close").to_frame()


def synthetic_frame(n_days: int = 750, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu, sigma = 0.10 / TRADING_DAYS, 0.22 / np.sqrt(TRADING_DAYS)
    prices = 150.0 * np.exp(np.cumsum(rng.normal(mu, sigma, n_days)))
    idx = pd.bdate_range(date.today() - timedelta(days=int(n_days * 1.5)), periods=n_days)
    return pd.DataFrame({"Close": prices}, index=idx)


def get_prices(conn: sqlite3.Connection, symbol: str, refresh: bool) -> tuple[pd.Series, str]:
    """Return (price series, data source label). Cache-first."""
    if not refresh and cached_rows(conn, symbol) > 0:
        return load_from_db(conn, symbol), "cache"

    try:
        frame = fetch_from_yfinance(symbol)
        source = "network (Yahoo Finance)"
    except Exception as exc:  # network down, bad ticker, yfinance missing, etc.
        print(f"  [!] fetch failed ({exc.__class__.__name__}: {exc}); using synthetic data")
        frame = synthetic_frame()
        source = "synthetic (offline fallback)"

    save_prices(conn, symbol, frame)
    return load_from_db(conn, symbol), source


# ----------------------------------------------------------------------
# Analytics
# ----------------------------------------------------------------------
def rolling_stats(prices: pd.Series, window: int) -> pd.DataFrame:
    returns = prices.pct_change()
    return pd.DataFrame({
        "close": prices,
        f"sma_{window}": prices.rolling(window).mean(),
        f"vol_{window}_ann": returns.rolling(window).std() * np.sqrt(TRADING_DAYS),
        "cum_return": (1 + returns.fillna(0)).cumprod() - 1,
    })


def summarise(symbol: str, prices: pd.Series, window: int, source: str) -> None:
    stats = rolling_stats(prices, window)
    latest = stats.dropna().iloc[-1] if not stats.dropna().empty else stats.iloc[-1]
    print(f"\nMarketPipeline — {symbol.upper()}  ({len(prices)} days, source: {source})")
    print("-" * 52)
    print(f"  Latest close        : {latest['close']:>10.2f}")
    print(f"  {window}-day SMA          : {latest[f'sma_{window}']:>10.2f}")
    print(f"  {window}-day volatility   : {latest[f'vol_{window}_ann']:>10.1%}  (annualised)")
    print(f"  Cumulative return   : {stats['cum_return'].iloc[-1]:>10.1%}")
    print(f"  Trend               : {'above' if latest['close'] > latest[f'sma_{window}'] else 'below'} the {window}-day SMA")
    print()


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Fetch, cache, and analyse market data.")
    p.add_argument("--symbol", default="AAPL", help="Ticker, e.g. AAPL, MSFT, SPY")
    p.add_argument("--window", type=int, default=20, help="Rolling window in days.")
    p.add_argument("--refresh", action="store_true", help="Force a re-fetch from the network.")
    args = p.parse_args()

    with sqlite3.connect(DB_PATH) as conn:
        init_db(conn)
        prices, source = get_prices(conn, args.symbol, args.refresh)
        summarise(args.symbol, prices, args.window, source)


if __name__ == "__main__":
    main()
