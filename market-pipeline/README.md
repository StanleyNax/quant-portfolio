# MarketPipeline

Fetches daily market data for any ticker from Yahoo Finance (via the free, no-key
`yfinance` library), caches it in a local SQLite database, and computes rolling
statistics — moving average, annualised volatility, and cumulative return.

**Status: in progress (MVP).** Fetching, SQLite caching, the offline fallback, and
the rolling-stats CLI work today. Roadmap below.

## Run it

```bash
pip install pandas numpy yfinance
python pipeline.py --symbol AAPL              # Apple, 20-day window
python pipeline.py --symbol MSFT --window 50  # Microsoft, 50-day window
python pipeline.py --symbol SPY --refresh     # force a fresh download
```

Real data needs an internet connection. With no connection (or if yfinance is
unavailable) it falls back to synthetic data and tells you so, so it always runs.

## How it works (know these for interviews)

1. **Cache-first.** SQLite is the source of truth. If a ticker is already stored,
   the tool reads the database and skips the network — so the second run is instant.
2. **Idempotent writes.** `INSERT OR REPLACE` on a `(symbol, day)` primary key means
   running twice never duplicates rows.
3. **Injection-safe SQL.** Every query uses `?` placeholders, never string formatting.
4. **Graceful degradation.** A network/library failure falls back to synthetic data.

## What I'd add next (roadmap)

- Incremental fetch (only download dates newer than the latest cached day).
- Multiple tickers + a correlation matrix across a portfolio.
- A small dashboard (Streamlit or static HTML chart) over the cached data.
- Tests with a mocked download, so the suite runs with no network.
