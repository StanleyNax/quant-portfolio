# quant-portfolio

Two small quantitative-finance tools I'm building in Python as an economics
student learning to code. Both run standalone; both are works in progress.

- **[backtester](./backtester)** — QuantBacktest: a strategy backtesting engine
  that evaluates moving-average-crossover rules against a buy-and-hold benchmark
  (Sharpe, max drawdown, CAGR, win rate), with no-lookahead execution.
- **[market-pipeline](./market-pipeline)** — MarketPipeline: fetches daily price
  data from Yahoo Finance, caches it in SQLite, and computes rolling volatility
  and returns.

Each folder has its own README explaining how it works and what's next.

## Quick start

```bash
cd backtester && pip install -r requirements.txt && python backtest.py
cd ../market-pipeline && pip install -r requirements.txt && python pipeline.py --symbol AAPL
```
