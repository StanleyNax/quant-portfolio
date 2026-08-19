# QuantBacktest

A minimal, honest strategy backtesting engine in Python. Give it a price series
and a moving-average-crossover rule; it reports how the strategy would have done
versus simply buying and holding — total return, CAGR, annualised Sharpe, max
drawdown, trade count, and win rate.

**Status: in progress (MVP).** The engine, the crossover strategy, metrics, and a
CLI work today. The roadmap below is what I'm building next.

## Run it

```bash
pip install pandas numpy matplotlib
python backtest.py                        # synthetic data, default 20/100
python backtest.py --fast 10 --slow 50    # tune the windows
python backtest.py --csv AAPL.csv         # real data (columns: Date,Close)
python backtest.py --plot equity.png      # save an equity-curve chart
```

With no CSV it generates synthetic geometric-Brownian-motion prices, so it runs
anywhere with no API keys or downloads.

## How it works (and how to talk about it)

You will be asked to explain this. Know these four things cold:

1. **No lookahead bias.** The signal is computed from data through day *t*, but
   the position is `signal.shift(1)` — you only act on day *t+1*. Trading on the
   same bar you computed the signal from lets the backtest "see the future" and
   makes every number meaningless. This one line is the heart of a correct
   backtest.
2. **Vectorised P&L.** Daily strategy return = `position * asset_return`, computed
   across the whole series with pandas — no Python loop — so sweeping many
   fast/slow parameter pairs is fast.
3. **Max drawdown** = the largest peak-to-trough drop of the equity curve,
   `(equity / equity.cummax() - 1).min()`.
4. **Sharpe** = `mean(daily returns) / std(daily returns) * sqrt(252)`, with the
   zero-volatility case guarded so it never divides by zero.

## An honest result worth understanding

On synthetic random-walk data the crossover strategy **underperforms** buy-and-hold.
That's the correct outcome, not a bug: a random walk has no persistent trend for a
trend-following rule to capture, and switching in and out creates whipsaw losses. A
backtest that "beat the market" on random data would mean the engine was cheating.

## What I'd add next (roadmap — expect questions)

- Transaction costs & slippage (per-trade cost in basis points).
- More strategies (mean-reversion / momentum) behind a common interface.
- A parameter sweep with a Sharpe heatmap, plus out-of-sample testing.
- Unit tests for the metrics (known curve -> known drawdown/Sharpe).
