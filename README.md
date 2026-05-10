# spx-trader

A machine-learning system that tracks daily prices for the S&P 500 and ten cross-asset signals, trains a gradient boosting model to predict next-day direction, and runs a rules-based 1-DTE SPY credit spread strategy on top of that prediction.

## What it does

1. **Fetches** daily OHLCV data for SPX + 10 companion signals (VIX, 10yr/3m yields, gold, oil, DXY, Nikkei, FTSE, Russell 2000, NASDAQ) from Yahoo Finance into a local SQLite database.
2. **Trains** a `GradientBoostingRegressor` on 46 features (price/technical + cross-asset) to predict the next trading day's percent return.
3. **Recommends** a 1-DTE SPY credit spread trade (bull put or bear call) with exact strikes, limit price, and entry/exit instructions.
4. **Tracks** open and closed paper trades in `open_positions.md`.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fetch latest prices, retrain model
python update.py

# Print tomorrow's prediction
python predict.py

# Full trading dashboard: open positions + new trade recommendation
python trade.py
```

## Daily workflow (paper trading)

Run once per day around **3:30–3:50pm ET** while the market is open:

```bash
python update.py && python trade.py
```

The output tells you what to do with any open positions and whether to place a new trade today. See [PAPER_TRADING.md](PAPER_TRADING.md) for the full step-by-step guide.

## Strategy

| Parameter | Value |
|---|---|
| Instrument | SPY 1-DTE options |
| Structure | Bull Put Spread (bullish signal) / Bear Call Spread (bearish signal) |
| Short strike | 0.5% OTM |
| Spread width | $3.00 |
| Contracts | 2 per trade |
| Min signal | \|predicted return\| ≥ 0.15% |
| VIX ceiling | ≤ 35 |
| Trend filter | Only bull puts above SMA20 / only bear calls below SMA20 |
| Take profit | 50% of max gain |
| Stop loss | 2× credit received |

## Backtest results (3 years, May 2023 – May 2026)

| Metric | Value |
|---|---|
| Starting capital | $1,000 |
| Ending capital | $7,451 |
| Total return | +645% |
| Max drawdown | -14.3% from peak |
| Win rate | 83.9% (104/124 trades) |
| Profit factor | 2.01 |
| Buy & hold SPY | +86% over same period |

> **Disclaimer:** Backtest results use theoretical Black-Scholes credits and do not account for real bid/ask spreads or slippage. Past simulation results do not predict future live performance. This is not financial advice.

## Architecture

```
spx/
├── fetch.py      # yfinance → SQLite (data/prices.db)
├── signals.py    # 10 cross-asset signals: update + align to SPX calendar
├── features.py   # 46 features + target column
└── model.py      # GradientBoostingRegressor: train / evaluate / predict

update.py         # Daily: fetch → evaluate → retrain
predict.py        # Print next-day prediction
trade.py          # Full dashboard: positions + recommendation
backtest.py       # 3-year walk-forward backtest with P&L log
open_positions.md # Paper trade tracker (active + closed)
```

## Model

- **Algorithm**: `sklearn.GradientBoostingRegressor` (200 trees, depth 3, lr=0.05)
- **Target**: next-day return = `(close[t+1] − close[t]) / close[t]`
- **Features**: 27 price/technical (SMA ratios, RSI-14, MACD, Bollinger Bands, volatility, calendar) + 19 cross-asset (VIX regime, yield curve, gold/oil/DXY momentum, international overnight returns)
- **Evaluation**: time-ordered train/test split, last 252 days held out — typical directional accuracy 54–57%

## Requirements

- Python 3.11+
- See `requirements.txt` (`yfinance`, `pandas`, `numpy`, `scikit-learn`, `joblib`)
