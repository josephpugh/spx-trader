# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

Tracks daily OHLCV prices for major US market indexes (currently S&P 500 / SPX) plus 10 companion cross-asset signals in a local SQLite database, then trains a Gradient Boosting Regressor on 46 combined features to predict the next trading day's percent return.

## Commands

```bash
# First-time setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fetch latest prices + all signals, evaluate, retrain model (~30–60s)
python update.py

# Print tomorrow's prediction (requires update.py to have been run first)
python predict.py
```

Both scripts accept an optional symbol argument (e.g., `python update.py SPX`), defaulting to SPX.

## Architecture

```
spx/
├── fetch.py      # yfinance → SQLite (data/prices.db); update_prices() / load_prices()
├── signals.py    # Defines SIGNAL_TICKERS; update_all() / load_and_align(spx_index)
├── features.py   # OHLCV + signals → 46 features + target; build(prices, signals)
└── model.py      # GBR train/eval/predict; evaluate() / train() / predict()

update.py         # entry point: fetch SPX → fetch signals → evaluate → train
predict.py        # entry point: load prices + signals → predict → print

data/             # gitignored at runtime
├── prices.db     # SQLite: daily_prices(symbol, date, open, high, low, close, volume)
│                 #   holds SPX + all 10 signal tickers in the same table
└── SPX_model.pkl # joblib-serialized GradientBoostingRegressor (46 features)
```

## Data flow

```
Yahoo Finance
  ├─ SPX  → fetch.update_prices("SPX")            ─┐
  └─ VIX/TNX/IRX/GOLD/OIL/DXY/NKY/FTSE/RUT/NDX   ─┘→ data/prices.db
                                                         │
                                        fetch.load_prices()
                                        signals.load_and_align()
                                                         │
                                        features.build(prices, signals)
                                                         │
                                  ┌──────────────────────┤
                            evaluate()              train()
                            (metrics)          data/SPX_model.pkl
                                                         │
                                                   predict()
```

## Model details

- **Algorithm**: `sklearn.GradientBoostingRegressor` (200 trees, depth 3, lr=0.05, subsample=0.7, min\_samples\_leaf=15)
- **Target**: next day's return = `(close[t+1] − close[t]) / close[t]`
- **Features** (46 total):
  - *Price/technical (27)*: lookback returns 1–20d, SMA ratios 5–200d, rolling volatility, RSI-14, MACD (3 components), Bollinger Bands (2), intraday structure (4), volume ratio, day-of-week, month
  - *Cross-asset signals (19)*: VIX level + changes + regime (5), 10yr/3month yields + curve + spread change (4), gold 1d/5d return (2), oil 1d/5d return (2), DXY 1d/5d return (2), Nikkei overnight 1d (1), FTSE AM 1d (1), Russell/SPX breadth (1), NASDAQ/SPX tech leadership (1)
- **Evaluation**: time-ordered train/test split (last 252 days held out). Typical results: direction accuracy ~54–57%, MAE ~0.60–0.65% (zero-change baseline ~0.59%)
- **No feature scaling**: tree-based model uses raw values directly

## Signal alignment

`signals.load_and_align(spx_index)` reindexes all signals to the SPX trading calendar and forward-fills up to 5 sessions for holidays/gaps (foreign markets trade on different calendars). Gaps longer than 5 sessions become NaN; those rows are dropped by `dropna()` during training. For prediction on the latest row, any remaining NaN is filled with the historical column median.

## Key constraints

- `FEATURE_COLS` in `spx/features.py` is order-sensitive — the serialized model encodes column positions. Adding, removing, or reordering features requires deleting `data/*.pkl` and rerunning `update.py`.
- The first ~200 rows of price history have NaN due to the SMA-200 warmup; `dropna()` removes them leaving ~2300 of 2515 total rows usable on a 10-year SPX history.
- `predict.py` uses `pd.offsets.BDay(1)` for the next business day but does not account for market holidays.

## Options trading layer

### Daily workflow

```bash
python trade.py   # prediction + open position review + new trade recommendation
```

After reviewing the output:
1. If a trade is recommended and you place it → tell Claude Code and it will call `strategy.add_position(...)` to record it in `open_positions.md`
2. If a recommended trade is **not** placed → nothing to update
3. If an existing position should be closed → tell Claude Code with the P&L and it will call `strategy.close_position(pos_id, closed_date, pnl_str, note)`

### Strategy parameters (`spx/strategy.py`)

- **Instrument**: SPY (not SPX futures — much more liquid options with $1 strike increments)
- **Structure**: 1–2 DTE credit spreads — bull put spread (UP signal) / bear call spread (DOWN signal)
- **Short strike**: 0.5% OTM from current SPY price; **spread width**: $3
- **Contracts per trade**: 2; **max open positions**: 2
- **Entry filter**: `|predicted_return| ≥ 0.15%` AND `VIX ≤ 35` AND `credit ≥ $0.40/sh`
- **Stop loss**: close when estimated loss = 2× initial credit collected
- **Profit target**: close at 50% of max gain, or hold to expiry

### Position file

`open_positions.md` — human-readable markdown table tracking active and closed trades.

Key functions in `spx/strategy.py`:
- `strategy.add_position(type, short, long, expiry, contracts, credit)` — record new trade
- `strategy.close_position(id, date, pnl_str, note)` — move to Closed section
- `strategy.load_positions()` — returns list of `Position` dataclass instances

## Adding a new index

1. Add the Yahoo Finance ticker to `_YAHOO` in `spx/fetch.py` (e.g., `"DJIA": "^DJI"`)
2. `python update.py DJIA`
3. `python predict.py DJIA`

The same 10 companion signals are automatically reused (already in the DB).
