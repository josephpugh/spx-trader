# Paper Trading Instructions

This system generates daily 1-DTE credit spread recommendations on SPY, driven by a machine-learning model trained on SPX price history and cross-asset signals.

## Setup

1. Open a paper trading account at **Tastytrade** or **thinkorswim (Schwab)** — both support simulated options trading with real market prices.
2. Request **Level 2 options approval** on the paper account (required for credit spreads on most platforms).
3. Fund the paper account with **$1,000** to match the backtest baseline.

---

## Daily Routine

Run this once per day, **after market close and before 3:30pm ET the same session** (i.e. while the market is still open for that day's entry):

```bash
cd /Users/joepugh/workspace/joe-agent
source .venv/bin/activate
python update.py    # fetch latest prices, retrain model (~30–60s)
python trade.py     # get recommendation
```

The output has three sections:

- **Market Context** — SPX/SPY close, VIX, yields, oil. Sanity check before acting.
- **Open Positions** — what to do with any existing trades (hold / take profit / stop loss).
- **New Trade** — whether to enter a new spread today, and exactly how.

---

## Placing a Trade

When a trade is recommended the output shows an **ORDER TO PLACE** block:

```
  ORDER TO PLACE
  ──────────────────────────────────────────────────
  Bull Put Spread · SPY · Expiry 2026-05-11

    SELL  2× SPY  $734P  exp 2026-05-11
    BUY   2× SPY  $731P  exp 2026-05-11

    Order type : Net Credit Limit
    Limit price: $0.43/sh  (live mid)
    Quantity   : 2 contracts
```

**In your paper trading platform:**

1. Open the SPY options chain for the expiry date shown.
2. Select the two strikes as a **vertical spread** (bull put or bear call depending on signal).
3. Set the order as **"Sell to Open" / Net Credit Limit** at the limit price shown.
4. Submit **2 contracts**.

**Timing:**

- Enter **between 3:30–3:50pm ET today** (the recommendation is for a same-day entry before close).
- Use a **limit order only** — never market orders on spreads; the bid/ask can be wide.
- **Cancel if unfilled by 3:55pm ET** and skip the trade for the day.

After placing: **tell Claude Code** you placed it, with the actual credit received, and the position will be recorded in `open_positions.md`.

---

## Managing Open Positions

The **EXITS** block in the output tells you exactly what to close at:

```
  EXITS  (check 2026-05-11 at 3:45pm ET)
  ──────────────────────────────────────────────────
  Take profit  →  buy back spread for $0.21/sh debit
                  (+$43 locked in · 50% of max gain)
  Stop loss    →  buy back spread if it costs $1.29/sh
                  (-$172 max · 2× credit rule)
  Let expire   →  if SPY > $734 at close, expires worthless.
                  Full $86 profit, no action needed.
```

You can set these as **working orders** immediately after entry:

- **GTC buy-to-close limit at $0.21/sh** — takes profit automatically at 50%.
- **Watch** for the spread to widen to $1.29/sh and close manually if hit.
- **Do nothing** if the spread expires OTM — full credit is yours.

Check positions the **next day at 3:45pm ET**, 15 minutes before close.

After closing (or expiry): **tell Claude Code** the P&L and it will update `open_positions.md`.

---

## Reporting Back

After placing a trade:
> "I placed the bull put spread — got $0.41/sh credit"

After a position closes:
> "The $734/$731P expired worthless — full profit"
> "I closed the spread early, P&L was +$38"
> "Hit the stop, closed for -$160"

Claude Code will update `open_positions.md` accordingly.

---

## Strategy Parameters

| Parameter | Value |
|---|---|
| Instrument | SPY (1-DTE options) |
| Structure | Bull Put Spread (UP signal) / Bear Call Spread (DOWN signal) |
| Short strike | 0.5% OTM from current SPY price |
| Spread width | $3.00 |
| Contracts | 2 per trade |
| Max open positions | 2 |
| Min signal | \|predicted return\| ≥ 0.15% |
| VIX ceiling | ≤ 35 |
| Min credit | $0.40/sh |
| Take profit | 50% of max gain |
| Stop loss | 2× credit received |
| Trend filter | Only bull puts when SPX > 20-day SMA; only bear calls when below |

---

## What to Expect

- Most days will show **PASS** — the signal is too weak or VIX too high. This is normal and correct.
- Expect roughly **1–3 trades per week** during normal market conditions.
- The model has ~52–57% directional accuracy. The edge comes from collecting premium at 0.5% OTM with theta decay as a tailwind, not from precise directional prediction.
- **Credits shown are theoretical** (Black-Scholes / live mid). Real fills on paper accounts may differ slightly from live market mid-prices, especially near open and close.
- The backtest showed **83–88% win rate** over 2–3 years, but that reflects favourable market conditions (2023–2026 bull market). Treat the first 20 trades as calibration, not proof.

---

## Files

| File | Purpose |
|---|---|
| `open_positions.md` | Live tracker of active and closed paper trades |
| `trade.py` | Run this daily — full dashboard |
| `update.py` | Fetches latest data and retrains model |
| `predict.py` | Lightweight prediction only (no strategy output) |
| `backtest.py` | Historical simulation (not part of daily workflow) |
