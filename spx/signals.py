"""
Companion signal fetching and alignment for cross-asset features.

All signals are stored in the same daily_prices SQLite table as SPX.
They are aligned to the SPX trading calendar (forward-filled for holidays).
"""

import pandas as pd

from .fetch import load_prices, update_prices

# Yahoo Finance tickers for each signal
SIGNAL_TICKERS: dict[str, str] = {
    "VIX":  "^VIX",       # CBOE Volatility Index
    "TNX":  "^TNX",       # 10-year Treasury yield
    "IRX":  "^IRX",       # 13-week T-bill yield (for yield curve)
    "GOLD": "GC=F",       # Gold front-month futures
    "OIL":  "CL=F",       # WTI crude oil front-month futures
    "DXY":  "DX-Y.NYB",   # US Dollar Index
    "NKY":  "^N225",      # Nikkei 225 (overnight signal for US)
    "FTSE": "^FTSE",      # FTSE 100 (AM signal for US)
    "RUT":  "^RUT",       # Russell 2000 (small-cap breadth)
    "NDX":  "^NDX",       # NASDAQ-100 (tech leadership)
}


def update_all() -> dict[str, int]:
    """Fetch all companion signals and upsert into DB. Returns {symbol: rows_upserted}."""
    results = {}
    for sym, ticker in SIGNAL_TICKERS.items():
        try:
            n = update_prices(sym, yahoo_ticker=ticker)
            results[sym] = n
        except Exception as e:
            print(f"      WARNING: {sym} ({ticker}) — {e}")
            results[sym] = -1
    return results


def load_and_align(spx_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Load all signals and align to the SPX trading calendar.

    Days when a signal market is closed (foreign holidays, commodity halts)
    are forward-filled from the prior trading day (up to 5 sessions).
    Any gaps longer than 5 days are left as NaN and will be dropped during
    model training via dropna(). For prediction, the caller fills remaining
    NaN with historical medians.
    """
    frames: dict[str, pd.Series] = {}
    for sym in SIGNAL_TICKERS:
        try:
            df = load_prices(sym)
            if not df.empty:
                frames[sym] = df["close"].rename(sym)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(index=spx_index)

    combined = pd.concat(frames.values(), axis=1)
    return combined.reindex(spx_index).ffill(limit=5)
