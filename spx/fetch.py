import sqlite3
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "prices.db"

_YAHOO = {"SPX": "^GSPC"}


def _ensure_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_prices (
            symbol TEXT NOT NULL,
            date   TEXT NOT NULL,
            open   REAL NOT NULL,
            high   REAL NOT NULL,
            low    REAL NOT NULL,
            close  REAL NOT NULL,
            volume REAL,
            PRIMARY KEY (symbol, date)
        )
    """)
    conn.commit()


def update_prices(symbol: str, yahoo_ticker: str | None = None) -> int:
    """Download new prices and upsert into local SQLite DB. Returns row count written.

    yahoo_ticker: override the Yahoo Finance symbol (required for signals not in _YAHOO).
    """
    if yahoo_ticker is None:
        if symbol not in _YAHOO:
            raise ValueError(f"Unknown symbol '{symbol}'. Provide yahoo_ticker or add to _YAHOO.")
        yahoo_ticker = _YAHOO[symbol]

    DATA_DIR.mkdir(exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        _ensure_db(conn)
        last = conn.execute(
            "SELECT MAX(date) FROM daily_prices WHERE symbol = ?", (symbol,)
        ).fetchone()[0]

    yf_tk = yf.Ticker(yahoo_ticker)
    raw = yf_tk.history(period="10y") if last is None else yf_tk.history(start=last)

    if raw.empty:
        return 0

    # strftime handles both tz-aware and tz-naive indexes
    raw.index = raw.index.strftime("%Y-%m-%d")
    raw.index.name = "date"
    raw = raw.reset_index()
    raw["symbol"] = symbol
    raw = raw[["symbol", "date", "Open", "High", "Low", "Close", "Volume"]]
    raw.columns = ["symbol", "date", "open", "high", "low", "close", "volume"]

    with sqlite3.connect(DB_PATH) as conn:
        _ensure_db(conn)
        cursor = conn.executemany(
            "INSERT OR REPLACE INTO daily_prices VALUES (?,?,?,?,?,?,?)",
            raw.itertuples(index=False, name=None),
        )
        conn.commit()
    return cursor.rowcount


def load_prices(symbol: str = "SPX") -> pd.DataFrame:
    """Return OHLCV DataFrame indexed by DatetimeIndex (date only, no time)."""
    with sqlite3.connect(DB_PATH) as conn:
        _ensure_db(conn)
        df = pd.read_sql(
            "SELECT date, open, high, low, close, volume "
            "FROM daily_prices WHERE symbol = ? ORDER BY date",
            conn,
            params=(symbol,),
            parse_dates=["date"],
        )
    return df.set_index("date")
