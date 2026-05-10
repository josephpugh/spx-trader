#!/usr/bin/env python3
"""
Trading dashboard: model prediction + open position review + new trade recommendation.

Usage:
    python trade.py          # default symbol: SPX/SPY
    python trade.py SPX

Run this once per trading day after market close.
After reviewing the recommendation, tell me whether you placed the trade
and I will update open_positions.md accordingly.
"""

import sys

from spx import fetch, features, model, signals, strategy


def run(symbol: str = "SPX") -> None:
    prices = fetch.load_prices(symbol)
    if prices.empty:
        print(f"No data for {symbol}. Run:  python update.py")
        return

    aligned_signals = signals.load_and_align(prices.index)
    df = features.build(prices, aligned_signals)

    try:
        prediction = model.predict(df, symbol)
    except (FileNotFoundError, ValueError) as e:
        print(e)
        return

    print(strategy.run(prediction, df))


if __name__ == "__main__":
    sym = sys.argv[1].upper() if len(sys.argv) > 1 else "SPX"
    run(sym)
