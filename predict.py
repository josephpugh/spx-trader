#!/usr/bin/env python3
"""
Print the next trading day prediction for SPX (or a given symbol).

Usage:
    python predict.py          # default symbol: SPX
    python predict.py SPX
"""

import sys

from spx import fetch, features, model, signals


def run(symbol: str = "SPX") -> None:
    prices = fetch.load_prices(symbol)
    if prices.empty:
        print(f"No data for {symbol}. Run:  python update.py")
        return

    aligned_signals = signals.load_and_align(prices.index)
    df = features.build(prices, aligned_signals)

    try:
        result = model.predict(df, symbol)
    except (FileNotFoundError, ValueError) as e:
        print(e)
        return

    chg = result["predicted_return_pct"]
    sign = "+" if chg >= 0 else ""
    direction = f"{'UP' if chg >= 0 else 'DOWN'}  {'↑' if chg >= 0 else '↓'}"

    sep = "─" * 44
    print()
    print(f"  {symbol}  —  Next Trading Day Prediction")
    print(f"  {sep}")
    print(f"  As of close  :  {result['as_of_date']}")
    print(f"  Next session :  {result['next_trading_day']}")
    print()
    print(f"  Last close       {result['last_close']:>10,.2f}")
    print(f"  Predicted close  {result['predicted_close']:>10,.2f}  ({sign}{chg:.3f}%)")
    print(f"  Direction        {direction}")
    print()
    print("  Note: directional accuracy ~52–55% is typical for this model.")
    print()


if __name__ == "__main__":
    sym = sys.argv[1].upper() if len(sys.argv) > 1 else "SPX"
    run(sym)
