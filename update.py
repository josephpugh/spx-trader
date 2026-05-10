#!/usr/bin/env python3
"""
Fetch the latest SPX prices + all companion signals, evaluate, and retrain.

Usage:
    python update.py          # default symbol: SPX
    python update.py SPX
"""

import sys

from spx import fetch, features, model, signals


def run(symbol: str = "SPX") -> None:
    print(f"\n[1/5] Fetching {symbol} prices from Yahoo Finance...")
    try:
        n = fetch.update_prices(symbol)
    except Exception as e:
        print(f"      ERROR: {e}")
        sys.exit(1)
    print(f"      {n} row(s) upserted into data/prices.db")

    print("[2/5] Fetching companion signals (VIX, rates, commodities, FX, intl)...")
    results = signals.update_all()
    for sym, n in results.items():
        status = f"{n} rows" if n >= 0 else "FAILED"
        print(f"      {sym:<6} {status}")

    print("[3/5] Loading price history and computing features...")
    prices = fetch.load_prices(symbol)
    aligned_signals = signals.load_and_align(prices.index)
    df = features.build(prices, aligned_signals)
    usable = df[features.FEATURE_COLS + ["target"]].dropna().shape[0]
    print(f"      {len(prices)} trading days  |  {usable} usable rows after warmup")

    print("[4/5] Evaluating model (time-ordered train/test split)...")
    metrics = model.evaluate(df)
    print(f"      Train: {metrics['n_train']} days  |  Test: {metrics['n_test']} days")
    print(f"      Test period : {metrics['test_start']} → {metrics['test_end']}")
    print(f"      MAE         : {metrics['mae_pct']:.3f}%  "
          f"(zero-change baseline: {metrics['baseline_mae_pct']:.3f}%)")
    print(f"      Direction   : {metrics['direction_accuracy_pct']:.1f}%  "
          f"(random baseline: 50.0%)")
    print(f"      Top features:")
    for feat, imp in metrics["top_features"]:
        bar = "█" * int(imp * 200)
        print(f"        {feat:<22} {imp:.4f}  {bar}")

    print("[5/5] Training final model on all data...")
    model.train(df, symbol)
    print(f"      Saved → data/{symbol}_model.pkl\n")


if __name__ == "__main__":
    sym = sys.argv[1].upper() if len(sys.argv) > 1 else "SPX"
    run(sym)
