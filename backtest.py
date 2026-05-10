#!/usr/bin/env python3
"""
Backtest the 1-DTE SPY credit spread strategy over the last 3 years.

Risk controls (v2)
──────────────────
  1. Hard cap at 2 contracts
  2. Trend filter: only enter in SMA20 direction
  3. Drawdown pause: 15% peak drawdown → 5-day cooldown

Methodology
───────────
  • Model retrained on pre-backtest data only (no lookahead bias).
  • Credits estimated via Black-Scholes (VIX as IV proxy).
  • Positions 1-DTE: entered at Day T close, expire at Day T+1 close.
  • P&L from actual SPY closes vs strikes.
  • Commission: $0.65/contract/side × 2 legs × N contracts.
  • Hard stop: < $250 capital remaining.

Usage:
    python backtest.py
"""

import math
import sys

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor

from spx import fetch, features, signals
from spx.features import FEATURE_COLS

# ── Parameters (kept identical to strategy.py) ───────────────────────────────
SPREAD_WIDTH = 3.0
OTM_PCT      = 0.005
MIN_CREDIT   = 0.40
MIN_SIGNAL   = 0.0015   # |predicted return| threshold
MAX_VIX      = 35.0
BACKTEST_DAYS = 756     # ~3 years of trading days (252 × 3)
STARTING_CAPITAL = 1_000.0
COST_PER_LEG  = 0.65    # $/contract/side (Schwab / TD Ameritrade standard)
STOP_CAPITAL  = 250.0   # bail out if capital falls below this
DTE           = 1       # trading days to expiry
PROFIT_TARGET = 0.50    # close at 50% of max gain
STOP_MULTIPLE = 2.0     # close when loss = 2× credit collected

# ── v2 risk controls ──────────────────────────────────────────────────────────
MAX_CONTRACTS = 2       # hard cap regardless of capital
DD_STOP_PCT   = 0.15    # pause when capital is 15% below rolling peak
DD_COOLDOWN   = 5       # trading-day pause length after drawdown trigger


# ── Math helpers ─────────────────────────────────────────────────────────────

def _ncdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _bs_put(S: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(0.0, K - S)
    try:
        d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)
    except (ValueError, ZeroDivisionError):
        return max(0.0, K - S)


def _bs_call(S: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K)
    try:
        d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    except (ValueError, ZeroDivisionError):
        return max(0.0, S - K)


def _credit(S, sk, lk, r, sigma, is_put: bool, T: float = None) -> float:
    if T is None:
        T = DTE / 252
    fn = _bs_put if is_put else _bs_call
    return max(0.0, fn(S, sk, r, sigma, T) - fn(S, lk, r, sigma, T))


def _expiry_pnl_per_share(pos: dict, spy_final: float) -> float:
    """P&L per share at expiry; positive = profit."""
    credit = pos["credit"]
    sk, lk  = pos["sk"], pos["lk"]
    if pos["is_put"]:  # bull put spread
        intrinsic = max(0.0, sk - spy_final) - max(0.0, lk - spy_final)
    else:              # bear call spread
        intrinsic = max(0.0, spy_final - sk) - max(0.0, spy_final - lk)
    return credit - intrinsic


def _commission(n_contracts: int, close_needed: bool) -> float:
    """Round-trip commission for an N-contract 2-leg spread."""
    per_side = COST_PER_LEG * 2 * n_contracts   # 2 legs
    return per_side * (2 if close_needed else 1)


def _n_contracts(capital: float, credit: float) -> int:
    max_loss_per = (SPREAD_WIDTH - credit) * 100
    n = int((capital * 0.5) / max_loss_per) if max_loss_per > 0 else 0
    return max(1, min(n, MAX_CONTRACTS))   # v2: hard cap at MAX_CONTRACTS


def _sparkline(values: list[float]) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = hi - lo or 1
    blocks = " ▁▂▃▄▅▆▇█"
    return "".join(blocks[min(8, int((v - lo) / span * 8))] for v in values)


# ── Main ──────────────────────────────────────────────────────────────────────

def run() -> None:
    print("\nLoading historical prices and signals...")
    prices_spx = fetch.load_prices("SPX")
    sigs       = signals.load_and_align(prices_spx.index)
    df         = features.build(prices_spx, sigs)

    print("Fetching SPY daily closes from Yahoo Finance...")
    spy_raw = yf.Ticker("SPY").history(period="4y")
    if spy_raw.empty:
        print("ERROR: Could not fetch SPY price history.")
        sys.exit(1)
    spy_raw.index = pd.DatetimeIndex([pd.Timestamp(d.date()) for d in spy_raw.index])
    spy_series = spy_raw["Close"].sort_index()

    # Clean feature matrix (rows with any NaN dropped)
    clean = df[FEATURE_COLS + ["target"]].dropna()
    if len(clean) < BACKTEST_DAYS + 300:
        print("ERROR: Not enough clean data for a 3-month backtest.")
        sys.exit(1)

    # Walk-forward split: model trained on everything BEFORE the backtest window
    bt_df    = clean.iloc[-BACKTEST_DAYS:]
    train_df = clean.iloc[:-BACKTEST_DAYS]
    print(f"Training model on {len(train_df):,} pre-backtest trading days...")
    gbr = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.7, min_samples_leaf=15, random_state=42,
    )
    gbr.fit(train_df[FEATURE_COLS], train_df["target"])

    def spy_at(dt) -> float | None:
        ts = pd.Timestamp(dt.date()) if hasattr(dt, "date") else pd.Timestamp(dt)
        if ts in spy_series.index:
            return float(spy_series[ts])
        prior = spy_series.index[spy_series.index <= ts]
        return float(spy_series[prior[-1]]) if len(prior) else None

    # ── Backtest loop ─────────────────────────────────────────────────────────
    capital    = STARTING_CAPITAL
    peak       = STARTING_CAPITAL
    max_dd     = 0.0
    max_dd_pct = 0.0   # peak-relative drawdown
    trades     = []           # completed trade records
    equity_pts = [capital]    # capital after each trade close
    open_pos   = None
    pass_days     = 0
    trend_skips   = 0         # v2: blocked by trend filter
    cooldown      = 0         # v2: days remaining in drawdown pause
    cooldown_used = 0         # v2: total days spent in cooldown
    dates      = list(bt_df.index)

    start_lbl = str(dates[0].date())
    end_lbl   = str(dates[-1].date())

    hdr = f"{'Entered':<12}  {'Type':<18}  {'Legs':<13}  {'Cr/sh':>6}  {'Qty':>3}  {'Result':<22}  {'P&L':>8}  Capital"
    sep = "─" * len(hdr)
    print(f"\nBacktest  {start_lbl} → {end_lbl}  ({len(dates)} trading days)")
    print(f"Starting capital  $1,000.00  |  {DTE}-DTE spreads  |  commission ${COST_PER_LEG:.2f}/contract/side\n")
    print(f"  {hdr}")
    print(f"  {sep}")

    stopped = False
    for i, dt in enumerate(dates):
        row  = bt_df.loc[dt]
        spy  = spy_at(dt)
        if spy is None:
            pass_days += 1
            continue

        vix   = math.exp(float(row["vix_lvl"])) if not math.isnan(row["vix_lvl"]) else 20.0
        tnx_r = float(row["tnx_lvl"]) / 100     if not math.isnan(row["tnx_lvl"]) else 0.04

        # ── Close expiring position ───────────────────────────────────────────
        if open_pos and open_pos["expiry"] == dt.date():
            pps       = _expiry_pnl_per_share(open_pos, spy)
            n         = open_pos["n"]
            gross     = pps * 100 * n
            # Only charge closing commission if spread expires with intrinsic value
            expired_itm = pps < open_pos["credit"] - 0.01
            comm      = _commission(n, close_needed=expired_itm)
            net       = gross - comm          # open commission already deducted
            capital  += net
            peak      = max(peak, capital)
            dd        = peak - capital
            max_dd    = max(max_dd, dd)
            if peak > 0:
                max_dd_pct = max(max_dd_pct, dd / peak)
            equity_pts.append(capital)

            result_lbl = f"WIN  (SPY ${spy:.2f})" if net >= 0 else f"LOSS (SPY ${spy:.2f})"
            sign       = "+" if net >= 0 else ""
            legs       = f"${open_pos['sk']:.0f}/${open_pos['lk']:.0f}{'P' if open_pos['is_put'] else 'C'}"
            ttype      = "Bull Put" if open_pos["is_put"] else "Bear Call"
            trades.append({
                "entered": open_pos["entry"],
                "expiry":  open_pos["expiry"],
                "type":    ttype,
                "legs":    legs,
                "credit":  open_pos["credit"],
                "n":       n,
                "net":     net,
                "result":  "WIN" if net >= 0 else "LOSS",
                "spy_exp": spy,
            })
            print(f"  {str(open_pos['entry']):<12}  {ttype + ' Spread':<18}  {legs:<13}  "
                  f"{open_pos['credit']:>6.2f}  {n:>3}  {result_lbl:<22}  "
                  f"{sign}{net:>7.0f}   ${capital:,.2f}")
            open_pos = None

        # ── Daily mark-to-market: stop loss / take profit before expiry ───────
        if open_pos and open_pos["expiry"] != dt.date():
            td_left = sum(1 for d in dates[i+1:] if d.date() <= open_pos["expiry"])
            T_rem   = max(td_left, 0.5) / 252
            cur_val = _credit(spy, open_pos["sk"], open_pos["lk"], tnx_r,
                              vix / 100, open_pos["is_put"], T=T_rem)
            cur_pnl    = (open_pos["credit"] - cur_val) * 100 * open_pos["n"]
            max_gain_p = open_pos["credit"] * 100 * open_pos["n"]
            close_reason = None
            if cur_pnl >= PROFIT_TARGET * max_gain_p:
                close_reason = f"PROFIT (d{DTE - td_left + 1})"
            elif cur_pnl <= -STOP_MULTIPLE * max_gain_p:
                close_reason = f"STOP   (d{DTE - td_left + 1})"
            if close_reason:
                n    = open_pos["n"]
                comm = _commission(n, close_needed=True)
                net  = cur_pnl - comm
                capital += net
                peak = max(peak, capital)
                dd   = peak - capital
                max_dd = max(max_dd, dd)
                if peak > 0:
                    max_dd_pct = max(max_dd_pct, dd / peak)
                equity_pts.append(capital)
                legs  = f"${open_pos['sk']:.0f}/${open_pos['lk']:.0f}{'P' if open_pos['is_put'] else 'C'}"
                ttype = "Bull Put" if open_pos["is_put"] else "Bear Call"
                trades.append({
                    "entered": open_pos["entry"], "expiry": open_pos["expiry"],
                    "type": ttype, "legs": legs, "credit": open_pos["credit"],
                    "n": n, "net": net, "result": "WIN" if net >= 0 else "LOSS",
                    "spy_exp": spy,
                })
                sign = "+" if net >= 0 else ""
                print(f"  {str(open_pos['entry']):<12}  {ttype + ' Spread':<18}  {legs:<13}  "
                      f"{open_pos['credit']:>6.2f}  {n:>3}  {close_reason:<22}  "
                      f"{sign}{net:>7.0f}   ${capital:,.2f}")
                open_pos = None

        # ── Stop if broke ─────────────────────────────────────────────────────
        if capital < STOP_CAPITAL:
            print(f"\n  *** STOPPED: capital ${capital:,.2f} < ${STOP_CAPITAL:.0f} "
                  f"floor on {dt.date()} ***")
            stopped = True
            break

        if open_pos:
            # Still holding — can't enter another (max 1 open position)
            continue

        # v2: drawdown pause
        if cooldown > 0:
            cooldown -= 1
            cooldown_used += 1
            continue
        dd_pct = (peak - capital) / peak if peak > 0 else 0.0
        if dd_pct >= DD_STOP_PCT:
            cooldown = DD_COOLDOWN
            cooldown_used += 1
            peak = capital  # reset watermark so cooldown doesn't re-trigger for the same loss
            print(f"  {str(dt.date()):<12}  ⏸ DRAWDOWN  {dd_pct*100:.1f}% — {DD_COOLDOWN}-day pause, new peak ${capital:.0f}")
            continue

        # ── Model prediction ──────────────────────────────────────────────────
        x = row[FEATURE_COLS].values.reshape(1, -1)
        if np.any(np.isnan(x)):
            pass_days += 1
            continue

        pred_ret  = float(gbr.predict(x)[0])
        abs_pred  = abs(pred_ret)
        direction = "up" if pred_ret >= 0 else "down"

        # ── Entry filters ─────────────────────────────────────────────────────
        if abs_pred < MIN_SIGNAL:
            pass_days += 1
            continue
        if vix > MAX_VIX:
            print(f"  {str(dt.date()):<12}  PASS — VIX {vix:.1f} > {MAX_VIX:.0f}")
            pass_days += 1
            continue

        # ── Strike selection ──────────────────────────────────────────────────
        is_put = (direction == "up")
        if is_put:
            ttype = "Bull Put"
            sk = round(spy * (1 - OTM_PCT))
            lk = sk - SPREAD_WIDTH
        else:
            ttype = "Bear Call"
            sk = round(spy * (1 + OTM_PCT))
            lk = sk + SPREAD_WIDTH

        # v2: trend filter — only trade with SMA20 direction
        trend_up = float(row["sma20_r"]) >= 0
        if is_put and not trend_up:
            trend_skips += 1
            print(f"  {str(dt.date()):<12}  TREND  SPX {float(row['sma20_r'])*100:+.1f}% vs SMA20 — bull put blocked")
            continue
        if not is_put and trend_up:
            trend_skips += 1
            print(f"  {str(dt.date()):<12}  TREND  SPX {float(row['sma20_r'])*100:+.1f}% vs SMA20 — bear call blocked")
            continue

        cred = _credit(spy, sk, lk, tnx_r, vix / 100, is_put)
        if cred < MIN_CREDIT:
            pass_days += 1
            continue

        # ── Expiry = DTE trading days out ─────────────────────────────────────
        if i + DTE >= len(dates):
            pass_days += 1
            continue
        expiry = dates[i + DTE].date()

        # ── Position sizing and open commission ───────────────────────────────
        n         = _n_contracts(capital, cred)
        open_comm = _commission(n, close_needed=False)   # just the open leg
        if capital - open_comm < STOP_CAPITAL:
            pass_days += 1
            continue

        capital -= open_comm
        open_pos = {
            "entry":  dt.date(),
            "expiry": expiry,
            "is_put": is_put,
            "sk":     sk,
            "lk":     lk,
            "n":      n,
            "credit": cred,
        }

    # Close any position still open at loop end (use last SPY price available)
    if open_pos and not stopped:
        last_spy = spy_at(dates[-1])
        if last_spy:
            pps  = _expiry_pnl_per_share(open_pos, last_spy)
            n    = open_pos["n"]
            net  = pps * 100 * n - _commission(n, close_needed=True)
            capital += net
            equity_pts.append(capital)
            legs = f"${open_pos['sk']:.0f}/${open_pos['lk']:.0f}{'P' if open_pos['is_put'] else 'C'}"
            ttype = "Bull Put" if open_pos["is_put"] else "Bear Call"
            trades.append({**open_pos, "type": ttype, "legs": legs,
                           "net": net, "result": "WIN" if net >= 0 else "LOSS",
                           "spy_exp": last_spy})
            sign = "+" if net >= 0 else ""
            print(f"  {str(open_pos['entry']):<12}  {ttype + ' Spread (final)':<18}  "
                  f"{legs:<13}  {open_pos['credit']:>6.2f}  {n:>3}  "
                  f"{'CLOSED @ end':<22}  {sign}{net:>7.0f}   ${capital:,.2f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    wins   = [t for t in trades if t["result"] == "WIN"]
    losses = [t for t in trades if t["result"] == "LOSS"]
    total_ret  = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    total_prof = sum(t["net"] for t in wins)   if wins   else 0.0
    total_loss_amt = abs(sum(t["net"] for t in losses)) if losses else 0.0
    pf = total_prof / total_loss_amt if total_loss_amt > 0 else float("inf")

    W = 60
    print(f"\n  {'═'*W}")
    print(f"  {'BACKTEST RESULTS':^{W}}")
    print(f"  {'═'*W}")
    print(f"  Period          :  {start_lbl}  →  {end_lbl}")
    print(f"  Trading days    :  {len(dates)}  ({pass_days} passed/skipped)")
    print(f"  Starting capital:  ${STARTING_CAPITAL:,.2f}")
    print(f"  Ending capital  :  ${capital:,.2f}")
    ret_sign = "+" if total_ret >= 0 else ""
    print(f"  Total return    :  {ret_sign}{total_ret:.1f}%")
    print(f"  Max drawdown    :  -${max_dd:,.2f}  (-{max_dd_pct*100:.1f}% from peak)")
    print()
    print(f"  Total trades    :  {len(trades)}")
    print(f"  Trend filtered  :  {trend_skips}")
    print(f"  Cooldown days   :  {cooldown_used}")
    if trades:
        print(f"  Win rate        :  {len(wins)}/{len(trades)}  ({len(wins)/len(trades)*100:.1f}%)")
        if wins:
            avg_w = np.mean([t["net"] for t in wins])
            max_w = max(t["net"] for t in wins)
            print(f"  Avg / max win   :  +${avg_w:.0f}  /  +${max_w:.0f}")
        if losses:
            avg_l = abs(np.mean([t["net"] for t in losses]))
            max_l = abs(min(t["net"] for t in losses))
            print(f"  Avg / max loss  :  -${avg_l:.0f}  /  -${max_l:.0f}")
        print(f"  Profit factor   :  {pf:.2f}" if pf != float("inf") else f"  Profit factor   :  ∞  (no losses)")
    print()
    spark = _sparkline(equity_pts)
    print(f"  Equity curve    :  {spark}")
    print(f"  ${STARTING_CAPITAL:.0f} {'':>{len(spark)-4}} ${capital:.0f}")
    print(f"  {'═'*W}")
    print()
    print("  Methodology notes:")
    print("  • Credits estimated with Black-Scholes (VIX as IV); real fills may differ.")
    print("  • 1-DTE only; positions held to expiry — no intraday stop management.")
    print("  • Model trained on pre-backtest data only (valid walk-forward split).")
    print("  • This is a simulation. Past backtest results ≠ future live performance.")
    print()


if __name__ == "__main__":
    run()
