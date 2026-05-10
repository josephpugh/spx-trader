"""
Options trading strategy for SPX/SPY based on the directional model.

Structure: 1–2 DTE credit spreads on SPY.
  Model UP   →  Bull Put Spread   (sell put below market, buy lower put)
  Model DOWN →  Bear Call Spread  (sell call above market, buy higher call)

Credit spreads profit when the market moves in our direction OR stays flat,
giving us theta decay as a tailwind in addition to the directional edge.

Conservative parameters
  Short strike : 0.5% OTM from current SPY price
  Spread width : $3.00  →  defined max loss per contract
  Contracts    : 2 per trade, max 4 total across 2 open positions
  Min credit   : $0.40/share  (reject thin setups)
  Signal floor : |predicted_return| ≥ 0.15%
  VIX ceiling  : ≤ 35  (above this, slippage kills the edge)
  Stop loss    : close when estimated loss = 2× initial credit
  Profit target: close at 50% of max gain, or hold to expiry
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

POSITIONS_FILE = Path(__file__).resolve().parent.parent / "open_positions.md"

# Strategy parameters
SPREAD_WIDTH    = 3.0    # dollars
OTM_PCT         = 0.005  # 0.5% OTM for short strike
MIN_CREDIT      = 0.40   # per share
MIN_SIGNAL      = 0.0015 # minimum |predicted return| to trade
MAX_VIX         = 35.0
MAX_POSITIONS   = 2
CONTRACTS       = 2
STOP_MULTIPLE   = 2.0    # stop when loss = STOP_MULTIPLE × credit collected
PROFIT_TARGET   = 0.50   # take profit at 50% of max gain


# ─── Position data model ────────────────────────────────────────────────────

@dataclass
class Position:
    id: str
    opened: date
    type: str           # "Bull Put Spread" | "Bear Call Spread"
    short_strike: float
    long_strike: float
    expiry: date
    contracts: int
    credit: float       # per share; per contract = credit × 100

    @property
    def spread_width(self) -> float:
        return abs(self.short_strike - self.long_strike)

    @property
    def max_gain(self) -> float:
        return round(self.credit * 100 * self.contracts, 2)

    @property
    def max_loss(self) -> float:
        return round((self.spread_width - self.credit) * 100 * self.contracts, 2)

    @property
    def break_even(self) -> float:
        if self.type == "Bull Put Spread":
            return round(self.short_strike - self.credit, 2)
        return round(self.short_strike + self.credit, 2)

    @property
    def is_bullish(self) -> bool:
        return self.type == "Bull Put Spread"

    def legs_str(self) -> str:
        kind = "P" if self.is_bullish else "C"
        return f"${self.short_strike:.0f}/{self.long_strike:.0f}{kind}"


# ─── Positions file I/O ─────────────────────────────────────────────────────

def _init_file() -> None:
    POSITIONS_FILE.write_text(
        "# Open Positions\n\n"
        "_Strategy: 1–2 DTE credit spreads on SPY_\n\n"
        "## Active\n\n"
        "| ID | Opened | Type | Short | Long | Expiry | Qty | Credit/sh |\n"
        "|----|--------|------|-------|------|--------|-----|-----------|\n\n"
        "## Closed\n\n"
        "| ID | Opened | Closed | Type | Short | Long | Qty | Credit/sh | P&L | Notes |\n"
        "|----|--------|--------|------|-------|------|-----|-----------|-----|-------|\n"
    )


def _parse_table(content: str, section: str) -> list[dict]:
    lines = content.split("\n")
    in_section, headers, rows = False, None, []
    for line in lines:
        line = line.strip()
        if f"## {section}" in line:
            in_section, headers = True, None
            continue
        if in_section and line.startswith("##"):
            break
        if in_section and line.startswith("|"):
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if not cells or any("---" in c for c in cells):
                continue
            if headers is None:
                headers = cells
            else:
                rows.append(dict(zip(headers, cells)))
    return rows


def load_positions() -> list[Position]:
    if not POSITIONS_FILE.exists():
        _init_file()
        return []
    rows = _parse_table(POSITIONS_FILE.read_text(), "Active")
    out = []
    for r in rows:
        try:
            out.append(Position(
                id=r["ID"],
                opened=date.fromisoformat(r["Opened"]),
                type=r["Type"],
                short_strike=float(r["Short"]),
                long_strike=float(r["Long"]),
                expiry=date.fromisoformat(r["Expiry"]),
                contracts=int(r["Qty"]),
                credit=float(r["Credit/sh"].replace("$", "")),
            ))
        except Exception as e:
            print(f"  Warning: could not parse row {r}: {e}")
    return out


def load_closed() -> list[dict]:
    if not POSITIONS_FILE.exists():
        return []
    return _parse_table(POSITIONS_FILE.read_text(), "Closed")


def _save(active: list[Position], closed: list[dict]) -> None:
    lines = [
        "# Open Positions",
        "",
        "_Strategy: 1–2 DTE credit spreads on SPY_",
        "",
        "## Active",
        "",
        "| ID | Opened | Type | Short | Long | Expiry | Qty | Credit/sh |",
        "|----|--------|------|-------|------|--------|-----|-----------|",
    ]
    for p in active:
        lines.append(
            f"| {p.id} | {p.opened} | {p.type} | "
            f"{p.short_strike:.2f} | {p.long_strike:.2f} | {p.expiry} | "
            f"{p.contracts} | ${p.credit:.2f} |"
        )
    lines += [
        "",
        "## Closed",
        "",
        "| ID | Opened | Closed | Type | Short | Long | Qty | Credit/sh | P&L | Notes |",
        "|----|--------|--------|------|-------|------|-----|-----------|-----|-------|",
    ]
    for r in closed:
        lines.append(
            f"| {r.get('ID','')} | {r.get('Opened','')} | {r.get('Closed','')} | "
            f"{r.get('Type','')} | {r.get('Short','')} | {r.get('Long','')} | "
            f"{r.get('Qty','')} | {r.get('Credit/sh','')} | {r.get('P&L','')} | {r.get('Notes','')} |"
        )
    lines.append("")
    POSITIONS_FILE.write_text("\n".join(lines))


def _next_id(active: list[Position], closed: list[dict]) -> str:
    existing = [p.id for p in active] + [r.get("ID", "") for r in closed]
    nums = [int(i[1:]) for i in existing if i.startswith("P") and i[1:].isdigit()]
    return f"P{(max(nums, default=0) + 1):03d}"


def add_position(
    trade_type: str,
    short_strike: float,
    long_strike: float,
    expiry: date,
    contracts: int,
    credit: float,
) -> Position:
    """Record a confirmed trade in open_positions.md."""
    active = load_positions()
    closed = load_closed()
    pos = Position(
        id=_next_id(active, closed),
        opened=date.today(),
        type=trade_type,
        short_strike=short_strike,
        long_strike=long_strike,
        expiry=expiry,
        contracts=contracts,
        credit=credit,
    )
    active.append(pos)
    _save(active, closed)
    return pos


def close_position(pos_id: str, closed_date: date, pnl_str: str, note: str = "") -> None:
    """Move a position from Active to Closed in open_positions.md."""
    active = load_positions()
    closed = load_closed()
    match = [p for p in active if p.id == pos_id]
    if not match:
        raise ValueError(f"No active position with ID {pos_id}")
    pos = match[0]
    active = [p for p in active if p.id != pos_id]
    closed.append({
        "ID": pos.id,
        "Opened": str(pos.opened),
        "Closed": str(closed_date),
        "Type": pos.type,
        "Short": f"{pos.short_strike:.2f}",
        "Long": f"{pos.long_strike:.2f}",
        "Qty": str(pos.contracts),
        "Credit/sh": f"${pos.credit:.2f}",
        "P&L": pnl_str,
        "Notes": note,
    })
    _save(active, closed)


# ─── Market data helpers ─────────────────────────────────────────────────────

def _get_spy_price() -> float:
    raw = yf.Ticker("SPY").history(period="2d")
    if raw.empty:
        raise RuntimeError("Could not fetch SPY price from yfinance")
    return float(raw["Close"].iloc[-1])


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _estimate_credit_range(
    spy: float, short_strike: float, long_strike: float, vix: float
) -> tuple[float, float]:
    """
    VIX-based rough credit estimate for 1DTE OTM spread.
    Uses simplified Black-Scholes delta to gauge option value.
    """
    daily_vol = vix / 100 / math.sqrt(252)  # 1-day std dev as fraction of price
    d_short = abs(spy - short_strike) / (spy * daily_vol)
    d_long  = abs(spy - long_strike)  / (spy * daily_vol)
    delta_short = _norm_cdf(-d_short)
    delta_long  = _norm_cdf(-d_long)
    # Approximate credit: theta/delta proportional to probability × spread
    est = (delta_short - delta_long) * SPREAD_WIDTH * 0.30
    return round(est * 0.75, 2), round(est * 1.35, 2)


def _get_live_credit(
    spy_tk: yf.Ticker,
    expiry_str: str,
    short_strike: float,
    long_strike: float,
    opt_type: str,   # "put" | "call"
) -> Optional[float]:
    """Attempt to fetch real bid/ask credit from yfinance option chain."""
    try:
        if expiry_str not in spy_tk.options:
            return None
        chain = spy_tk.option_chain(expiry_str)
        opts = chain.puts if opt_type == "put" else chain.calls

        def mid(strike: float) -> Optional[float]:
            row = opts[(opts["strike"] - strike).abs() < 0.51]
            if row.empty:
                return None
            b, a = float(row["bid"].iloc[0]), float(row["ask"].iloc[0])
            return (b + a) / 2 if b > 0 and a > 0 else None

        s, l = mid(short_strike), mid(long_strike)
        if s is None or l is None:
            return None
        credit = s - l
        return round(credit, 2) if credit > 0 else None
    except Exception:
        return None


# ─── Position evaluation ─────────────────────────────────────────────────────

def _intrinsic_pnl(pos: Position, spy: float) -> float:
    """Conservative P&L estimate using intrinsic value only (no time premium)."""
    if pos.is_bullish:
        spread_val = max(0.0, pos.short_strike - spy) - max(0.0, pos.long_strike - spy)
    else:
        spread_val = max(0.0, spy - pos.short_strike) - max(0.0, spy - pos.long_strike)
    return round((pos.credit - spread_val) * 100 * pos.contracts, 2)


def _evaluate_position(pos: Position, spy: float, today: date) -> tuple[str, str]:
    """Returns (ACTION, detail_string)."""
    days_left = (pos.expiry - today).days
    pnl = _intrinsic_pnl(pos, spy)

    if today > pos.expiry:
        label = "PROFIT" if pnl >= 0 else "LOSS"
        sign = "+" if pnl >= 0 else ""
        return f"EXPIRED — {label}", f"Final P&L ≈ {sign}${abs(pnl):.0f}"

    stop_threshold = -STOP_MULTIPLE * pos.max_gain
    profit_threshold = PROFIT_TARGET * pos.max_gain

    if pnl <= stop_threshold:
        return (
            "⛔ CLOSE NOW — STOP LOSS",
            f"Estimated loss ${abs(pnl):.0f} ≥ {STOP_MULTIPLE:.0f}× credit (${pos.max_gain:.0f}). "
            f"Buy back spread to cap damage."
        )

    if pnl >= profit_threshold:
        return (
            "✅ CLOSE — TAKE PROFIT",
            f"Gain ≈ +${pnl:.0f} = {pnl/pos.max_gain*100:.0f}% of max gain. "
            f"Lock it in."
        )

    # 1 DTE and profitable: close to avoid last-day gamma whip
    if days_left <= 1 and pnl > 0:
        return (
            "✅ CLOSE — TAKE PROFIT (gamma risk)",
            f"Expiry {'today' if days_left == 0 else 'tomorrow'}, up +${pnl:.0f}. "
            f"Close before the close to avoid assignment/gamma risk."
        )

    dist = (spy - pos.short_strike) if pos.is_bullish else (pos.short_strike - spy)
    cushion_lbl = f"{dist:+.2f} pts {'above' if dist >= 0 else 'below'} short strike"
    if dist >= 0:
        return (
            "✔ HOLD",
            f"Short strike {cushion_lbl}. P&L ≈ +${pnl:.0f} ({pnl/pos.max_gain*100:.0f}% of max). "
            f"{days_left}d to expiry."
        )
    else:
        return (
            "⚠ WATCH",
            f"Short strike {cushion_lbl} (ITM). P&L ≈ ${pnl:.0f}. "
            f"Monitor — close if SPY moves further against position."
        )


# ─── New trade recommendation ─────────────────────────────────────────────────

def _recommend_trade(
    prediction: dict,
    spy: float,
    vix: float,
    open_count: int,
) -> str:
    pred_ret = prediction["predicted_return_pct"] / 100
    direction = "up" if pred_ret >= 0 else "down"
    abs_pred = abs(pred_ret)
    next_day = prediction["next_trading_day"]

    # Filters
    if open_count >= MAX_POSITIONS:
        return f"  → PASS — already at max open positions ({MAX_POSITIONS})."
    if abs_pred < MIN_SIGNAL:
        return (
            f"  → PASS — signal too weak ({prediction['predicted_return_pct']:+.3f}% "
            f"< ±{MIN_SIGNAL*100:.2f}% threshold)."
        )
    if vix > MAX_VIX:
        return f"  → PASS — VIX {vix:.1f} exceeds ceiling ({MAX_VIX:.0f}). Spreads too wide."

    # Strikes
    if direction == "up":
        trade_type = "Bull Put Spread"
        short = round(spy * (1 - OTM_PCT))
        long  = short - SPREAD_WIDTH
        opt_kind = "put"
        direction_lbl = "UP"
        profit_cond = f"SPY > ${short:.0f}"
        loss_cond   = f"SPY < ${long:.0f}"
    else:
        trade_type = "Bear Call Spread"
        short = round(spy * (1 + OTM_PCT))
        long  = short + SPREAD_WIDTH
        opt_kind = "call"
        direction_lbl = "DOWN"
        profit_cond = f"SPY < ${short:.0f}"
        loss_cond   = f"SPY > ${long:.0f}"

    # Try live credit; fall back to formula estimate
    spy_tk = yf.Ticker("SPY")
    live_credit = _get_live_credit(spy_tk, next_day, short, long, opt_kind)
    if live_credit is not None:
        credit_display = f"${live_credit:.2f}/sh  (live mid)"
        credit_val = live_credit
        price_note = ""
    else:
        lo, hi = _estimate_credit_range(spy, short, long, vix)
        credit_display = f"~${lo:.2f}–${hi:.2f}/sh  (VIX estimate)"
        credit_val = (lo + hi) / 2
        price_note = "\n  Note: live option prices unavailable — verify credit before entry."

    if credit_val < MIN_CREDIT:
        return (
            f"  → PASS — estimated credit {credit_display} below ${MIN_CREDIT:.2f} minimum.\n"
            f"    Consider waiting for higher VIX or a stronger move."
        )

    max_gain = round(credit_val * 100 * CONTRACTS, 0)
    max_loss = round((SPREAD_WIDTH - credit_val) * 100 * CONTRACTS, 0)
    if direction == "up":
        break_even = round(short - credit_val, 2)
    else:
        break_even = round(short + credit_val, 2)

    signal_str = f"{prediction['predicted_return_pct']:+.3f}%"
    entry_date = prediction["as_of_date"]   # enter TODAY before close

    # Debit prices for closing orders
    profit_close  = round(credit_val * PROFIT_TARGET, 2)          # buy back at 50% of credit
    stop_close    = round(credit_val * (1 + STOP_MULTIPLE), 2)    # buy back at 3× credit
    profit_dollar = round(credit_val * 100 * CONTRACTS * PROFIT_TARGET, 0)
    stop_dollar   = round(credit_val * 100 * CONTRACTS * STOP_MULTIPLE, 0)

    bar = "─" * 50

    lines = [
        f"  Signal: {direction_lbl} {signal_str}  →  {trade_type.upper()} on SPY",
        "",
        f"  ORDER TO PLACE",
        f"  {bar}",
        f"  {trade_type} · SPY · Expiry {next_day}",
        "",
        f"    SELL  {CONTRACTS}× SPY  ${short:.0f}{opt_kind[0].upper()}  exp {next_day}",
        f"    BUY   {CONTRACTS}× SPY  ${long:.0f}{opt_kind[0].upper()}  exp {next_day}",
        "",
        f"    Order type : Net Credit Limit",
        f"    Limit price: {credit_display}",
        f"    Quantity   : {CONTRACTS} contracts",
        "",
        f"  TIMING",
        f"  {bar}",
        f"  Enter TODAY ({entry_date}) between 3:30–3:50pm ET.",
        f"  Use a limit order only — never market orders on spreads.",
        f"  Cancel and skip if unfilled by 3:55pm ET.",
        "",
        f"  RISK / REWARD",
        f"  {bar}",
        f"  Credit collected :  {credit_display}",
        f"  Break-even       :  ${break_even:.2f}  (at expiry)",
        f"  Max gain         :  +${max_gain:.0f}   if {profit_cond} at {next_day} close",
        f"  Max loss         :  -${max_loss:.0f}   if {loss_cond} at {next_day} close",
        "",
        f"  EXITS  (check {next_day} at 3:45pm ET)",
        f"  {bar}",
        f"  Take profit  →  buy back spread for ${profit_close:.2f}/sh debit",
        f"                  (+${profit_dollar:.0f} locked in · 50% of max gain)",
        f"  Stop loss    →  buy back spread if it costs ${stop_close:.2f}/sh",
        f"                  (-${stop_dollar:.0f} max · 2× credit rule)",
        f"  Let expire   →  if {profit_cond} at close, expires worthless.",
        f"                  Full ${max_gain:.0f} profit, no action needed.",
    ]
    if price_note:
        lines += ["", f"  ⚠ {price_note.strip()}"]
    lines += [
        "",
        "  → Tell me if you placed this trade and I'll record it.",
    ]
    return "\n".join(lines)


# ─── Main dashboard ──────────────────────────────────────────────────────────

def run(prediction: dict, df: pd.DataFrame) -> str:
    """
    Generate the full trading dashboard string.
    Reads open positions, evaluates them, and recommends a new trade.
    """
    # Market context from feature DataFrame
    last = df.iloc[-1]
    try:
        spy = _get_spy_price()
        spy_src = "live"
    except Exception:
        spy = prediction["last_close"] / 10   # rough fallback
        spy_src = "estimated (SPX/10)"

    vix = float(np.exp(last["vix_lvl"])) if not np.isnan(last["vix_lvl"]) else float("nan")
    tnx = float(last["tnx_lvl"]) if not np.isnan(last["tnx_lvl"]) else float("nan")
    curve = float(last["yield_curve"]) if not np.isnan(last["yield_curve"]) else float("nan")
    oil_5d = float(last["oil_chg_5d"]) if not np.isnan(last["oil_chg_5d"]) else float("nan")

    vix_label = (
        "low — suppressed vol" if vix < 15 else
        "moderate — normal conditions" if vix < 20 else
        "elevated — some fear" if vix < 25 else
        "HIGH — caution" if vix < 35 else
        "EXTREME — do not trade"
    )

    today = date.today()
    pred_chg = prediction["predicted_return_pct"]
    sign = "+" if pred_chg >= 0 else ""

    # Load and evaluate positions
    positions = load_positions()

    sep = "═" * 54
    thin = "─" * 54

    lines = [
        "",
        sep,
        f"  SPX/SPY TRADING DASHBOARD  ·  {prediction['as_of_date']}",
        sep,
        "",
        "  MARKET CONTEXT",
        f"  {thin}",
        f"  SPX close    :  {prediction['last_close']:>10,.2f}",
        f"  SPY close    :  {spy:>10,.2f}  ({spy_src})",
        f"  VIX          :  {vix:>6.1f}  ({vix_label})",
    ]
    if not math.isnan(tnx):
        lines.append(f"  10yr yield   :  {tnx:>6.2f}%")
    if not math.isnan(curve):
        curve_lbl = "normal" if curve > 0.5 else ("flat" if curve > -0.2 else "inverted")
        lines.append(f"  Yield curve  :  {curve:>+6.2f}%  ({curve_lbl})")
    if not math.isnan(oil_5d):
        lines.append(f"  Oil (5-day)  :  {oil_5d:>+6.1%}")

    lines += [
        "",
        "  MODEL OUTPUT",
        f"  {thin}",
        f"  Next session :  {prediction['next_trading_day']}",
        f"  Predicted    :  {prediction['predicted_close']:>10,.2f}  "
        f"({sign}{pred_chg:.3f}%)  {'↑' if pred_chg >= 0 else '↓'}",
    ]

    lines += [
        "",
        f"  OPEN POSITIONS  ·  {len(positions)} active",
        f"  {thin}",
    ]

    if not positions:
        lines.append("  No open positions.")
    else:
        for pos in positions:
            action, detail = _evaluate_position(pos, spy, today)
            days_left = (pos.expiry - today).days
            exp_str = f"exp {pos.expiry}" + ("  (TODAY)" if days_left == 0 else
                                              "  (TOMORROW)" if days_left == 1 else "")
            lines += [
                f"  {pos.id}  {pos.type}  {pos.legs_str()}  {exp_str}",
                f"       Credit ${pos.credit:.2f}/sh · Max gain ${pos.max_gain:.0f} · Max loss ${pos.max_loss:.0f}",
                f"       → {action}",
                f"         {detail}",
                "",
            ]

    lines += [
        "",
        "  NEW TRADE",
        f"  {thin}",
        _recommend_trade(prediction, spy, vix, len(positions)),
        "",
        sep,
        "  ⚠  Algorithmic suggestions only · Not financial advice",
        "     Verify prices before placing · Use limit orders only",
        sep,
        "",
    ]

    return "\n".join(lines)
