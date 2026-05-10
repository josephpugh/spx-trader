import numpy as np
import pandas as pd

# Canonical feature list — order matters for joblib-serialized models.
# If you add/remove/rename features, delete data/*.pkl and retrain.
FEATURE_COLS: list[str] = [
    # --- Price / technical (27) ---
    "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "sma5_r", "sma10_r", "sma20_r", "sma50_r", "sma200_r",
    "vol_5d", "vol_10d", "vol_20d",
    "rsi_14",
    "macd", "macd_sig", "macd_hist",
    "bb_pos", "bb_width",
    "hl_ratio", "close_pos",
    "gap", "intraday",
    "vol_ratio",
    "dow", "month",
    # --- Cross-asset signals (19) ---
    # VIX: volatility regime
    "vix_lvl", "vix_chg_1d", "vix_chg_5d", "vix_above_20", "vix_ma_ratio",
    # Rates: yield levels and curve shape
    "tnx_lvl", "tnx_chg_1d", "yield_curve", "yield_curve_chg",
    # Commodities: risk appetite proxies
    "gold_chg_1d", "gold_chg_5d",
    "oil_chg_1d", "oil_chg_5d",
    # Dollar: macro regime
    "dxy_chg_1d", "dxy_chg_5d",
    # Overnight / AM signals (known before US close)
    "nky_chg_1d", "ftse_chg_1d",
    # Breadth / relative performance
    "rut_spx_rel_1d", "ndx_spx_rel_1d",
]


def build(prices: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all 46 features from OHLCV prices and aligned cross-asset signals,
    then add next-day return as 'target'.

    prices:  DatetimeIndex DataFrame with open/high/low/close/volume columns.
    signals: DatetimeIndex DataFrame from signals.load_and_align(); missing
             signals appear as NaN columns and those rows are dropped in training.
    """
    df = prices.copy()
    c = df["close"]
    r = c.pct_change()

    # --- Price features ---
    for n, col in [(1, "ret_1d"), (2, "ret_2d"), (3, "ret_3d"),
                   (5, "ret_5d"), (10, "ret_10d"), (20, "ret_20d")]:
        df[col] = c.pct_change(n)

    for n, col in [(5, "sma5_r"), (10, "sma10_r"), (20, "sma20_r"),
                   (50, "sma50_r"), (200, "sma200_r")]:
        df[col] = c / c.rolling(n).mean() - 1

    for n, col in [(5, "vol_5d"), (10, "vol_10d"), (20, "vol_20d")]:
        df[col] = r.rolling(n).std()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - 100 / (1 + rs)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    sig_line = macd_line.ewm(span=9, adjust=False).mean()
    df["macd"] = macd_line / c
    df["macd_sig"] = sig_line / c
    df["macd_hist"] = (macd_line - sig_line) / c

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_pos"] = (c - sma20) / (2 * std20)
    df["bb_width"] = (4 * std20) / sma20

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["hl_ratio"] = rng / c
    df["close_pos"] = (c - df["low"]) / rng

    df["gap"] = (df["open"] - c.shift(1)) / c.shift(1)
    df["intraday"] = (c - df["open"]) / df["open"]

    vol = df.get("volume", pd.Series(dtype=float))
    if vol.notna().any() and (vol > 0).any():
        vol_sma = vol.rolling(20).mean()
        df["vol_ratio"] = (vol / vol_sma).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    else:
        df["vol_ratio"] = 1.0

    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month

    # --- Cross-asset signal features ---
    df = _add_signal_features(df, signals)

    # Target: next trading day's return (NaN for the most-recent row)
    df["target"] = r.shift(-1)

    return df


def _add_signal_features(df: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    spx_ret = df["close"].pct_change()

    # VIX — volatility regime
    if "VIX" in signals.columns:
        vix = signals["VIX"]
        df["vix_lvl"] = np.log(vix.clip(lower=1))   # log-scale; clip avoids log(0)
        df["vix_chg_1d"] = vix.pct_change()
        df["vix_chg_5d"] = vix.pct_change(5)
        df["vix_above_20"] = (vix > 20).astype(float)
        df["vix_ma_ratio"] = vix / vix.rolling(20).mean() - 1
    else:
        for col in ("vix_lvl", "vix_chg_1d", "vix_chg_5d", "vix_above_20", "vix_ma_ratio"):
            df[col] = np.nan

    # Treasury yields + yield curve
    if "TNX" in signals.columns:
        tnx = signals["TNX"]
        df["tnx_lvl"] = tnx
        df["tnx_chg_1d"] = tnx.diff()   # yield change in percentage points
        if "IRX" in signals.columns:
            curve = tnx - signals["IRX"]
            df["yield_curve"] = curve
            df["yield_curve_chg"] = curve.diff()
        else:
            df["yield_curve"] = np.nan
            df["yield_curve_chg"] = np.nan
    else:
        for col in ("tnx_lvl", "tnx_chg_1d", "yield_curve", "yield_curve_chg"):
            df[col] = np.nan

    # Gold
    if "GOLD" in signals.columns:
        gold = signals["GOLD"]
        df["gold_chg_1d"] = gold.pct_change()
        df["gold_chg_5d"] = gold.pct_change(5)
    else:
        df["gold_chg_1d"] = df["gold_chg_5d"] = np.nan

    # Oil
    if "OIL" in signals.columns:
        oil = signals["OIL"]
        df["oil_chg_1d"] = oil.pct_change()
        df["oil_chg_5d"] = oil.pct_change(5)
    else:
        df["oil_chg_1d"] = df["oil_chg_5d"] = np.nan

    # Dollar Index
    if "DXY" in signals.columns:
        dxy = signals["DXY"]
        df["dxy_chg_1d"] = dxy.pct_change()
        df["dxy_chg_5d"] = dxy.pct_change(5)
    else:
        df["dxy_chg_1d"] = df["dxy_chg_5d"] = np.nan

    # Nikkei (previous night's session — known before US open)
    df["nky_chg_1d"] = signals["NKY"].pct_change() if "NKY" in signals.columns else np.nan

    # FTSE (closes ~11:30am ET — known before US close)
    df["ftse_chg_1d"] = signals["FTSE"].pct_change() if "FTSE" in signals.columns else np.nan

    # Relative performance vs SPX (risk-on/tech-leadership signals)
    if "RUT" in signals.columns:
        df["rut_spx_rel_1d"] = signals["RUT"].pct_change() - spx_ret
    else:
        df["rut_spx_rel_1d"] = np.nan

    if "NDX" in signals.columns:
        df["ndx_spx_rel_1d"] = signals["NDX"].pct_change() - spx_ret
    else:
        df["ndx_spx_rel_1d"] = np.nan

    return df
