from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from .features import FEATURE_COLS

MODEL_DIR = Path(__file__).resolve().parent.parent / "data"


def _make_gbr() -> GradientBoostingRegressor:
    # Conservative hyperparameters to reduce overfitting on ~2300-row dataset
    return GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        min_samples_leaf=15,
        random_state=42,
    )


def evaluate(df: pd.DataFrame, n_test: int = 252) -> dict:
    """
    Time-ordered train/test split evaluation.

    Uses a single split (not walk-forward CV) as a fast approximation.
    n_test defaults to ~1 year of trading days.
    """
    clean = df[FEATURE_COLS + ["target"]].dropna()
    if len(clean) < n_test + 300:
        n_test = max(50, len(clean) // 6)

    train = clean.iloc[:-n_test]
    test = clean.iloc[-n_test:]

    gbr = _make_gbr()
    gbr.fit(train[FEATURE_COLS], train["target"])
    preds = gbr.predict(test[FEATURE_COLS])
    actual = test["target"].values

    mae = mean_absolute_error(actual, preds)
    # Baseline: always predict zero change
    baseline_mae = mean_absolute_error(actual, np.zeros(len(actual)))
    direction_acc = (np.sign(preds) == np.sign(actual)).mean()

    importance = sorted(
        zip(FEATURE_COLS, gbr.feature_importances_),
        key=lambda x: -x[1],
    )

    return {
        "n_train": len(train),
        "n_test": n_test,
        "test_start": str(test.index[0].date()),
        "test_end": str(test.index[-1].date()),
        "mae_pct": round(float(mae * 100), 4),
        "baseline_mae_pct": round(float(baseline_mae * 100), 4),
        "direction_accuracy_pct": round(float(direction_acc * 100), 2),
        "top_features": importance[:10],
    }


def train(df: pd.DataFrame, symbol: str = "SPX") -> None:
    """Train on all available labeled data and save model to disk."""
    MODEL_DIR.mkdir(exist_ok=True)
    clean = df[FEATURE_COLS + ["target"]].dropna()
    # dropna() removes the final row (target=NaN) and early warmup rows
    gbr = _make_gbr()
    gbr.fit(clean[FEATURE_COLS], clean["target"])
    joblib.dump(gbr, MODEL_DIR / f"{symbol}_model.pkl")


def predict(df: pd.DataFrame, symbol: str = "SPX") -> dict:
    """Load saved model and return next-trading-day prediction dict."""
    path = MODEL_DIR / f"{symbol}_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. Run:  python update.py"
        )

    gbr: GradientBoostingRegressor = joblib.load(path)

    if gbr.n_features_in_ != len(FEATURE_COLS):
        raise ValueError(
            f"Loaded model uses {gbr.n_features_in_} features but current "
            f"FEATURE_COLS has {len(FEATURE_COLS)}. Delete data/*.pkl and run: python update.py"
        )

    # Use the most recent row for prediction (target is unknown/NaN)
    row = df[FEATURE_COLS].iloc[-1:]
    nan_cols = row.columns[row.isnull().iloc[0]].tolist()
    if nan_cols:
        # Fill remaining NaN signal features with historical median (prediction only — no lookahead)
        medians = df[FEATURE_COLS].median()
        row = row.fillna(medians)
        nan_still = row.columns[row.isnull().iloc[0]].tolist()
        if nan_still:
            raise ValueError(f"Cannot compute features (no history): {nan_still}")

    pred_ret = float(gbr.predict(row)[0])
    last_close = float(df["close"].iloc[-1])
    last_date = df.index[-1]
    next_day = last_date + pd.offsets.BDay(1)

    return {
        "as_of_date": str(last_date.date()),
        "next_trading_day": str(next_day.date()),
        "last_close": round(last_close, 2),
        "predicted_return_pct": round(pred_ret * 100, 3),
        "predicted_close": round(last_close * (1 + pred_ret), 2),
    }
