"""
predict.py
----------
Loads a trained model bundle and generates predictions
for new OHLCV data (real-time or batch).
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from feature_engineer import build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "saved"
PROC_DIR  = BASE_DIR / "data" / "processed"

LABEL_MAP = {0: "DOWN ↓", 1: "SIDEWAYS →", 2: "UP ↑"}
CONFIDENCE_THRESHOLD = 0.50


def load_model(ticker: str, model_type: str = "lgb"):
    """Load a saved model. model_type: 'rf', 'lgb', 'xgb'"""
    if model_type == "rf":
        path = MODEL_DIR / f"{ticker}_rf.pkl"
        return joblib.load(path)
    elif model_type == "lgb":
        path = MODEL_DIR / f"{ticker}_lgb.pkl"
        return joblib.load(path)
    elif model_type == "xgb":
        import xgboost as xgb
        path = MODEL_DIR / f"{ticker}_xgb.json"
        clf  = xgb.XGBClassifier()
        clf.load_model(str(path))
        return clf
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def predict_batch(ticker: str,
                  df_raw: pd.DataFrame | None = None,
                  model_type: str = "lgb") -> pd.DataFrame:
    """
    Generate predictions for a full DataFrame.

    Parameters
    ----------
    ticker     : e.g. "BTC"
    df_raw     : raw OHLCV DataFrame; if None loads from processed CSV
    model_type : 'rf', 'lgb', 'xgb'

    Returns
    -------
    DataFrame with columns: date, close, prediction, confidence, label
    """
    if df_raw is not None:
        df = build_features(df_raw)
    else:
        feat_path = PROC_DIR / f"{ticker}_features.csv"
        df = pd.read_csv(feat_path, index_col="date", parse_dates=True)

    feature_cols = [c for c in df.columns
                    if c not in {
                        "open", "high", "low", "close", "volume", "market_cap",
                        "ticker", "target", "future_return",
                        "sma_7", "sma_14", "sma_21", "sma_50", "sma_100", "sma_200",
                        "ema_7", "ema_14", "ema_21", "ema_50", "ema_100", "ema_200",
                        "bb_upper", "bb_mid", "bb_lower", "obv",
                    }]

    X = df[feature_cols].fillna(0)
    model = load_model(ticker, model_type)

    proba = model.predict_proba(X)
    preds = proba.argmax(axis=1)
    conf  = proba.max(axis=1)

    out = pd.DataFrame({
        "date":       df.index,
        "close":      df["close"].values,
        "prediction": preds,
        "confidence": conf,
        "label":      [LABEL_MAP[p] for p in preds],
        "prob_down":  proba[:, 0],
        "prob_side":  proba[:, 1],
        "prob_up":    proba[:, 2],
    })
    out.set_index("date", inplace=True)
    return out


def predict_latest(ticker: str, model_type: str = "lgb") -> dict:
    """
    Returns a single-row prediction for the most recent date.
    """
    preds = predict_batch(ticker, model_type=model_type)
    row   = preds.iloc[-1]
    result = {
        "ticker":      ticker,
        "date":        str(row.name.date()),
        "close":       float(row["close"]),
        "label":       row["label"],
        "confidence":  float(row["confidence"]),
        "prob_down":   float(row["prob_down"]),
        "prob_side":   float(row["prob_side"]),
        "prob_up":     float(row["prob_up"]),
        "high_confidence": bool(row["confidence"] >= CONFIDENCE_THRESHOLD),
    }
    return result


def multi_horizon_predict(ticker: str,
                          df_raw: pd.DataFrame | None = None,
                          horizons: list[int] = [1, 7, 30],
                          threshold: float = 0.02) -> dict:
    """
    Runs separate feature sets + LGB predictions for multiple horizons.
    Quick approximation using already-trained models (re-builds features per horizon).
    """
    from feature_engineer import build_features
    if df_raw is None:
        raw_path = BASE_DIR / "data" / "raw" / f"{ticker}.csv"
        df_raw   = pd.read_csv(raw_path, index_col="date", parse_dates=True)

    results = {}
    for h in horizons:
        feat_df = build_features(df_raw, target_horizon=h, target_threshold=threshold)
        feature_cols = [c for c in feat_df.columns
                        if c not in {
                            "open", "high", "low", "close", "volume", "market_cap",
                            "ticker", "target", "future_return",
                            "sma_7", "sma_14", "sma_21", "sma_50", "sma_100", "sma_200",
                            "ema_7", "ema_14", "ema_21", "ema_50", "ema_100", "ema_200",
                            "bb_upper", "bb_mid", "bb_lower", "obv",
                        }]
        try:
            model = load_model(ticker, "lgb")
            X     = feat_df[feature_cols].fillna(0)
            proba = model.predict_proba(X)
            preds = proba.argmax(axis=1)
            conf  = proba.max(axis=1)
            latest_idx = -1
            results[f"{h}d"] = {
                "label":      LABEL_MAP[preds[latest_idx]],
                "confidence": float(conf[latest_idx]),
                "prob_up":    float(proba[latest_idx, 2]),
                "prob_down":  float(proba[latest_idx, 0]),
            }
        except Exception as e:
            results[f"{h}d"] = {"error": str(e)}

    return results


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else "BTC"
    print(f"\n-- Latest prediction for {ticker} --")
    try:
        result = predict_latest(ticker)
        print(json.dumps(result, indent=2))
    except FileNotFoundError:
        print("Model not found. Please run train_models.py first.")
