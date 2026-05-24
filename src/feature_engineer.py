"""
feature_engineer.py
--------------------
Computes technical indicators and engineered features
from raw OHLCV DataFrames. Outputs processed CSVs to data/processed/.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR  = Path(__file__).resolve().parent.parent
RAW_DIR   = BASE_DIR / "data" / "raw"
PROC_DIR  = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


# ── Helper: rolling stats without future leakage ──────────────────────────────
def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def _std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=2).std()


# ── RSI ────────────────────────────────────────────────────────────────────────
def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


# ── MACD ───────────────────────────────────────────────────────────────────────
def compute_macd(close: pd.Series,
                 fast: int = 12, slow: int = 26, signal: int = 9
                 ) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast   = _ema(close, fast)
    ema_slow   = _ema(close, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram   = macd_line - signal_line
    return macd_line, signal_line, histogram


# ── Bollinger Bands ────────────────────────────────────────────────────────────
def compute_bollinger(close: pd.Series,
                      window: int = 20, num_std: float = 2.0
                      ) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid   = _sma(close, window)
    std   = _std(close, window)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


# ── ATR ────────────────────────────────────────────────────────────────────────
def compute_atr(high: pd.Series, low: pd.Series,
                close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


# ── Stochastic Oscillator ─────────────────────────────────────────────────────
def compute_stochastic(high: pd.Series, low: pd.Series,
                       close: pd.Series, k: int = 14, d: int = 3
                       ) -> tuple[pd.Series, pd.Series]:
    lowest_low   = low.rolling(k).min()
    highest_high = high.rolling(k).max()
    stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-9)
    stoch_d = stoch_k.rolling(d).mean()
    return stoch_k, stoch_d


# ── On-Balance Volume ─────────────────────────────────────────────────────────
def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


# ── Master feature builder ─────────────────────────────────────────────────────
def build_features(df: pd.DataFrame,
                   target_horizon: int = 1,
                   target_threshold: float = 0.02) -> pd.DataFrame:
    """
    Adds all technical indicators and creates the target variable.

    target_horizon   : days ahead to predict
    target_threshold : ±% threshold for sideways class
    Returns a copy with NaN rows dropped.
    """
    d = df.copy()
    close  = d["close"]
    high   = d["high"]
    low    = d["low"]
    volume = d["volume"]

    # ── Price returns ──────────────────────────────────────────────────────────
    d["return_1d"]  = close.pct_change(1)
    d["return_3d"]  = close.pct_change(3)
    d["return_7d"]  = close.pct_change(7)
    d["return_14d"] = close.pct_change(14)
    d["return_30d"] = close.pct_change(30)

    # ── Log returns ────────────────────────────────────────────────────────────
    d["log_return"]  = np.log(close / close.shift(1))

    # ── Volatility ────────────────────────────────────────────────────────────
    d["volatility_7d"]  = d["log_return"].rolling(7).std()
    d["volatility_14d"] = d["log_return"].rolling(14).std()
    d["volatility_30d"] = d["log_return"].rolling(30).std()

    # ── Moving averages ────────────────────────────────────────────────────────
    for w in [7, 14, 21, 50, 100, 200]:
        d[f"sma_{w}"]  = _sma(close, w)
        d[f"ema_{w}"]  = _ema(close, w)
        d[f"price_vs_sma_{w}"] = close / d[f"sma_{w}"] - 1
        d[f"price_vs_ema_{w}"] = close / d[f"ema_{w}"] - 1

    # ── RSI ────────────────────────────────────────────────────────────────────
    d["rsi_14"] = compute_rsi(close, 14)
    d["rsi_7"]  = compute_rsi(close, 7)
    d["rsi_21"] = compute_rsi(close, 21)

    # ── MACD ───────────────────────────────────────────────────────────────────
    d["macd"], d["macd_signal"], d["macd_hist"] = compute_macd(close)
    d["macd_cross"] = (d["macd"] > d["macd_signal"]).astype(int)

    # ── Bollinger Bands ────────────────────────────────────────────────────────
    d["bb_upper"], d["bb_mid"], d["bb_lower"] = compute_bollinger(close)
    d["bb_width"] = (d["bb_upper"] - d["bb_lower"]) / d["bb_mid"]
    d["bb_pct"]   = (close - d["bb_lower"]) / (d["bb_upper"] - d["bb_lower"] + 1e-9)

    # ── ATR ────────────────────────────────────────────────────────────────────
    d["atr_14"] = compute_atr(high, low, close, 14)
    d["atr_pct"] = d["atr_14"] / close          # normalised ATR

    # ── Stochastic ─────────────────────────────────────────────────────────────
    d["stoch_k"], d["stoch_d"] = compute_stochastic(high, low, close)
    d["stoch_cross"] = (d["stoch_k"] > d["stoch_d"]).astype(int)

    # ── Volume features ────────────────────────────────────────────────────────
    d["vol_sma_7"]   = _sma(volume, 7)
    d["vol_sma_14"]  = _sma(volume, 14)
    d["vol_ratio_7"] = volume / d["vol_sma_7"]
    d["vol_ratio_14"]= volume / d["vol_sma_14"]
    d["vol_roc"]     = volume.pct_change(1)
    d["obv"]         = compute_obv(close, volume)
    d["obv_sma_14"]  = _sma(d["obv"], 14)
    d["obv_signal"]  = (d["obv"] > d["obv_sma_14"]).astype(int)

    # ── High/Low ratio ─────────────────────────────────────────────────────────
    d["hl_ratio"]    = (high - low) / close
    d["co_ratio"]    = (close - d["open"]) / (high - low + 1e-9)  # candle body ratio

    # ── Momentum / ROC ────────────────────────────────────────────────────────
    for p in [3, 7, 14, 21]:
        d[f"momentum_{p}"] = close - close.shift(p)
        d[f"roc_{p}"]      = close.pct_change(p)

    # ── Time features ──────────────────────────────────────────────────────────
    d["day_of_week"]  = d.index.dayofweek
    d["day_of_month"] = d.index.day
    d["month"]        = d.index.month
    d["quarter"]      = d.index.quarter
    d["is_weekend"]   = (d.index.dayofweek >= 5).astype(int)

    # Cyclical encoding for day_of_week & month
    d["dow_sin"] = np.sin(2 * np.pi * d["day_of_week"] / 7)
    d["dow_cos"] = np.cos(2 * np.pi * d["day_of_week"] / 7)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)

    # ── Target variable ────────────────────────────────────────────────────────
    future_return = close.shift(-target_horizon) / close - 1

    def _label(ret):
        if pd.isna(ret):
            return np.nan
        if ret >  target_threshold:
            return 2    # UP
        elif ret < -target_threshold:
            return 0    # DOWN
        else:
            return 1    # SIDEWAYS

    d["target"]        = future_return.apply(_label)
    d["future_return"] = future_return   # keep numeric for ROI sim

    # Drop last N rows (no valid target) & NaN-heavy prefix rows
    d = d.dropna(subset=["target", "close", "rsi_14", "macd"])
    d["target"] = d["target"].astype(int)

    return d


# ── Pipeline ───────────────────────────────────────────────────────────────────
def process_all(tickers: list[str] | None = None,
                horizon: int = 1,
                threshold: float = 0.02) -> dict[str, pd.DataFrame]:
    """
    Loads all raw CSVs, builds features, saves processed CSVs.
    Returns dict {ticker: DataFrame}.
    """
    if tickers is None:
        tickers = [p.stem for p in RAW_DIR.glob("*.csv")]

    results = {}
    for ticker in tickers:
        raw_path = RAW_DIR / f"{ticker}.csv"
        if not raw_path.exists():
            logger.warning(f"Raw file not found: {raw_path}")
            continue

        logger.info(f"Engineering features for {ticker} …")
        df = pd.read_csv(raw_path, index_col="date", parse_dates=True)
        df = build_features(df, target_horizon=horizon, target_threshold=threshold)

        out_path = PROC_DIR / f"{ticker}_features.csv"
        df.to_csv(out_path)
        logger.info(f"Saved processed {ticker} → {out_path}  ({len(df)} rows, {df.shape[1]} cols)")
        results[ticker] = df

    return results


if __name__ == "__main__":
    data = process_all()
    for ticker, df in data.items():
        print(f"\n{ticker}: {df.shape}  target dist:\n{df['target'].value_counts()}")
