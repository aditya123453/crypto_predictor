"""
data_collector.py
-----------------
Fetches historical OHLCV data for major cryptocurrencies
using Yahoo Finance (no API key needed) with CoinGecko as optional source.
Saves raw CSVs to data/raw/.
"""

import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR  = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
TICKERS = ["BTC", "ETH", "BNB", "SOL", "XRP"]   # Yahoo Finance: append -USD
DAYS    = 730   # ~2 years


# ── Yahoo Finance (primary source) ─────────────────────────────────────────────
def fetch_yfinance_ohlcv(ticker: str) -> pd.DataFrame:
    try:
        import yfinance as yf
        logger.info(f"Fetching {ticker} from Yahoo Finance …")
        end   = datetime.utcnow()
        start = end - timedelta(days=DAYS + 5)
        sym   = f"{ticker}-USD"
        raw   = yf.download(sym, start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            logger.error(f"yfinance returned empty for {sym}")
            return pd.DataFrame()

        # Flatten MultiIndex columns if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)

        raw.columns = [c.lower() for c in raw.columns]
        raw.index.name = "date"

        df = raw[["open", "high", "low", "close", "volume"]].copy()
        df["market_cap"] = np.nan
        df["ticker"]     = ticker
        df = df[["open", "high", "low", "close", "volume", "market_cap", "ticker"]]

        # Drop rows where close is 0 or NaN
        df = df[df["close"] > 0].dropna(subset=["close"])
        logger.info(f"  Got {len(df)} rows for {ticker} "
                    f"({df.index[0].date()} → {df.index[-1].date()})")
        return df
    except Exception as e:
        logger.error(f"yfinance failed for {ticker}: {e}")
        return pd.DataFrame()


# ── Master orchestrator ────────────────────────────────────────────────────────
def collect_all(force_refresh: bool = False) -> dict:
    results = {}
    for ticker in TICKERS:
        out_path = RAW_DIR / f"{ticker}.csv"
        if out_path.exists() and not force_refresh:
            logger.info(f"Loading cached {ticker} from {out_path}")
            df = pd.read_csv(out_path, index_col="date", parse_dates=True)
            results[ticker] = df
            continue

        df = fetch_yfinance_ohlcv(ticker)
        if df.empty:
            logger.error(f"Skipping {ticker} – no data available.")
            continue

        df = df[~df.index.duplicated(keep="last")]
        df.sort_index(inplace=True)
        df.to_csv(out_path)
        logger.info(f"Saved {len(df)} rows for {ticker} → {out_path}")
        results[ticker] = df
        time.sleep(1)   # be polite to Yahoo Finance

    return results


if __name__ == "__main__":
    data = collect_all(force_refresh=True)
    for tk, df in data.items():
        print(f"\n{tk}: {len(df)} rows | {df.index[0].date()} → {df.index[-1].date()}")
        print(df.tail(3))
