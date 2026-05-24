"""
run_pipeline.py
---------------
Master script: collect data → engineer features → train models.
Run this once to bootstrap the entire project.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))


def main():
    # ── Step 1: Data Collection ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1 – Data Collection")
    logger.info("=" * 60)
    from data_collector import collect_all
    data = collect_all(force_refresh=False)   # set True to re-download
    if not data:
        logger.error("No data collected. Check your internet connection.")
        sys.exit(1)
    for tk, df in data.items():
        logger.info(f"  {tk}: {len(df)} rows")

    # ── Step 2: Feature Engineering ───────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2 – Feature Engineering")
    logger.info("=" * 60)
    from feature_engineer import process_all
    tickers = list(data.keys())
    feat_data = process_all(tickers=tickers, horizon=1, threshold=0.02)
    for tk, df in feat_data.items():
        logger.info(f"  {tk}: {df.shape[1]} features, {len(df)} samples")

    # ── Step 3: Model Training ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3 – Model Training")
    logger.info("=" * 60)
    from train_models import train_all
    results = train_all(tickers=tickers)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE – Test Set Results")
    logger.info("=" * 60)
    for ticker, info in results.items():
        logger.info(f"\n{ticker}:")
        for m_name, m_res in info["models"].items():
            roi = m_res.get("roi", {}).get("strategy_roi", 0)
            logger.info(
                f"  {m_name:15s}  Acc={m_res['accuracy']:.3f}  "
                f"F1={m_res['f1']:.3f}  ROI={roi*100:+.1f}%"
            )

    logger.info("\nDone! Launch the dashboard with:")
    logger.info("  streamlit run app.py")


if __name__ == "__main__":
    main()
