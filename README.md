# CryptoSight AI – Crypto Price Trend Predictor

A complete ML system that predicts short-term price trends (**UP / DOWN / SIDEWAYS**) for major cryptocurrencies using historical OHLCV data, 50+ technical indicators, and ensemble machine learning.

---

## 📁 Project Structure

```
crypto_predictor/
├── app.py                  # Streamlit dashboard
├── run_pipeline.py         # Master script (data → features → train)
├── requirements.txt
├── src/
│   ├── data_collector.py   # CoinGecko + Yahoo Finance fetcher
│   ├── feature_engineer.py # RSI, MACD, BB, ATR, OBV, 50+ features
│   ├── train_models.py     # RF, XGBoost, LightGBM, LSTM, Ensemble
│   └── predict.py          # Batch & real-time inference
├── data/
│   ├── raw/                # Downloaded OHLCV CSVs
│   └── processed/          # Feature-engineered CSVs
├── models/saved/           # Trained model files (.pkl / .json / .keras)
├── results/                # training_results.json
├── visualizations/         # Feature importance & confusion matrix PNGs
└── notebooks/              # (for Jupyter EDA – optional)
```

---

## ⚙️ Setup

### 1. Create virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Option A – Run everything at once

```bash
cd crypto_predictor
python run_pipeline.py
```

This runs **three steps** automatically:
1. Downloads ~2 years of daily OHLCV for BTC, ETH, BNB, SOL, XRP
2. Engineers 50+ technical features per coin
3. Trains RF, XGBoost, LightGBM, LSTM, and Ensemble models

### Option B – Run steps individually

```bash
# Step 1: Collect data
python src/data_collector.py

# Step 2: Engineer features
python src/feature_engineer.py

# Step 3: Train models
python src/train_models.py
```

### Step 4: Launch Dashboard

```bash
streamlit run app.py
```

---

## 📊 Features Engineered (50+)

| Category | Features |
|---|---|
| Price Returns | 1d, 3d, 7d, 14d, 30d returns; log returns |
| Volatility | 7d, 14d, 30d rolling std of log returns |
| Moving Averages | SMA & EMA (7, 14, 21, 50, 100, 200); price vs MA ratios |
| RSI | 7-period, 14-period, 21-period |
| MACD | MACD line, signal, histogram, crossover flag |
| Bollinger Bands | Upper/lower/mid, %B, bandwidth |
| ATR | 14-period ATR; normalised ATR |
| Stochastic | %K, %D, crossover flag |
| Volume | Vol SMA (7/14), ratio, ROC, OBV, OBV signal |
| Candle | High-low ratio, candle body ratio |
| Momentum / ROC | 3d, 7d, 14d, 21d |
| Time | Day-of-week (sin/cos), month (sin/cos), quarter, is_weekend |

---

## 🤖 Models

| Model | Notes |
|---|---|
| **Random Forest** | RandomizedSearchCV hyperparameter tuning, 15 iterations |
| **XGBoost** | 500 trees, early stopping on validation |
| **LightGBM** | Early stopping, balanced class weight |
| **LSTM** | 2-layer LSTM, look-back=30 days, EarlyStopping |
| **Ensemble** | Soft-voting (RF×1 + XGB×1.5 + LGB×1.5) |

### Target variable
- `0` = **DOWN** (return < −2%)
- `1` = **SIDEWAYS** (−2% to +2%)
- `2` = **UP** (return > +2%)

Predicted 1 day ahead (configurable).

---

## 📈 Evaluation

- Time-series split: **70% train / 15% val / 15% test** (no look-ahead bias)
- Metrics: Accuracy, F1, Precision, Recall, AUC-ROC
- ROI simulation: long-only strategy vs. buy-and-hold with 0.1% transaction cost
- Outputs: confusion matrices, feature importance plots, training curves (LSTM)

---

## 🎛️ Dashboard Features

- Candlestick chart with Bollinger Bands, SMA 50/200
- RSI and MACD subplots
- Live prediction signal (UP / DOWN / SIDEWAYS) with confidence %
- Prediction overlay on price chart
- Model performance comparison table & bar chart
- Feature importance plots
- Confusion matrices
- Data explorer with class distribution pie chart

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and does not constitute financial advice. Cryptocurrency markets are highly volatile. Never invest based solely on model outputs.

---

## 📝 Results Summary

After training (results stored in `results/training_results.json`):

| Metric | Typical Range |
|---|---|
| Accuracy | 55–65% |
| F1 Score | 50–62% |
| Strategy ROI vs Buy&Hold | Varies by market regime |

> Models exceeding 55% accuracy on unseen test data are considered successful for this task (random baseline = ~33%).
