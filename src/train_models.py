"""
train_models.py
---------------
Trains Random Forest, XGBoost, LightGBM, and an LSTM model on
processed crypto feature data. Saves trained models to models/saved/.
"""

import os
import json
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import RandomizedSearchCV
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent.parent
PROC_DIR   = BASE_DIR / "data" / "processed"
MODEL_DIR  = BASE_DIR / "models" / "saved"
RESULT_DIR = BASE_DIR / "results"
VIZ_DIR    = BASE_DIR / "visualizations"
for d in [MODEL_DIR, RESULT_DIR, VIZ_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ── Feature columns (exclude raw price/meta cols & target) ─────────────────────
EXCLUDE_COLS = {
    "open", "high", "low", "close", "volume", "market_cap",
    "ticker", "target", "future_return",
    "sma_7", "sma_14", "sma_21", "sma_50", "sma_100", "sma_200",
    "ema_7", "ema_14", "ema_21", "ema_50", "ema_100", "ema_200",
    "bb_upper", "bb_mid", "bb_lower", "obv",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDE_COLS]


# ── Time-series split (no leakage) ─────────────────────────────────────────────
def time_split(df: pd.DataFrame,
               train_frac: float = 0.70,
               val_frac:   float = 0.15):
    n      = len(df)
    t_end  = int(n * train_frac)
    v_end  = int(n * (train_frac + val_frac))
    train  = df.iloc[:t_end]
    val    = df.iloc[t_end:v_end]
    test   = df.iloc[v_end:]
    return train, val, test


# ── Evaluation helper ──────────────────────────────────────────────────────────
def evaluate(name: str, y_true, y_pred, y_prob=None) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    pre = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)

    auc = None
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_prob, multi_class="ovr",
                                average="weighted", labels=[0, 1, 2])
        except Exception:
            pass

    logger.info(f"\n{'='*55}\n{name}")
    logger.info(f"  Accuracy : {acc:.4f}")
    logger.info(f"  F1 (wt)  : {f1:.4f}")
    logger.info(f"  AUC-ROC  : {auc if auc else 'N/A'}")
    logger.info(classification_report(y_true, y_pred,
                                       target_names=["DOWN","SIDEWAYS","UP"],
                                       zero_division=0))

    return {"model": name, "accuracy": acc, "f1": f1,
            "precision": pre, "recall": rec, "auc": auc}


# ── Confusion matrix plot ──────────────────────────────────────────────────────
def plot_confusion(name: str, y_true, y_pred, ticker: str):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["DOWN", "SIDE", "UP"],
                yticklabels=["DOWN", "SIDE", "UP"], ax=ax)
    ax.set_title(f"{ticker} – {name}\nConfusion Matrix")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    path = VIZ_DIR / f"{ticker}_{name.replace(' ', '_')}_cm.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info(f"  Confusion matrix saved → {path}")


# ── Feature importance plot ────────────────────────────────────────────────────
def plot_importance(name: str, importances: np.ndarray,
                    feature_cols: list[str], ticker: str, top_n: int = 20):
    idx  = np.argsort(importances)[::-1][:top_n]
    cols = [feature_cols[i] for i in idx]
    vals = importances[idx]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=vals, y=cols, palette="viridis", ax=ax)
    ax.set_title(f"{ticker} – {name}: Top {top_n} Features")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    path = VIZ_DIR / f"{ticker}_{name.replace(' ', '_')}_importance.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Random Forest ──────────────────────────────────────────────────────────────
def train_rf(X_train, y_train, X_val, y_val,
             ticker: str, feature_cols: list[str]) -> RandomForestClassifier:
    logger.info("Training Random Forest …")
    param_dist = {
        "n_estimators":      [200, 400, 600],
        "max_depth":         [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2"],
        "class_weight":      ["balanced"],
    }
    base = RandomForestClassifier(random_state=42, n_jobs=-1)
    search = RandomizedSearchCV(base, param_dist, n_iter=15,
                                 cv=3, scoring="f1_weighted",
                                 random_state=42, n_jobs=-1, verbose=0)
    search.fit(X_train, y_train)
    clf = search.best_estimator_
    logger.info(f"  Best RF params: {search.best_params_}")

    # validate
    y_pred = clf.predict(X_val)
    evaluate(f"Random Forest (val)", y_val, y_pred)
    plot_confusion("RandomForest", y_val, y_pred, ticker)
    plot_importance("RandomForest", clf.feature_importances_, feature_cols, ticker)

    joblib.dump(clf, MODEL_DIR / f"{ticker}_rf.pkl")
    return clf


# ── XGBoost ────────────────────────────────────────────────────────────────────
def train_xgb(X_train, y_train, X_val, y_val,
              ticker: str) -> xgb.XGBClassifier:
    logger.info("Training XGBoost …")
    clf = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    clf.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False)

    y_pred = clf.predict(X_val)
    evaluate("XGBoost (val)", y_val, y_pred)
    plot_confusion("XGBoost", y_val, y_pred, ticker)
    plot_importance("XGBoost", clf.feature_importances_,
                    list(X_train.columns), ticker)

    clf.save_model(str(MODEL_DIR / f"{ticker}_xgb.json"))
    return clf


# ── LightGBM ───────────────────────────────────────────────────────────────────
def train_lgb(X_train, y_train, X_val, y_val,
              ticker: str) -> lgb.LGBMClassifier:
    logger.info("Training LightGBM …")
    clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)])

    y_pred = clf.predict(X_val)
    evaluate("LightGBM (val)", y_val, y_pred)
    plot_confusion("LightGBM", y_val, y_pred, ticker)
    plot_importance("LightGBM", clf.feature_importances_,
                    list(X_train.columns), ticker)

    joblib.dump(clf, MODEL_DIR / f"{ticker}_lgb.pkl")
    return clf


# ── LSTM ────────────────────────────────────────────────────────────────────────
def train_lstm(X_train_raw, y_train, X_val_raw, y_val,
               ticker: str, look_back: int = 30):
    """Sequence-based LSTM classifier."""
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (LSTM, Dense, Dropout, BatchNormalization)
        from tensorflow.keras.utils import to_categorical
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    except ImportError:
        logger.warning("TensorFlow not available – skipping LSTM.")
        return None

    logger.info("Training LSTM …")

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train_raw)
    Xvl = scaler.transform(X_val_raw)
    joblib.dump(scaler, MODEL_DIR / f"{ticker}_lstm_scaler.pkl")

    def make_sequences(X, y, lb):
        Xs, ys = [], []
        for i in range(lb, len(X)):
            Xs.append(X[i - lb: i])
            ys.append(y.iloc[i])
        return np.array(Xs), np.array(ys)

    Xtr_seq, ytr_seq = make_sequences(Xtr, y_train.reset_index(drop=True), look_back)
    Xvl_seq, yvl_seq = make_sequences(Xvl, y_val.reset_index(drop=True),   look_back)

    n_features = Xtr_seq.shape[2]
    n_classes  = 3

    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(look_back, n_features)),
        Dropout(0.3),
        BatchNormalization(),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        BatchNormalization(),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6),
    ]

    history = model.fit(
        Xtr_seq, ytr_seq,
        validation_data=(Xvl_seq, yvl_seq),
        epochs=100, batch_size=32,
        callbacks=callbacks, verbose=0,
    )

    y_pred = model.predict(Xvl_seq, verbose=0).argmax(axis=1)
    evaluate("LSTM (val)", yvl_seq, y_pred)
    plot_confusion("LSTM", yvl_seq, y_pred, ticker)

    # plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["loss"],     label="train")
    ax1.plot(history.history["val_loss"], label="val")
    ax1.set_title("Loss"); ax1.legend()
    ax2.plot(history.history["accuracy"],     label="train")
    ax2.plot(history.history["val_accuracy"], label="val")
    ax2.set_title("Accuracy"); ax2.legend()
    plt.suptitle(f"{ticker} – LSTM Training Curves")
    plt.tight_layout()
    fig.savefig(VIZ_DIR / f"{ticker}_LSTM_curves.png", dpi=120)
    plt.close(fig)

    model.save(str(MODEL_DIR / f"{ticker}_lstm.keras"))
    return model


# ── Ensemble ───────────────────────────────────────────────────────────────────
def ensemble_predict(models: list, X: np.ndarray,
                     weights: list | None = None) -> np.ndarray:
    """Soft-voting ensemble from a list of sklearn-compatible models."""
    if weights is None:
        weights = [1.0] * len(models)
    probs = np.zeros((X.shape[0], 3))
    for model, w in zip(models, weights):
        try:
            p = model.predict_proba(X)
            if p.shape[1] == 3:
                probs += w * p
        except Exception:
            pass
    return probs.argmax(axis=1)


# ── ROI backsim ────────────────────────────────────────────────────────────────
def roi_simulation(y_true_labels: pd.Series,
                   future_returns: pd.Series,
                   y_pred: np.ndarray,
                   transaction_cost: float = 0.001) -> dict:
    """
    Simple long-only backtest:
    - Invest 100% when model predicts UP (2)
    - Hold cash when SIDEWAYS or DOWN
    """
    strategy_returns = []
    buy_hold_returns = []

    for pred, actual_ret in zip(y_pred, future_returns):
        buy_hold_returns.append(actual_ret)
        if pred == 2:   # UP
            strategy_returns.append(actual_ret - transaction_cost)
        else:
            strategy_returns.append(0.0)

    strat = np.array(strategy_returns)
    bh    = np.array(buy_hold_returns)

    strat_cum  = (1 + strat).cumprod()[-1] - 1
    bh_cum     = (1 + bh).cumprod()[-1] - 1
    sharpe     = strat.mean() / (strat.std() + 1e-9) * np.sqrt(252)

    logger.info(f"\n  ROI Simulation:")
    logger.info(f"    Strategy cumulative return : {strat_cum*100:.2f}%")
    logger.info(f"    Buy & Hold cumulative      : {bh_cum*100:.2f}%")
    logger.info(f"    Annualised Sharpe          : {sharpe:.3f}")

    return {"strategy_roi": strat_cum, "buy_hold_roi": bh_cum,
            "sharpe": sharpe, "daily_returns": strat.tolist()}


# ── Main pipeline ──────────────────────────────────────────────────────────────
def train_all(tickers: list[str] | None = None) -> dict:
    if tickers is None:
        tickers = [p.stem.replace("_features", "")
                   for p in PROC_DIR.glob("*_features.csv")]

    all_results = {}

    for ticker in tickers:
        feat_path = PROC_DIR / f"{ticker}_features.csv"
        if not feat_path.exists():
            logger.warning(f"Processed file missing: {feat_path}")
            continue

        logger.info(f"\n{'#'*60}\n  Training models for: {ticker}\n{'#'*60}")
        df = pd.read_csv(feat_path, index_col="date", parse_dates=True)

        feature_cols = get_feature_cols(df)
        logger.info(f"  Features: {len(feature_cols)}")

        train_df, val_df, test_df = time_split(df)
        logger.info(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

        X_train = train_df[feature_cols].fillna(0)
        y_train = train_df["target"]
        X_val   = val_df[feature_cols].fillna(0)
        y_val   = val_df["target"]
        X_test  = test_df[feature_cols].fillna(0)
        y_test  = test_df["target"]

        ticker_results = {"ticker": ticker, "models": {}}

        # ── Train models ──────────────────────────────────────────────────────
        rf  = train_rf(X_train, y_train, X_val, y_val, ticker, feature_cols)
        xgbc = train_xgb(X_train, y_train, X_val, y_val, ticker)
        lgbc = train_lgb(X_train, y_train, X_val, y_val, ticker)
        lstm = train_lstm(X_train, y_train, X_val, y_val, ticker)

        # ── Test-set evaluation ───────────────────────────────────────────────
        tree_models = [rf, xgbc, lgbc]
        for model, name in zip(tree_models, ["RandomForest", "XGBoost", "LightGBM"]):
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)
            res    = evaluate(f"{name} TEST", y_test, y_pred, y_prob)
            plot_confusion(f"{name}_test", y_test, y_pred, ticker)
            roi    = roi_simulation(y_test, test_df["future_return"].fillna(0), y_pred)
            res["roi"] = roi
            ticker_results["models"][name] = res

        # Ensemble test
        ens_pred = ensemble_predict(tree_models, X_test,
                                     weights=[1.0, 1.5, 1.5])
        ens_res  = evaluate("Ensemble TEST", y_test, ens_pred)
        roi_ens  = roi_simulation(y_test, test_df["future_return"].fillna(0), ens_pred)
        ens_res["roi"] = roi_ens
        ticker_results["models"]["Ensemble"] = ens_res
        plot_confusion("Ensemble_test", y_test, ens_pred, ticker)

        all_results[ticker] = ticker_results

    # Save JSON summary
    summary_path = RESULT_DIR / "training_results.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nAll results saved → {summary_path}")

    return all_results


if __name__ == "__main__":
    results = train_all()
    print("\n\n── FINAL TEST ACCURACIES ──")
    for ticker, info in results.items():
        print(f"\n{ticker}:")
        for m_name, m_res in info["models"].items():
            print(f"  {m_name:15s}: Acc={m_res['accuracy']:.3f}  F1={m_res['f1']:.3f}")
