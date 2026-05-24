"""
app.py  –  Streamlit Dashboard for Crypto Price Trend Prediction
"""

import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR  = Path(__file__).resolve().parent
PROC_DIR  = BASE_DIR / "data" / "processed"
RAW_DIR   = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models" / "saved"
RES_DIR   = BASE_DIR / "results"
VIZ_DIR   = BASE_DIR / "visualizations"
sys.path.insert(0, str(BASE_DIR / "src"))

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CryptoSight AI – Price Trend Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0d0f1a; }
section[data-testid="stSidebar"] { background: #111320; border-right: 1px solid #1e2235; }

.metric-card {
    background: linear-gradient(135deg, #1a1e35 0%, #12152a 100%);
    border: 1px solid #2a2f4a;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    transition: transform .2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-val  { font-size: 2.2rem; font-weight: 900; margin: 4px 0; }
.metric-lbl  { font-size: .8rem;  color: #8892b0; letter-spacing: 1px; text-transform: uppercase; }

.signal-up   { color: #00e5a0; }
.signal-down { color: #ff4b6b; }
.signal-side { color: #ffd166; }

.section-header {
    font-size: 1.3rem; font-weight: 700;
    color: #c9d1f0;
    border-left: 4px solid #7c6af5;
    padding-left: 12px;
    margin: 28px 0 16px;
}
.stButton>button {
    background: linear-gradient(135deg,#7c6af5,#5e9ef5);
    color: white; border: none; border-radius: 10px;
    font-weight: 600; padding: 10px 28px;
    transition: opacity .2s;
}
.stButton>button:hover { opacity: .85; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
TICKERS = ["BTC","ETH","BNB","SOL","XRP"]
LABEL_MAP = {0:"DOWN ↓", 1:"SIDEWAYS →", 2:"UP ↑"}
COLOUR    = {"DOWN ↓":"#ff4b6b", "SIDEWAYS →":"#ffd166", "UP ↑":"#00e5a0"}

@st.cache_data(show_spinner=False)
def load_processed(ticker):
    p = PROC_DIR / f"{ticker}_features.csv"
    if p.exists():
        return pd.read_csv(p, index_col="date", parse_dates=True)
    return None

@st.cache_data(show_spinner=False)
def load_raw(ticker):
    p = RAW_DIR / f"{ticker}.csv"
    if p.exists():
        return pd.read_csv(p, index_col="date", parse_dates=True)
    return None

@st.cache_data(show_spinner=False)
def load_results():
    p = RES_DIR / "training_results.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}

def model_available(ticker, mtype):
    suffixes = {"rf":"_rf.pkl","lgb":"_lgb.pkl","xgb":"_xgb.json"}
    return (MODEL_DIR / f"{ticker}{suffixes[mtype]}").exists()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔮 CryptoSight AI")
    st.markdown("---")
    ticker = st.selectbox("Cryptocurrency", TICKERS)
    model_type = st.selectbox("Model", ["lgb","xgb","rf"],
                               format_func=lambda x:{"lgb":"LightGBM","xgb":"XGBoost","rf":"Random Forest"}[x])
    horizon = st.selectbox("Prediction Horizon", [1,7,30],
                            format_func=lambda x: f"{x} day{'s' if x>1 else ''}")
    threshold = st.slider("Trend Threshold (%)", 1, 5, 2) / 100
    st.markdown("---")
    run_predict = st.button("🚀 Run Prediction")
    st.markdown("---")
    st.caption("Data: CoinGecko · Yahoo Finance\nModels: RF · XGB · LGB · LSTM")

# ── Title ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<h1 style='background:linear-gradient(135deg,#7c6af5,#5e9ef5);
-webkit-background-clip:text;-webkit-text-fill-color:transparent;
font-size:2.6rem;font-weight:900;margin-bottom:4px'>
📈 CryptoSight AI
</h1>
<p style='color:#8892b0;margin-top:0'>
Machine Learning · Price Trend Prediction · {ticker}/USD
</p>
""", unsafe_allow_html=True)

df = load_processed(ticker)
df_raw = load_raw(ticker)

if df is None:
    st.warning(f"⚠️ No processed data found for **{ticker}**. Run `data_collector.py` then `feature_engineer.py` first.")
    st.stop()

# ── Top KPI cards ──────────────────────────────────────────────────────────────
latest = df.iloc[-1]
price_chg = df["close"].pct_change(1).iloc[-1] * 100
vol_ratio = df["vol_ratio_7"].iloc[-1] if "vol_ratio_7" in df.columns else 1.0
rsi_val   = df["rsi_14"].iloc[-1] if "rsi_14" in df.columns else 50

c1,c2,c3,c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="metric-card">
    <div class="metric-lbl">{ticker} Price (USD)</div>
    <div class="metric-val" style="color:#c9d1f0">${latest['close']:,.2f}</div>
    <div style="color:{'#00e5a0' if price_chg>=0 else '#ff4b6b'};font-size:.9rem">
    {'▲' if price_chg>=0 else '▼'} {abs(price_chg):.2f}% 24h</div>
    </div>""", unsafe_allow_html=True)
with c2:
    rsi_color = "#00e5a0" if rsi_val < 70 else "#ff4b6b"
    st.markdown(f"""<div class="metric-card">
    <div class="metric-lbl">RSI (14)</div>
    <div class="metric-val" style="color:{rsi_color}">{rsi_val:.1f}</div>
    <div style="color:#8892b0;font-size:.9rem">{'Overbought' if rsi_val>70 else 'Oversold' if rsi_val<30 else 'Neutral'}</div>
    </div>""", unsafe_allow_html=True)
with c3:
    vol_color = "#00e5a0" if vol_ratio > 1.2 else "#8892b0"
    st.markdown(f"""<div class="metric-card">
    <div class="metric-lbl">Volume Ratio (7d)</div>
    <div class="metric-val" style="color:{vol_color}">{vol_ratio:.2f}x</div>
    <div style="color:#8892b0;font-size:.9rem">vs 7-day avg</div>
    </div>""", unsafe_allow_html=True)
with c4:
    bb_pct = df["bb_pct"].iloc[-1] if "bb_pct" in df.columns else 0.5
    bb_color = "#ff4b6b" if bb_pct > 0.85 else "#00e5a0" if bb_pct < 0.15 else "#ffd166"
    st.markdown(f"""<div class="metric-card">
    <div class="metric-lbl">Bollinger %B</div>
    <div class="metric-val" style="color:{bb_color}">{bb_pct:.2f}</div>
    <div style="color:#8892b0;font-size:.9rem">{'Upper Band' if bb_pct>0.85 else 'Lower Band' if bb_pct<0.15 else 'Mid Band'}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Price Chart ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Price Chart with Indicators</div>', unsafe_allow_html=True)

days_back = st.slider("Days to display", 60, min(730, len(df)), 180)
chart_df  = df.tail(days_back)

fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                    row_heights=[0.55, 0.25, 0.20],
                    vertical_spacing=0.04)

# Candlestick
fig.add_trace(go.Candlestick(
    x=chart_df.index, open=chart_df["open"],
    high=chart_df["high"], low=chart_df["low"], close=chart_df["close"],
    name=ticker, increasing_line_color="#00e5a0", decreasing_line_color="#ff4b6b",
), row=1, col=1)

# Bollinger
for col_n, dash, name in [("bb_upper","dot","BB Upper"),("bb_mid","dash","BB Mid"),("bb_lower","dot","BB Lower")]:
    if col_n in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df[col_n],
                                  line=dict(dash=dash, color="#7c6af5", width=1),
                                  name=name, opacity=0.7), row=1, col=1)

# SMA lines
for w, color in [(50,"#ffd166"),(200,"#ff9f43")]:
    col = f"sma_{w}"
    if col in chart_df.columns:
        fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df[col],
                                  line=dict(color=color, width=1.5),
                                  name=f"SMA {w}"), row=1, col=1)

# RSI
if "rsi_14" in chart_df.columns:
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["rsi_14"],
                              line=dict(color="#5e9ef5", width=1.5),
                              name="RSI 14"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ff4b6b", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00e5a0", row=2, col=1)
    fig.add_hline(y=50, line_dash="dash", line_color="#8892b0", opacity=0.4, row=2, col=1)

# MACD
if "macd" in chart_df.columns:
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["macd"],
                              line=dict(color="#00e5a0"), name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["macd_signal"],
                              line=dict(color="#ff4b6b"), name="Signal"), row=3, col=1)
    colors = ["#00e5a0" if v >= 0 else "#ff4b6b" for v in chart_df["macd_hist"]]
    fig.add_trace(go.Bar(x=chart_df.index, y=chart_df["macd_hist"],
                          marker_color=colors, name="Histogram", opacity=0.6), row=3, col=1)

fig.update_layout(
    template="plotly_dark", paper_bgcolor="#0d0f1a", plot_bgcolor="#0d0f1a",
    height=650, showlegend=True, xaxis_rangeslider_visible=False,
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    margin=dict(l=10, r=10, t=10, b=10),
)
fig.update_yaxes(title_text=f"{ticker} (USD)", row=1, col=1)
fig.update_yaxes(title_text="RSI",  row=2, col=1, range=[0,100])
fig.update_yaxes(title_text="MACD", row=3, col=1)
st.plotly_chart(fig, use_container_width=True)

# ── Live Prediction ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🤖 ML Prediction</div>', unsafe_allow_html=True)

if run_predict or True:
    if model_available(ticker, model_type):
        try:
            from predict import predict_batch, predict_latest
            with st.spinner("Running inference…"):
                preds = predict_batch(ticker, model_type=model_type)
                latest_pred = predict_latest(ticker, model_type=model_type)

            sig   = latest_pred["label"]
            conf  = latest_pred["confidence"]
            color = COLOUR.get(sig, "#c9d1f0")

            pc1,pc2,pc3 = st.columns([1,1,1])
            with pc1:
                st.markdown(f"""<div class="metric-card" style="border-color:{color}40">
                <div class="metric-lbl">Signal ({horizon}d ahead)</div>
                <div class="metric-val" style="color:{color}">{sig}</div>
                <div style="color:#8892b0">{latest_pred['date']}</div>
                </div>""", unsafe_allow_html=True)
            with pc2:
                st.markdown(f"""<div class="metric-card">
                <div class="metric-lbl">Confidence</div>
                <div class="metric-val" style="color:#7c6af5">{conf*100:.1f}%</div>
                <div style="color:#8892b0">{'High ✓' if conf>=0.5 else 'Low – caution'}</div>
                </div>""", unsafe_allow_html=True)
            with pc3:
                up_p  = latest_pred['prob_up']
                dn_p  = latest_pred['prob_down']
                sd_p  = latest_pred['prob_side']
                st.markdown(f"""<div class="metric-card">
                <div class="metric-lbl">Class Probabilities</div>
                <div style="font-size:.95rem;margin-top:8px">
                  <span style="color:#00e5a0">UP: {up_p*100:.1f}%</span> &nbsp;
                  <span style="color:#ffd166">SIDE: {sd_p*100:.1f}%</span> &nbsp;
                  <span style="color:#ff4b6b">DOWN: {dn_p*100:.1f}%</span>
                </div>
                </div>""", unsafe_allow_html=True)

            # Prediction overlay chart
            st.markdown("##### Prediction Signals on Price")
            pred_chart = preds.tail(days_back).copy()
            pred_chart["date"] = pred_chart.index
            up_pts   = pred_chart[pred_chart["prediction"] == 2]
            down_pts = pred_chart[pred_chart["prediction"] == 0]

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=pred_chart.index, y=pred_chart["close"],
                                       line=dict(color="#7c6af5", width=1.5), name="Close"))
            fig2.add_trace(go.Scatter(x=up_pts.index, y=up_pts["close"],
                                       mode="markers", marker=dict(color="#00e5a0", size=7, symbol="triangle-up"),
                                       name="Predicted UP"))
            fig2.add_trace(go.Scatter(x=down_pts.index, y=down_pts["close"],
                                       mode="markers", marker=dict(color="#ff4b6b", size=7, symbol="triangle-down"),
                                       name="Predicted DOWN"))
            fig2.update_layout(template="plotly_dark", paper_bgcolor="#0d0f1a",
                                plot_bgcolor="#0d0f1a", height=320,
                                margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig2, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}. Train models first using `train_models.py`.")
    else:
        st.info(f"🔧 No trained **{model_type.upper()}** model found for **{ticker}**. Run `python src/train_models.py` first.")

# ── Model Performance ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🏆 Model Performance Comparison</div>', unsafe_allow_html=True)
results = load_results()

if results and ticker in results:
    models_info = results[ticker]["models"]
    rows = []
    for m_name, m_data in models_info.items():
        rows.append({
            "Model": m_name,
            "Accuracy": f"{m_data['accuracy']*100:.2f}%",
            "F1 Score": f"{m_data['f1']*100:.2f}%",
            "Precision": f"{m_data['precision']*100:.2f}%",
            "Recall": f"{m_data['recall']*100:.2f}%",
            "Strategy ROI": f"{m_data.get('roi',{}).get('strategy_roi',0)*100:.2f}%",
            "Buy&Hold ROI": f"{m_data.get('roi',{}).get('buy_hold_roi',0)*100:.2f}%",
        })
    perf_df = pd.DataFrame(rows)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    # Bar chart comparison
    acc_vals = [float(r["Accuracy"].rstrip("%")) for r in rows]
    f1_vals  = [float(r["F1 Score"].rstrip("%")) for r in rows]
    names    = [r["Model"] for r in rows]

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(name="Accuracy", x=names, y=acc_vals,
                           marker_color="#7c6af5"))
    fig3.add_trace(go.Bar(name="F1 Score", x=names, y=f1_vals,
                           marker_color="#5e9ef5"))
    fig3.add_hline(y=55, line_dash="dot", line_color="#ffd166",
                   annotation_text="Target 55%", annotation_position="right")
    fig3.update_layout(
        template="plotly_dark", paper_bgcolor="#0d0f1a",
        plot_bgcolor="#0d0f1a", barmode="group", height=340,
        yaxis_title="Score (%)", margin=dict(l=10,r=10,t=30,b=10),
        title=dict(text=f"{ticker} – Model Comparison (Test Set)", font=dict(size=14)),
    )
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Train models first to see performance metrics here.")

# ── Feature Importance ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔬 Feature Importance</div>', unsafe_allow_html=True)
fi_imgs = list(VIZ_DIR.glob(f"{ticker}_*_importance.png"))
if fi_imgs:
    cols = st.columns(min(len(fi_imgs), 2))
    for i, img_path in enumerate(fi_imgs[:4]):
        with cols[i % 2]:
            st.image(str(img_path), caption=img_path.stem, use_column_width=True)
else:
    st.info("Feature importance plots will appear here after training.")

# ── Confusion Matrices ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📉 Confusion Matrices</div>', unsafe_allow_html=True)
cm_imgs = list(VIZ_DIR.glob(f"{ticker}_*_test_cm.png"))
if cm_imgs:
    cols = st.columns(min(len(cm_imgs), 3))
    for i, img_path in enumerate(cm_imgs[:6]):
        with cols[i % 3]:
            st.image(str(img_path), caption=img_path.stem, use_column_width=True)
else:
    st.info("Confusion matrices will appear here after training.")

# ── Data Explorer ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🗂️ Data Explorer</div>', unsafe_allow_html=True)
with st.expander("View processed feature data", expanded=False):
    display_cols = ["close","rsi_14","macd","bb_pct","atr_pct",
                    "vol_ratio_7","return_1d","return_7d","target"]
    available = [c for c in display_cols if c in df.columns]
    st.dataframe(df[available].tail(100).style.format({
        c: "{:.4f}" for c in available if c != "target"
    }), use_container_width=True)

    # Distribution of target
    if "target" in df.columns:
        dist = df["target"].value_counts().sort_index()
        dist.index = ["DOWN","SIDEWAYS","UP"]
        fig4 = px.pie(values=dist.values, names=dist.index,
                      color_discrete_sequence=["#ff4b6b","#ffd166","#00e5a0"],
                      title="Target Class Distribution")
        fig4.update_layout(template="plotly_dark", paper_bgcolor="#0d0f1a",
                            plot_bgcolor="#0d0f1a", height=280,
                            margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig4, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<br><hr style='border-color:#1e2235'>
<p style='text-align:center;color:#3a4060;font-size:.8rem'>
CryptoSight AI · For educational purposes only · Not financial advice
</p>
""", unsafe_allow_html=True)
