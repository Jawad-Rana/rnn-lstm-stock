"""
RNN vs LSTM — Apple (AAPL) Stock Price Prediction
Streamlit web app: compares a basic RNN and an LSTM trained on the same sequence dataset.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from model import WINDOW, SeqModel, count_params, metrics, predict_next, predict_prices

# ------------------------------------------------------------------
# Project details — paste each link here when it is ready ("" = coming soon)
# ------------------------------------------------------------------
PROJECT_TITLE = "RNN vs LSTM — Stock Price Prediction"
PROJECT_SUBTITLE = "Two recurrent neural networks, one dataset: which one predicts Apple's stock better?"
DEVELOPER = "Rana Jawad"
COURSE = "Deep Learning Project · Part B"
DATASET_URL = "https://drive.google.com/drive/folders/1ni4WQnasS9Pe1dXMoRxUVF658aZJuyGn"    # Google Drive folder with AAPL.csv
MODELS_URL = "https://drive.google.com/drive/folders/1QsriG1GSTMWANK6_ql56ydMet5NdMKVa"     # Google Drive folder with rnn_model.pth + lstm_model.pth
VIDEO_URL = ""      # YouTube presentation
REPORT_URL = "https://drive.google.com/file/d/1RV0KqJrxVdp_E1HWTO9in7r-x4CJ4eCW/view"     # project report
GITHUB_URL = "https://github.com/Jawad-Rana/rnn-lstm-stock"     # GitHub repository
LINKEDIN_URL = ""   # LinkedIn post

TICKER = "AAPL"
DATA_CSV = "data/AAPL.csv"
C_RNN, C_LSTM, C_ACT, C_NAIVE = "#f97316", "#0891b2", "#0f172a", "#94a3b8"

st.set_page_config(page_title="RNN vs LSTM · AAPL", page_icon="📈", layout="wide")

# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: 'Poppins', sans-serif; }
.block-container { padding-top: 3rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 34px 38px; color: #fff; margin-bottom: 22px;
  background: linear-gradient(135deg, #0f172a 0%, #312e81 50%, #0e7490 100%); box-shadow: 0 18px 40px rgba(15,23,42,.28); }
.hero::after { content: ""; position: absolute; right: -90px; top: -90px; width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle, rgba(249,115,22,.35), transparent 70%); }
.hero-grid { position: relative; z-index: 1; display: grid; grid-template-columns: 1.3fr 1fr; gap: 30px; align-items: center; }
@media (max-width: 900px) { .hero-grid { grid-template-columns: 1fr; } }
.tag { display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  padding: 5px 14px; border-radius: 999px; font-size: 12px; letter-spacing: .08em; text-transform: uppercase; }
.hero h1 { color: #fff; font-size: 36px; font-weight: 700; margin: 12px 0 6px; line-height: 1.18; }
.hero p { color: #cbd5e1; font-size: 15.5px; margin: 0; }
.chips { margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip { background: rgba(15,23,42,.45); border: 1px solid rgba(148,163,184,.35); padding: 6px 12px; border-radius: 10px;
  font-size: 13px; color: #e2e8f0; }
.res-panel { background: rgba(15,23,42,.55); border: 1px solid rgba(148,163,184,.28); border-radius: 18px; padding: 14px; }
.res-head { font-size: 12px; letter-spacing: .12em; text-transform: uppercase; color: #94a3b8; font-weight: 600; margin: 2px 4px 10px; }
.lt-wrap { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
section[data-testid="stSidebar"] .lt-wrap { grid-template-columns: 1fr; }
.lt { display: flex; align-items: center; gap: 10px; padding: 9px 12px; border-radius: 12px; text-decoration: none !important;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.1); border-left: 3px solid var(--ac);
  transition: background .15s, transform .15s; }
.lt:hover { background: rgba(255,255,255,.11); transform: translateX(3px); }
.lt.off { opacity: .55; pointer-events: none; }
.lt-ic { width: 32px; height: 32px; flex: none; border-radius: 9px; display: grid; place-items: center; background: rgba(255,255,255,.07); }
.lt-tx { display: flex; flex-direction: column; line-height: 1.2; min-width: 0; }
.lt-tx b { color: #f8fafc; font-size: 14px; font-weight: 600; }
.lt-tx small { color: #94a3b8; font-size: 11.5px; }
.lt-ar { margin-left: auto; color: var(--ac); font-weight: 600; }
.card { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px; box-shadow: 0 4px 14px rgba(15,23,42,.06);
  border-top: 4px solid var(--ac, #0891b2); height: 100%; }
.card .label { color: #64748b; font-size: 13px; font-weight: 500; }
.card .value { color: #0f172a; font-size: 27px; font-weight: 700; margin-top: 2px; }
.card .sub { font-size: 13px; margin-top: 2px; color: #64748b; }
.up { color: #16a34a !important; } .down { color: #dc2626 !important; }
.note { background: #fff7ed; border: 1px solid #fed7aa; border-radius: 14px; padding: 14px 16px; color: #7c2d12; font-size: 14px; }
.explain { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 18px 20px; height: 100%; }
.explain h4 { margin: 0 0 8px; }
section[data-testid="stSidebar"] { background: #0f172a; }
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb] * { color: #0f172a !important; -webkit-text-fill-color: #0f172a !important; }
section[data-testid="stSidebar"] .side-card { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12);
  border-radius: 12px; padding: 10px 13px; font-size: 13px; margin-bottom: 9px; }
.footer { text-align: center; color: #64748b; font-size: 13px; margin-top: 40px; padding-top: 18px; border-top: 1px solid #e2e8f0; }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Link tiles
# ------------------------------------------------------------------
_ICON = {
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "cube": '<path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>',
    "play": '<rect x="2" y="5" width="20" height="14" rx="4"/><path d="M10 9l5 3-5 3z"/>',
    "doc": '<path d="M6 2h9l5 5v15H6z"/><path d="M14 2v6h6M9 13h8M9 17h8"/>',
    "code": '<path d="M8 6 2 12l6 6M16 6l6 6-6 6"/>',
    "share": '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/>'
             '<path d="M8.6 13.5l6.8 4M15.4 6.5l-6.8 4"/>',
}
LINKS = [  # (title, subtitle, url, icon, accent)
    ("Dataset", "AAPL.csv · Google Drive", DATASET_URL, "folder", "#22d3ee"),
    ("Trained Models", "rnn + lstm .pth", MODELS_URL, "cube", "#a78bfa"),
    ("Demo Video", "Watch on YouTube", VIDEO_URL, "play", "#f87171"),
    ("Report", "Full project report", REPORT_URL, "doc", "#facc15"),
    ("GitHub", "Source code", GITHUB_URL, "code", "#e2e8f0"),
    ("LinkedIn Post", "Project announcement", LINKEDIN_URL, "share", "#60a5fa"),
]


def link_tiles():
    tiles = []
    for title, sub, url, icon, color in LINKS:
        svg = (f'<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="{color}" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{_ICON[icon]}</svg>')
        live = bool(url)
        tiles.append(
            f'<a class="lt{"" if live else " off"}" href="{url or "#"}" target="_blank" rel="noopener" style="--ac:{color}">'
            f'<span class="lt-ic">{svg}</span><span class="lt-tx"><b>{title}</b>'
            f'<small>{sub if live else "Coming soon"}</small></span><span class="lt-ar">{"↗" if live else ""}</span></a>'
        )
    return '<div class="lt-wrap">' + "".join(tiles) + "</div>"


def card(col, label, value, sub="", accent="#0891b2", sub_cls=""):
    col.markdown(f'<div class="card" style="--ac:{accent}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="sub {sub_cls}">{sub}</div></div>',
                 unsafe_allow_html=True)


# ------------------------------------------------------------------
# Data + models
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading RNN and LSTM…")
def load_models():
    models = {}
    for cell in ("rnn", "lstm"):
        m = SeqModel(cell)
        m.load_state_dict(torch.load(f"models/{cell}_model.pth", map_location="cpu"))
        m.eval()
        models[cell] = m
    return models


@st.cache_data(ttl=3600, show_spinner="Fetching latest prices…")
def load_prices(ticker, live):
    if live:
        try:
            import yfinance as yf
            d = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.reset_index()[["Date", "Close"]].dropna()
            if len(d) > WINDOW + 30:
                d["Date"] = pd.to_datetime(d["Date"]).dt.tz_localize(None)
                return d, f"Live · Yahoo Finance (last close {d['Date'].iloc[-1]:%d %b %Y})"
        except Exception:
            pass
    d = pd.read_csv(DATA_CSV, parse_dates=["Date"])
    return d, f"Saved dataset (AAPL.csv, up to {d['Date'].iloc[-1]:%d %b %Y})"


@st.cache_data
def load_results():
    with open("results/metrics.json") as f:
        m = json.load(f)
    preds = pd.read_csv("results/predictions.csv", parse_dates=["Date"])
    hist = pd.read_csv("results/history.csv")
    grad = pd.read_csv("results/gradient_flow.csv")
    sweep = pd.read_csv("results/window_sweep.csv") if os.path.exists("results/window_sweep.csv") else None
    vol, volp = None, None
    if os.path.exists("results/volatility.json"):
        with open("results/volatility.json") as f:
            vol = json.load(f)
        volp = pd.read_csv("results/volatility_predictions.csv", parse_dates=["Date"])
    return m, preds, hist, grad, sweep, vol, volp


def style_fig(fig, h=420):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      legend=dict(orientation="h", y=-0.12, yanchor="top", x=0), hovermode="x unified",
                      font=dict(family="Poppins, sans-serif", color="#0f172a"))
    if fig.layout.xaxis.title.text:
        fig.update_layout(legend=dict(y=-0.24))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eef2f7")
    return fig


models = load_models()
M, PREDS, HIST, GRAD, SWEEP, VOL, VOLP = load_results()

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📈 Control Panel")
    ticker = st.selectbox("Stock", ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA"],
                          help="Both models were trained on AAPL. Other stocks show how well they generalise.")
    live = st.toggle("Use live prices", value=True, help="Off = use the saved AAPL dataset from training.")
    days = st.slider("Days shown on chart", 60, 400, 150, 10)
    st.markdown("---")
    st.markdown("### 🧠 Models")
    st.markdown(
        f"""
<div class="side-card"><b>Input</b><br>Last {WINDOW} daily closing prices</div>
<div class="side-card"><b>Output</b><br>Next day's closing price</div>
<div class="side-card"><b>RNN</b><br>2 × SimpleRNN(64) · {count_params(models['rnn']):,} params</div>
<div class="side-card"><b>LSTM</b><br>2 × LSTM(64) · {count_params(models['lstm']):,} params</div>
<div class="side-card"><b>Framework</b><br>PyTorch · trained with identical settings</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("### 🔗 Project Links")
    st.markdown(link_tiles(), unsafe_allow_html=True)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero"><div class="hero-grid">
<div>
<span class="tag">Deep Learning · Sequence Models</span>
<h1>{PROJECT_TITLE}</h1>
<p>{PROJECT_SUBTITLE}</p>
<div class="chips"><span class="chip">🔁 Basic RNN</span><span class="chip">🧠 LSTM</span>
<span class="chip">🍎 AAPL · {M['setup']['rows']:,} trading days</span><span class="chip">🔥 PyTorch</span></div>
</div>
<div class="res-panel"><div class="res-head">Project Resources</div>{link_tiles()}</div>
</div></div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["🔮 Live Forecast", "⚔️ RNN vs LSTM Results", "📘 How it works"])

# ------------------------------------------------------------------
# Tab 1: live forecast
# ------------------------------------------------------------------
with tab1:
    use_live = live or ticker != TICKER
    df, source = load_prices(ticker, use_live)
    if ticker != TICKER and source.startswith("Saved"):
        st.warning(f"Could not download {ticker} right now, showing the saved AAPL data instead.")
        ticker = TICKER
    st.caption(f"Data source: {source}")
    prices = df["Close"].to_numpy(dtype=float)
    last, prev_close = prices[-1], prices[-2]
    nxt = {k: predict_next(m, prices[-WINDOW:]) for k, m in models.items()}

    c1, c2, c3 = st.columns(3)
    chg = (last / prev_close - 1) * 100
    card(c1, f"💵 {ticker} last close", f"${last:,.2f}", f"{chg:+.2f}% vs previous day", C_ACT,
         "up" if chg >= 0 else "down")
    for col, k, color in ((c2, "rnn", C_RNN), (c3, "lstm", C_LSTM)):
        d = (nxt[k] / last - 1) * 100
        card(col, f"{'🔁' if k == 'rnn' else '🧠'} {k.upper()} forecast · next day", f"${nxt[k]:,.2f}",
             f"{'▲' if d >= 0 else '▼'} {d:+.2f}%", color, "up" if d >= 0 else "down")
    st.write("")

    view = df.tail(days + WINDOW).reset_index(drop=True)
    vp = view["Close"].to_numpy(dtype=float)
    dates = view["Date"].iloc[WINDOW:]
    fig = go.Figure()
    fig.add_scatter(x=dates, y=vp[WINDOW:], name="Actual", line=dict(color=C_ACT, width=2))
    for k, color in (("rnn", C_RNN), ("lstm", C_LSTM)):
        fig.add_scatter(x=dates, y=predict_prices(models[k], vp), name=f"{k.upper()} (1-day ahead)",
                        line=dict(color=color, width=1.4))
    next_day = view["Date"].iloc[-1] + pd.offsets.BDay(1)
    for k, color in (("rnn", C_RNN), ("lstm", C_LSTM)):
        fig.add_scatter(x=[view["Date"].iloc[-1], next_day], y=[last, nxt[k]], mode="lines+markers",
                        line=dict(color=color, dash="dot", width=2), marker=dict(size=[0, 10]),
                        name=f"{k.upper()} forecast", showlegend=False)
    fig.update_layout(title=f"{ticker}: actual price vs each model's next-day prediction")
    st.plotly_chart(style_fig(fig, 460), width="stretch")

    a = vp[WINDOW:]
    rows = []
    for k in ("rnn", "lstm"):
        mm = metrics(a[1:], predict_prices(models[k], vp)[1:], a[:-1])
        rows.append({"Model": k.upper(), "RMSE ($)": mm["RMSE"], "MAE ($)": mm["MAE"], "MAPE (%)": mm["MAPE"],
                     "Direction correct (%)": mm["Direction"]})
    st.markdown(f"**Accuracy on the {days} days shown above**")
    st.dataframe(pd.DataFrame(rows).style.format(precision=2), hide_index=True, width="stretch")
    st.markdown('<div class="note">⚠️ Educational project — not financial advice. Daily stock moves are close to '
                'random, so no model can reliably predict them.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tab 2: results on the held-out test set
# ------------------------------------------------------------------
with tab2:
    s = M["setup"]
    st.markdown(f"Both models were trained on **{s['data_start']} → {s['test_start']}** and tested on "
                f"**{s['test_samples']} unseen trading days ({s['test_start']} → {s['test_end']})**.")
    r, l, n = M["rnn"], M["lstm"], M["naive"]
    c = st.columns(4)
    best = "LSTM" if l["RMSE"] < r["RMSE"] else "RNN"
    card(c[0], "🏆 Lower test error", best, f"by ${abs(r['RMSE'] - l['RMSE']):.2f} RMSE (very small)",
         C_LSTM if best == "LSTM" else C_RNN)
    card(c[1], "📏 RMSE · RNN vs LSTM", f"${r['RMSE']:.2f} / ${l['RMSE']:.2f}", "average error in dollars", "#a78bfa")
    card(c[2], "🎯 MAPE · RNN vs LSTM", f"{r['MAPE']:.2f}% / {l['MAPE']:.2f}%", "average % error", "#22c55e")
    card(c[3], "⏱️ Training time", f"{r['train_seconds']:.0f}s / {l['train_seconds']:.0f}s",
         f"params {r['params']:,} / {l['params']:,}", "#f43f5e")
    st.write("")

    table = pd.DataFrame([
        {"Model": "Basic RNN", "RMSE ($)": r["RMSE"], "MAE ($)": r["MAE"], "MAPE (%)": r["MAPE"], "R²": r["R2"],
         "Direction (%)": r["Direction"], "Parameters": r["params"], "Best epoch": r["best_epoch"]},
        {"Model": "LSTM", "RMSE ($)": l["RMSE"], "MAE ($)": l["MAE"], "MAPE (%)": l["MAPE"], "R²": l["R2"],
         "Direction (%)": l["Direction"], "Parameters": l["params"], "Best epoch": l["best_epoch"]},
        {"Model": "Naive baseline (tomorrow = today)", "RMSE ($)": n["RMSE"], "MAE ($)": n["MAE"],
         "MAPE (%)": n["MAPE"], "R²": n["R2"], "Direction (%)": np.nan, "Parameters": 0, "Best epoch": np.nan},
    ])
    st.dataframe(table.style.format({"RMSE ($)": "{:.2f}", "MAE ($)": "{:.2f}", "MAPE (%)": "{:.2f}",
                                     "R²": "{:.4f}", "Direction (%)": "{:.1f}", "Parameters": "{:,}",
                                     "Best epoch": "{:.0f}"}, na_rep="—"),
                 hide_index=True, width="stretch")

    fig = go.Figure()
    fig.add_scatter(x=PREDS.Date, y=PREDS.Actual, name="Actual", line=dict(color=C_ACT, width=2))
    fig.add_scatter(x=PREDS.Date, y=PREDS.RNN, name="RNN", line=dict(color=C_RNN, width=1.2))
    fig.add_scatter(x=PREDS.Date, y=PREDS.LSTM, name="LSTM", line=dict(color=C_LSTM, width=1.2))
    fig.update_layout(title="Test set: next-day predictions vs actual price")
    st.plotly_chart(style_fig(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for mdl, color in (("RNN", C_RNN), ("LSTM", C_LSTM)):
            h = HIST[HIST.model == mdl]
            fig.add_scatter(x=h.epoch, y=h.train_loss, name=f"{mdl} train", line=dict(color=color))
            fig.add_scatter(x=h.epoch, y=h.val_loss, name=f"{mdl} validation", line=dict(color=color, dash="dash"))
        fig.update_layout(title="Training & validation loss (MSE)", xaxis_title="epoch")
        fig.update_yaxes(type="log")
        st.plotly_chart(style_fig(fig, 380), width="stretch")
    with right:
        fig = go.Figure()
        fig.add_scatter(x=GRAD.days_ago, y=GRAD.rnn, name="RNN", line=dict(color=C_RNN, width=2.5))
        fig.add_scatter(x=GRAD.days_ago, y=GRAD.lstm, name="LSTM", line=dict(color=C_LSTM, width=2.5))
        fig.update_layout(title="Gradient flow: influence of each past day", xaxis_title="days before prediction",
                          yaxis_title="relative gradient (log scale)")
        fig.update_xaxes(autorange="reversed")
        fig.update_yaxes(type="log", exponentformat="power")
        st.plotly_chart(style_fig(fig, 380), width="stretch")

    if SWEEP is not None:
        fig = go.Figure()
        for mdl, color in (("RNN", C_RNN), ("LSTM", C_LSTM)):
            sw = SWEEP[SWEEP.model == mdl]
            fig.add_scatter(x=sw.window.astype(str) + " days", y=sw.RMSE_mean, name=mdl, mode="lines+markers",
                            line=dict(color=color, width=2), marker=dict(size=11),
                            error_y=dict(type="data", array=sw.RMSE_std, visible=True))
        fig.add_hline(y=n["RMSE"], line_dash="dot", line_color=C_NAIVE, annotation_text="naive baseline",
                      annotation_position="top left")
        fig.update_layout(title="Does a longer input window help? (mean of 3 runs, bar = spread)",
                          yaxis_title="test RMSE ($)", xaxis_title="input window", hovermode="x")
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    if VOL is not None:
        st.markdown("---")
        st.markdown("### 🌪️ Experiment 2 — forecasting risk (volatility) on the same AAPL data")
        st.markdown("Next-day price is almost a random walk, so both models end up close to *tomorrow = today*. "
                    "To see what the architectures can learn when the data **does** have a pattern, both models "
                    "were retrained (same layers and settings) to predict **how much AAPL will move over the next "
                    "5 days** from the last 60 daily returns. Volatility comes in clusters, so it is learnable.")
        vm = {row["model"]: row for row in VOL["models"]}
        vb = VOL["baselines"]
        vt = pd.DataFrame([
            {"Model": "Basic RNN (3 runs)", "RMSE": vm["RNN"]["RMSE_mean"], "± spread": vm["RNN"]["RMSE_std"],
             "MAE": vm["RNN"]["MAE_mean"], "Correlation": vm["RNN"]["Corr_mean"]},
            {"Model": "LSTM (3 runs)", "RMSE": vm["LSTM"]["RMSE_mean"], "± spread": vm["LSTM"]["RMSE_std"],
             "MAE": vm["LSTM"]["MAE_mean"], "Correlation": vm["LSTM"]["Corr_mean"]},
            *[{"Model": f"Baseline: {k}", "RMSE": v["RMSE"], "± spread": np.nan, "MAE": v["MAE"],
               "Correlation": np.nan if v["Corr"] is None else v["Corr"]} for k, v in vb.items()],
        ])
        st.dataframe(vt.style.format({"RMSE": "{:.3f}", "± spread": "{:.4f}", "MAE": "{:.3f}",
                                      "Correlation": "{:.3f}"}, na_rep="—"), hide_index=True, width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=VOLP.Date, y=VOLP.Actual, name="Actual", line=dict(color="#cbd5e1", width=1))
        fig.add_scatter(x=VOLP.Date, y=VOLP.RNN, name="RNN", line=dict(color=C_RNN, width=1.5))
        fig.add_scatter(x=VOLP.Date, y=VOLP.LSTM, name="LSTM", line=dict(color=C_LSTM, width=1.5))
        fig.update_layout(title="Next-5-day volatility: actual vs predicted (test set)", yaxis_title="daily move (%)")
        st.plotly_chart(style_fig(fig, 380), width="stretch")

# ------------------------------------------------------------------
# Tab 3: explanation
# ------------------------------------------------------------------
with tab3:
    a, b = st.columns(2)
    a.markdown(
        """<div class="explain"><h4>🔁 Basic RNN</h4>
A recurrent network reads the 60 days one at a time and keeps a <b>hidden state</b> — a short memory — that it
updates at every step: <code>h<sub>t</sub> = tanh(W·x<sub>t</sub> + U·h<sub>t-1</sub> + b)</code>.<br><br>
<b>Problem:</b> during training the error signal is multiplied by the same weights at every step, so it shrinks
quickly (the <i>vanishing gradient</i>). Old days stop influencing learning — the RNN has a short memory.</div>""",
        unsafe_allow_html=True)
    b.markdown(
        """<div class="explain"><h4>🧠 LSTM (Long Short-Term Memory)</h4>
An LSTM adds a <b>cell state</b> — a memory line that runs through the whole sequence — and three <b>gates</b>:
<ul><li><b>Forget gate</b>: what to erase from memory</li><li><b>Input gate</b>: what new information to store</li>
<li><b>Output gate</b>: what to pass on</li></ul>
Because the cell state is updated by <i>addition</i>, gradients survive over many steps — so it can use
longer history. The price: ~4× more parameters and slower steps.</div>""",
        unsafe_allow_html=True)
    st.write("")
    st.markdown("#### Pipeline")
    st.markdown(
        f"""
1. **Data** — {M['setup']['rows']:,} daily adjusted closing prices of Apple (AAPL) from Yahoo Finance,
   {M['setup']['data_start']} to {M['setup']['data_end']}.
2. **Windows** — every sample is {WINDOW} consecutive days → the model predicts day {WINDOW + 1}.
3. **Window normalisation** — each window is divided by its last price, so the model learns *relative* moves.
   This matters because AAPL rose from ~$24 to ~$350; plain min-max scaling would push test prices outside the
   training range.
4. **Chronological split** — 70 % train, 10 % validation, 20 % test. No shuffling across time, so the test set is
   truly "the future".
5. **Identical training** — same layers (2 × 64 units), dropout 0.2, Adam (lr 0.001), batch 32, MSE loss,
   early stopping on validation loss, same random seed. The only difference is the recurrent cell.
6. **Evaluation** — RMSE, MAE, MAPE, R² and direction accuracy on the test set, compared with a naive
   "tomorrow = today" baseline.
"""
    )

st.markdown(f'<div class="footer">{PROJECT_TITLE} · {COURSE} · Developed by <b>{DEVELOPER}</b></div>',
            unsafe_allow_html=True)
