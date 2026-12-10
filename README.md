# RNN vs LSTM — Apple (AAPL) Stock Price Prediction

**Deep Learning Project · Part B** — a basic RNN and an LSTM trained on the **same sequence dataset** with **identical settings**, then compared.

🔗 **Live demo:** [rana-rnn-vs-lstm.streamlit.app](https://rana-rnn-vs-lstm.streamlit.app/) · 📄 **Report:** [PDF](https://drive.google.com/file/d/1RV0KqJrxVdp_E1HWTO9in7r-x4CJ4eCW/view) · 📁 **Dataset:** [Google Drive](https://drive.google.com/drive/folders/1ni4WQnasS9Pe1dXMoRxUVF658aZJuyGn) · 🧠 **Models:** [Google Drive](https://drive.google.com/drive/folders/1QsriG1GSTMWANK6_ql56ydMet5NdMKVa) · 🎥 **Video:** _coming soon_ · 💼 **LinkedIn:** _coming soon_

![Test predictions](results/03_test_predictions.png)

## Task
Given the last **60 daily closing prices** of Apple (AAPL), predict the **next day's closing price**.

| | |
|---|---|
| Data | 2,995 trading days of AAPL adjusted close, Yahoo Finance, 2 Jan 2015 → 30 Nov 2026 ([`data/AAPL.csv`](data/AAPL.csv)) |
| Split | Chronological: 70 % train · 10 % validation · 20 % test (test = 587 days, 30 Jul 2024 → 30 Nov 2026) |
| Pre-processing | Window normalisation: every 60-day window is divided by its last price, so the model learns relative moves |
| Models | 2 stacked layers × 64 units + linear head. **Only difference: `nn.RNN` vs `nn.LSTM`** |
| Training | Adam (lr 0.001), batch 32, MSE loss, dropout 0.2, gradient clipping 1.0, early stopping (patience 12), seed 42 |

## Results (test set, 587 unseen days)

| Model | RMSE ($) | MAE ($) | MAPE (%) | R² | Direction (%) | Parameters |
|---|---|---|---|---|---|---|
| Basic RNN | 4.32 | 2.98 | 1.18 | 0.990 | 51.8 | 12,673 |
| **LSTM** | **4.31** | **2.98** | **1.18** | 0.990 | **53.8** | 50,497 |
| Naive (tomorrow = today) | 4.32 | 2.99 | 1.18 | 0.990 | — | 0 |

**Window length experiment** (3 runs each): the LSTM has the lower error at every window length (10/30/60/120 days) and much smaller run-to-run spread. The gap is small (1–2 cents) because daily prices behave almost like a random walk.

**Gradient flow:** the LSTM keeps far more gradient from older days than the RNN (hundreds of times more 30 days back), which is the vanishing-gradient problem shown directly.

![Gradient flow](results/06_gradient_flow.png)

### Experiment 2 — forecasting 5-day volatility (same data)
To compare the architectures on a target that **does** have learnable structure, both models predict the volatility of the next 5 days from the last 60 daily returns.

| Model | RMSE (mean ± spread, 3 runs) | MAE |
|---|---|---|
| Basic RNN | 0.909 ± 0.021 | 0.579 |
| **LSTM** | **0.898 ± 0.001** | 0.591 |
| Baseline: last 20-day volatility | 1.028 | 0.702 |
| Baseline: training average | 0.959 | 0.655 |

Both models beat the baselines; the LSTM is more accurate on RMSE and about **25× more consistent** across random seeds.

## Conclusion
- Both models reach ~1.2 % error on next-day price, but so does a naive baseline. Next-day stock prices are very hard to predict.
- The **LSTM** is consistently a little better and much more stable, and it remembers older inputs (gradient flow).
- The **basic RNN** is 4× smaller and simpler but forgets quickly (vanishing gradient).

## Project structure
```
app.py                      Streamlit demo (live forecast + results dashboard)
model.py                    shared model + data-prep code (used by app and training)
train.py                    training & evaluation  →  models/ and results/
notebook/RNN_vs_LSTM_AAPL.ipynb   Colab notebook (same pipeline, step by step)
data/AAPL.csv               dataset
models/rnn_model.pth, models/lstm_model.pth   trained weights
results/                    metrics, predictions and plots
```

## Run it
```bash
pip install -r requirements.txt
python train.py --sweep --vol   # retrain (≈ 15 min on CPU); plain `python train.py` takes ~1 min
streamlit run app.py
```
Or open the notebook in Google Colab → *Runtime → Run all*. Yahoo Finance adjusts past prices for dividends, so fresh downloads can give slightly different numbers.

> Educational project — not financial advice.

---
Developed by **Rana Jawad**
