"""
Shared code for the RNN vs LSTM stock project.
Used by train.py (training) and app.py (Streamlit demo), so both use exactly the same models and data prep.
"""
import numpy as np
import torch
import torch.nn as nn

WINDOW = 60          # the model looks at the last 60 trading days
HIDDEN = 64          # hidden units per layer
LAYERS = 2           # stacked recurrent layers
DROPOUT = 0.2


class SeqModel(nn.Module):
    """One class for both models, so the ONLY difference is the recurrent cell (RNN or LSTM)."""

    def __init__(self, cell="lstm", hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.RNN
        self.cell = cell
        self.rnn = rnn_cls(input_size=1, hidden_size=hidden, num_layers=layers,
                           dropout=dropout, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, window, 1)
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])   # use the last time step -> next-day value


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def make_windows(prices, window=WINDOW):
    """
    Turn a price series into (X, y) samples.
    Window normalisation: every window is divided by its own last price, so the model sees
    relative moves (e.g. +2 % / -1 %) instead of raw dollars. This keeps working when the
    price goes higher than anything seen in training (AAPL went from ~$24 to ~$350).
    X[i] = prices[i : i+window] / prices[i+window-1] - 1
    y[i] = prices[i+window]   / prices[i+window-1] - 1
    """
    prices = np.asarray(prices, dtype=np.float64)
    n = len(prices) - window
    X = np.stack([prices[i:i + window] for i in range(n)])
    base = X[:, -1:]
    y = prices[window:] / base[:, 0] - 1
    X = X / base - 1
    return X.astype(np.float32)[..., None], y.astype(np.float32)[:, None], base[:, 0]


def predict_prices(model, prices, window=WINDOW):
    """Predict the next-day price for every window in `prices` (returns dollars)."""
    X, _, base = make_windows(prices, window)
    model.eval()
    with torch.no_grad():
        rel = model(torch.from_numpy(X)).numpy()[:, 0]
    return base * (1 + rel)


def predict_next(model, last_prices):
    """Forecast tomorrow's price from the most recent `window` closing prices."""
    p = np.asarray(last_prices, dtype=np.float64)
    x = (p / p[-1] - 1).astype(np.float32)[None, :, None]
    model.eval()
    with torch.no_grad():
        rel = float(model(torch.from_numpy(x))[0, 0])
    return p[-1] * (1 + rel)


def metrics(actual, pred, prev):
    """Error in dollars + how often the model got the up/down direction right."""
    actual, pred, prev = map(np.asarray, (actual, pred, prev))
    err = pred - actual
    ss_res = float((err ** 2).sum())
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    return {
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAE": float(np.abs(err).mean()),
        "MAPE": float((np.abs(err) / actual).mean() * 100),
        "R2": 1 - ss_res / ss_tot,
        "Direction": float((np.sign(pred - prev) == np.sign(actual - prev)).mean() * 100),
    }
