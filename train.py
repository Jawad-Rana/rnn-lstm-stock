"""
Train a basic RNN and an LSTM on the same AAPL dataset and compare them.

Run:  python train.py            (main comparison, window = 60)
      python train.py --sweep    (also compare window lengths 10 / 30 / 60 / 120)
Outputs go to models/ and results/.
"""
import argparse
import copy
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import WINDOW, SeqModel, count_params, make_windows, metrics

DATA = "data/AAPL.csv"
EPOCHS = 60
PATIENCE = 12        # stop early if validation loss does not improve for 12 epochs
BATCH = 32
LR = 1e-3
SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.10   # the last 20 % is the test set (never seen in training)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
COLORS = {"rnn": "#f97316", "lstm": "#0891b2", "actual": "#0f172a", "naive": "#94a3b8"}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def split(n):
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return slice(0, a), slice(a, b), slice(b, n)


def train_one(cell, X, y, tr, va, seed=SEED, epochs=EPOCHS, verbose=True):
    set_seed(seed)
    model = SeqModel(cell)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    loader = DataLoader(TensorDataset(Xt[tr], yt[tr]), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    hist, best, best_state, wait = [], float("inf"), None, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        train_loss = tot / (tr.stop - tr.start)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xt[va]), yt[va]).item()
        hist.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best:
            best, best_state, wait, best_ep = val_loss, copy.deepcopy(model.state_dict()), 0, ep
        else:
            wait += 1
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"  [{cell.upper():4}] epoch {ep:3d}  train {train_loss:.6f}  val {val_loss:.6f}")
        if wait >= PATIENCE:
            break
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), {"train_seconds": secs, "epochs_run": ep, "best_epoch": best_ep}


def evaluate(model, X, base, prices_next, te):
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        rel = model(torch.from_numpy(X[te])).numpy()[:, 0]
        infer_ms = (time.perf_counter() - t0) * 1000
    pred = base[te] * (1 + rel)
    return pred, metrics(prices_next[te], pred, base[te]), infer_ms


def gradient_flow(model, X):
    """How much does the prediction depend on each of the 60 input days? (|d output / d x_t|)
    A basic RNN 'forgets' old days (vanishing gradient); an LSTM keeps them."""
    model.train(False)
    x = torch.from_numpy(X).clone().requires_grad_(True)
    torch.backends.cudnn.enabled = False
    model(x).sum().backward()
    g = x.grad.abs().mean(dim=(0, 2)).numpy()
    return g / g.max()


def main(sweep=False):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["Date"])
    prices = df["Close"].to_numpy()
    X, y, base = make_windows(prices, WINDOW)
    prices_next = prices[WINDOW:]
    dates_next = df["Date"].iloc[WINDOW:].reset_index(drop=True)
    tr, va, te = split(len(X))
    print(f"Samples: train {tr.stop}, val {va.stop - va.start}, test {te.stop - te.start}")
    print(f"Test period: {dates_next[te.start].date()} -> {dates_next.iloc[-1].date()}")

    results, preds, hists = {}, {}, {}
    for cell in ("rnn", "lstm"):
        print(f"\nTraining {cell.upper()} ...")
        model, hist, info = train_one(cell, X, y, tr, va)
        pred, m, infer_ms = evaluate(model, X, base, prices_next, te)
        torch.save(model.state_dict(), f"models/{cell}_model.pth")
        results[cell] = {**m, **info, "params": count_params(model), "inference_ms": infer_ms}
        preds[cell], hists[cell] = pred, hist
        print(f"  -> test RMSE ${m['RMSE']:.2f}  MAE ${m['MAE']:.2f}  MAPE {m['MAPE']:.2f}%  "
              f"R2 {m['R2']:.4f}  direction {m['Direction']:.1f}%  ({info['train_seconds']:.0f}s)")

    naive = base[te]   # baseline: "tomorrow = today"
    results["naive"] = metrics(prices_next[te], naive, base[te])
    results["setup"] = {
        "ticker": "AAPL", "source": "Yahoo Finance (adjusted close)",
        "data_start": str(df["Date"].iloc[0].date()), "data_end": str(df["Date"].iloc[-1].date()),
        "rows": len(df), "window": WINDOW, "train_samples": tr.stop,
        "val_samples": va.stop - va.start, "test_samples": te.stop - te.start,
        "test_start": str(dates_next[te.start].date()), "test_end": str(dates_next.iloc[-1].date()),
        "epochs_max": EPOCHS, "patience": PATIENCE, "batch": BATCH, "lr": LR, "seed": SEED,
        "hidden": 64, "layers": 2, "dropout": 0.2, "optimizer": "Adam", "loss": "MSE",
    }

    # gradient flow over the 60-day window (uses 256 test windows)
    rnn, lstm = SeqModel("rnn"), SeqModel("lstm")
    rnn.load_state_dict(torch.load("models/rnn_model.pth"))
    lstm.load_state_dict(torch.load("models/lstm_model.pth"))
    sample = X[te][:256]
    gf = pd.DataFrame({"days_ago": np.arange(WINDOW, 0, -1),
                       "rnn": gradient_flow(rnn, sample), "lstm": gradient_flow(lstm, sample)})
    gf.to_csv("results/gradient_flow.csv", index=False)

    out = pd.DataFrame({"Date": dates_next[te].dt.date.values, "Actual": prices_next[te],
                        "RNN": preds["rnn"], "LSTM": preds["lstm"], "Naive": naive})
    out.to_csv("results/predictions.csv", index=False)
    pd.concat([h.assign(model=k.upper()) for k, h in hists.items()]).to_csv("results/history.csv", index=False)

    if sweep:
        rows = []
        for w in (10, 30, 60, 120):
            Xw, yw, bw = make_windows(prices, w)
            pn = prices[w:]
            trw, vaw, tew = split(len(Xw))
            for cell in ("rnn", "lstm"):
                for seed in (1, 2, 3):
                    m_, _, info = train_one(cell, Xw, yw, trw, vaw, seed=seed, verbose=False)
                    _, mm, _ = evaluate(m_, Xw, bw, pn, tew)
                    rows.append({"window": w, "model": cell.upper(), "seed": seed, **mm,
                                 "train_seconds": info["train_seconds"]})
                    print(f"  window {w:3d} {cell.upper():4} seed {seed}: RMSE ${mm['RMSE']:.2f}")
        sw = pd.DataFrame(rows)
        sw.to_csv("results/window_sweep_runs.csv", index=False)
        summary = sw.groupby(["window", "model"])[["RMSE", "MAE", "MAPE", "train_seconds"]].agg(["mean", "std"])
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.reset_index().to_csv("results/window_sweep.csv", index=False)
        results["sweep"] = summary.reset_index().to_dict(orient="records")

    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    make_plots(out, hists, gf, df, tr, va, te)
    print("\nSaved models/ and results/")


def make_plots(out, hists, gf, df, tr, va, te):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})
    # 1 dataset split
    fig, ax = plt.subplots(figsize=(10, 3.6))
    d, c = df["Date"], df["Close"]
    a, b = WINDOW + tr.stop, WINDOW + va.stop
    ax.plot(d[:a], c[:a], color="#0891b2", lw=1, label="Train (70%)")
    ax.plot(d[a:b], c[a:b], color="#a78bfa", lw=1, label="Validation (10%)")
    ax.plot(d[b:], c[b:], color="#f97316", lw=1, label="Test (20%)")
    ax.set_title("AAPL daily close and chronological split"); ax.set_ylabel("USD"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/01_dataset_split.png"); plt.close(fig)

    # 2 loss curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, k in zip(axs, ("rnn", "lstm")):
        h = hists[k]
        ax.plot(h.epoch, h.train_loss, color=COLORS[k], label="train")
        ax.plot(h.epoch, h.val_loss, color=COLORS[k], ls="--", label="validation")
        ax.set_yscale("log"); ax.set_title(f"{k.upper()} loss"); ax.set_xlabel("epoch"); ax.legend(frameon=False)
    axs[0].set_ylabel("MSE (log scale)")
    fig.tight_layout(); fig.savefig("results/02_loss_curves.png"); plt.close(fig)

    # 3 predictions on test set
    fig, ax = plt.subplots(figsize=(10, 4))
    dt = pd.to_datetime(out.Date)
    ax.plot(dt, out.Actual, color=COLORS["actual"], lw=1.4, label="Actual")
    ax.plot(dt, out.RNN, color=COLORS["rnn"], lw=1, label="RNN")
    ax.plot(dt, out.LSTM, color=COLORS["lstm"], lw=1, label="LSTM")
    ax.set_title("Test set: next-day price prediction"); ax.set_ylabel("USD"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/03_test_predictions.png"); plt.close(fig)

    # 4 zoom on last 60 days
    z = out.tail(60); dz = pd.to_datetime(z.Date)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(dz, z.Actual, color=COLORS["actual"], lw=1.6, marker="o", ms=2.5, label="Actual")
    ax.plot(dz, z.RNN, color=COLORS["rnn"], lw=1.2, label="RNN")
    ax.plot(dz, z.LSTM, color=COLORS["lstm"], lw=1.2, label="LSTM")
    ax.set_title("Zoom: last 60 trading days of the test set"); ax.set_ylabel("USD"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/04_zoom_last60.png"); plt.close(fig)

    # 5 error distribution
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bins = np.linspace(-25, 25, 60)
    ax.hist(out.RNN - out.Actual, bins=bins, alpha=.6, color=COLORS["rnn"], label="RNN")
    ax.hist(out.LSTM - out.Actual, bins=bins, alpha=.6, color=COLORS["lstm"], label="LSTM")
    ax.set_title("Prediction error (predicted - actual)"); ax.set_xlabel("USD"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/05_error_hist.png"); plt.close(fig)

    # 6 gradient flow
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(gf.days_ago, gf.rnn, color=COLORS["rnn"], lw=2, label="RNN")
    ax.plot(gf.days_ago, gf.lstm, color=COLORS["lstm"], lw=2, label="LSTM")
    ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("days before the prediction"); ax.set_ylabel("relative gradient (log scale)")
    ax.set_title("How much each past day influences the prediction (gradient flow)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/06_gradient_flow.png"); plt.close(fig)


def volatility_experiment(window=WINDOW, horizon=5, seeds=(1, 2, 3)):
    """
    Experiment 2 (same AAPL data): forecast RISK instead of price.
    Input  = last 60 daily % returns.  Target = volatility (RMS daily % move) over the next 5 days.
    Volatility comes in clusters (calm periods and storms), so this target has real, learnable structure.
    """
    df = pd.read_csv(DATA, parse_dates=["Date"])
    r = np.diff(np.log(df["Close"].to_numpy())) * 100
    n = len(r) - window - horizon + 1
    X = (np.stack([r[i:i + window] for i in range(n)]) / 2).astype(np.float32)[..., None]
    y = np.array([np.sqrt((r[i + window:i + window + horizon] ** 2).mean()) for i in range(n)],
                 dtype=np.float32)[:, None]
    hist20 = np.array([np.sqrt((r[i + window - 20:i + window] ** 2).mean()) for i in range(n)])
    dates = df["Date"].iloc[window + 1:window + 1 + n].reset_index(drop=True)  # first day of the 5-day horizon
    tr, va, te = split(n)
    yt = y[te, 0]

    def score(pred):
        e = pred - yt
        return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean()),
                "Corr": float(np.corrcoef(pred, yt)[0, 1]) if np.ptp(pred) > 0 else None}

    runs, keep = [], {}
    for cell in ("rnn", "lstm"):
        for seed in seeds:
            m, _, info = train_one(cell, X, y, tr, va, seed=seed, epochs=80, verbose=False)
            with torch.no_grad():
                pred = m(torch.from_numpy(X[te])).numpy()[:, 0]
            runs.append({"model": cell.upper(), "seed": seed, **score(pred), **info})
            keep.setdefault(cell, pred)          # keep seed-1 predictions for the chart
            print(f"  vol {cell.upper():4} seed {seed}: RMSE {runs[-1]['RMSE']:.4f}")
    runs = pd.DataFrame(runs)
    summ = runs.groupby("model")[["RMSE", "MAE", "Corr", "train_seconds"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    out = {
        "setup": {"window": window, "horizon": horizon, "seeds": list(seeds), "test_samples": int(te.stop - te.start),
                  "test_start": str(dates[te.start].date()), "test_end": str(dates.iloc[-1].date())},
        "models": summ.reset_index().to_dict(orient="records"),
        "baselines": {"Last 20-day volatility": score(hist20[te]),
                      "Training average": score(np.full_like(yt, y[tr].mean()))},
    }
    runs.to_csv("results/volatility_runs.csv", index=False)
    pd.DataFrame({"Date": dates[te].dt.date.values, "Actual": yt, "RNN": keep["rnn"], "LSTM": keep["lstm"],
                  "Hist20": hist20[te]}).to_csv("results/volatility_predictions.csv", index=False)
    with open("results/volatility.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    v = pd.read_csv("results/volatility_predictions.csv", parse_dates=["Date"])
    ax.plot(v.Date, v.Actual, color="#cbd5e1", lw=1, label="Actual next-5-day volatility")
    ax.plot(v.Date, v.RNN, color=COLORS["rnn"], lw=1.3, label="RNN")
    ax.plot(v.Date, v.LSTM, color=COLORS["lstm"], lw=1.3, label="LSTM")
    ax.set_ylabel("daily move (%)"); ax.set_title("Experiment 2: forecasting 5-day volatility (test set)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("results/07_volatility.png"); plt.close(fig)
    print(summ.round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="also compare window lengths 10/30/60/120")
    ap.add_argument("--vol", action="store_true", help="also run experiment 2 (volatility)")
    ap.add_argument("--skip-main", action="store_true", help="skip the main price models")
    a = ap.parse_args()
    if not a.skip_main:
        main(a.sweep)
    if a.vol:
        volatility_experiment()
