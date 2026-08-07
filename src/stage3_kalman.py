"""Stage 3: run the Kalman filter on log(SPY close), see how it smooths price."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_daily
from kalman import LocalLevelKalman
from stage1_signals import log_returns

OUT_DIR = Path(__file__).resolve().parent.parent / "notebooks"


if __name__ == "__main__":
    spy = load_daily("SPY")
    close = spy["Close"]
    log_price = np.log(close.values)
    returns = log_returns(close)

    # R: how noisy is a single day's log price move (proxy: variance of returns)
    # Q: how much does the "true" level actually drift day to day - set it a lot
    # smaller than R so the filter smooths instead of just following price 1:1
    R = returns.var()
    Q = R * 0.05

    kf = LocalLevelKalman(process_var=Q, obs_var=R)
    smoothed, _, gains = kf.filter(log_price)

    print(f"Q={Q:.6f}  R={R:.6f}  Q/R={Q/R:.3f}")
    print(f"kalman gain settles around: {gains[-100:].mean():.4f}")

    residual = log_price - smoothed  # what the filter thinks is "noise" around the trend
    print(f"residual std: {residual.std():.5f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(close.index, np.exp(log_price), label="raw close", linewidth=0.8, alpha=0.7)
    ax1.plot(close.index, np.exp(smoothed), label="kalman smoothed", linewidth=1.2, color="tab:red")
    ax1.set_title("SPY: raw vs Kalman-smoothed price")
    ax1.legend()

    ax2.plot(close.index, residual, linewidth=0.7, color="tab:green")
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_title("residual (log price - smoothed level)")

    fig.tight_layout()
    out_path = OUT_DIR / "stage3_kalman.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")

    np.save(OUT_DIR.parent / "data" / "kalman_residual.npy", residual)
