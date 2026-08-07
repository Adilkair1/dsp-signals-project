"""Stage 1: compare raw price vs. log-returns as a 'signal'."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_daily

OUT_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def log_returns(close: "pd.Series") -> "pd.Series":
    return np.log(close / close.shift(1)).dropna()


if __name__ == "__main__":
    spy = load_daily("SPY")
    close = spy["Close"]
    returns = log_returns(close)

    print("close: mean=%.2f std=%.2f" % (close.mean(), close.std()))
    print("returns: mean=%.5f std=%.5f" % (returns.mean(), returns.std()))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(close.index, close.values, color="tab:blue")
    ax1.set_title("SPY Close (raw price)")
    ax1.set_ylabel("Price ($)")

    ax2.plot(returns.index, returns.values, color="tab:orange", linewidth=0.7)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_title("SPY log-returns")
    ax2.set_ylabel("log-return")

    fig.tight_layout()
    out_path = OUT_DIR / "stage1_price_vs_returns.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")
