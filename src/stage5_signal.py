"""Stage 5: build a mean-reversion position series from the Kalman residual."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_daily
from kalman import LocalLevelKalman
from signal_generation import mean_reversion_positions, rolling_zscore
from stage1_signals import log_returns

OUT_DIR = Path(__file__).resolve().parent.parent / "notebooks"
ZSCORE_WINDOW = 20
ENTRY_Z = 1.0
EXIT_Z = 0.25


if __name__ == "__main__":
    spy = load_daily("SPY")
    close = spy["Close"]
    log_price = np.log(close.values)
    returns = log_returns(close)

    R = returns.var()
    Q = R * 0.05
    kf = LocalLevelKalman(process_var=Q, obs_var=R)
    smoothed, _, _ = kf.filter(log_price)
    residual = log_price - smoothed

    z = rolling_zscore(residual, window=ZSCORE_WINDOW)
    positions = mean_reversion_positions(z, entry=ENTRY_Z, exit=EXIT_Z)

    n_long = (positions == 1).sum()
    n_short = (positions == -1).sum()
    n_flat = (positions == 0).sum()
    print(f"days long: {n_long}  days short: {n_short}  days flat: {n_flat}")
    print(f"time in market: {(n_long + n_short) / len(positions) * 100:.1f}%")

    np.save(OUT_DIR.parent / "data" / "positions.npy", positions)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(close.index, z, linewidth=0.8, color="tab:purple")
    ax1.axhline(ENTRY_Z, color="red", linestyle="--", linewidth=0.7)
    ax1.axhline(-ENTRY_Z, color="red", linestyle="--", linewidth=0.7)
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_title("Kalman residual z-score")

    ax2.plot(close.index, positions, linewidth=0.8, color="tab:blue")
    ax2.set_title("position (1 = long, -1 = short, 0 = flat)")
    ax2.set_ylim(-1.5, 1.5)

    fig.tight_layout()
    out_path = OUT_DIR / "stage5_signal.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")
