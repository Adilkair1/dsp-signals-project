"""Stage 2: spectral analysis of SPY log-returns via periodogram / Welch PSD."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from data_loader import load_daily
from stage1_signals import log_returns

OUT_DIR = Path(__file__).resolve().parent.parent / "notebooks"
WEEKLY_FREQ = 1 / 5  # cycles/day, if a day-of-week effect existed


if __name__ == "__main__":
    spy = load_daily("SPY")
    returns = log_returns(spy["Close"]).values

    freqs, psd = signal.periodogram(returns, fs=1.0, detrend="constant", scaling="density")
    freqs_w, psd_w = signal.welch(returns, fs=1.0, nperseg=252, detrend="constant", scaling="density")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.semilogy(freqs[1:], psd[1:], linewidth=0.8)
    ax1.set_title("Raw periodogram")
    ax1.set_xlabel("cycles/day")
    ax1.set_ylabel("power")

    ax2.semilogy(freqs_w[1:], psd_w[1:])
    ax2.set_title("Welch PSD (nperseg=252, ~1yr segments)")
    ax2.set_xlabel("cycles/day")

    for ax in (ax1, ax2):
        ax.axvline(WEEKLY_FREQ, color="red", linestyle="--", alpha=0.5, label="weekly (1/5 cyc/day)")
        ax.legend()

    fig.tight_layout()
    out_path = OUT_DIR / "stage2_spectrum.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")

    print("\nTop 5 power bins (Welch PSD, excluding freq=0):")
    top_idx = np.argsort(psd_w[1:])[::-1][:5] + 1
    for i in top_idx:
        period = 1 / freqs_w[i]
        print(f"  freq={freqs_w[i]:.4f} cyc/day  period={period:5.1f} days  power={psd_w[i]:.3e}")

    white_noise_level = psd_w[1:].mean()
    print(f"\nmean PSD (≈ white-noise floor): {white_noise_level:.3e}")
