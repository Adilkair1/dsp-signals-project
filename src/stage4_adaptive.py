"""Stage 4: adaptive LMS predictor on SPY returns - is there any linear structure to grab?"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptive_filter import NLMSPredictor
from data_loader import load_daily
from stage1_signals import log_returns

OUT_DIR = Path(__file__).resolve().parent.parent / "notebooks"
N_TAPS = 5  # predict today's return from the last 5 days' returns


if __name__ == "__main__":
    spy = load_daily("SPY")
    returns_series = log_returns(spy["Close"])
    returns = returns_series.values
    dates = returns_series.index  # one shorter than spy.index, since returns drops the first NaN

    filt = NLMSPredictor(n_taps=N_TAPS, mu=0.05)
    preds, errors = filt.run(returns)

    valid = ~np.isnan(errors)
    err_var = errors[valid].var()
    raw_var = returns[N_TAPS:].var()

    print(f"raw return variance:        {raw_var:.6f}")
    print(f"prediction error variance:  {err_var:.6f}")
    print(f"variance reduction:         {(1 - err_var / raw_var) * 100:.2f}%")
    print(f"final tap weights: {filt.weights}")

    # hit rate: did the predicted sign match the actual sign, better than a coin flip?
    signs_match = np.sign(preds[valid]) == np.sign(returns[valid])
    hit_rate = signs_match.mean()
    print(f"directional hit rate: {hit_rate:.3f} (0.5 = coin flip)")

    fig, ax = plt.subplots(figsize=(10, 4))
    cum_err_sq = np.cumsum(np.nan_to_num(errors) ** 2)
    cum_raw_sq = np.cumsum(returns ** 2)
    ax.plot(dates[N_TAPS:], cum_err_sq[N_TAPS:] / np.arange(1, len(cum_err_sq) - N_TAPS + 1),
            label="running MSE, predictor")
    ax.plot(dates[N_TAPS:], cum_raw_sq[N_TAPS:] / np.arange(1, len(cum_raw_sq) - N_TAPS + 1),
            label="running MSE, raw returns", alpha=0.7)
    ax.set_title("NLMS predictor: running mean squared error vs. raw returns")
    ax.legend()
    fig.tight_layout()

    out_path = OUT_DIR / "stage4_adaptive.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved plot to {out_path}")

    np.save(OUT_DIR.parent / "data" / "lms_preds.npy", preds)
