"""Stage 6: backtest the Kalman mean-reversion strategy against buy-and-hold."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from backtest import summarize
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
    returns_series = log_returns(close)
    returns = returns_series.values

    R = returns.var()
    Q = R * 0.05
    kf = LocalLevelKalman(process_var=Q, obs_var=R)
    smoothed, _, _ = kf.filter(log_price)
    residual = log_price - smoothed

    z = rolling_zscore(residual, window=ZSCORE_WINDOW)
    positions = mean_reversion_positions(z, entry=ENTRY_Z, exit=EXIT_Z)

    strat = summarize(positions[:-1] * returns)
    baseline_positions = np.ones_like(positions)  # buy and hold = always long
    baseline = summarize(baseline_positions[:-1] * returns)

    print("=== Kalman mean-reversion strategy ===")
    print(f"total return:  {strat['total_return'] * 100:6.1f}%")
    print(f"sharpe:        {strat['sharpe']:.2f}")
    print(f"max drawdown:  {strat['max_drawdown'] * 100:.1f}%")

    print("\n=== Buy and hold baseline ===")
    print(f"total return:  {baseline['total_return'] * 100:6.1f}%")
    print(f"sharpe:        {baseline['sharpe']:.2f}")
    print(f"max drawdown:  {baseline['max_drawdown'] * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(returns_series.index, strat["equity"], label="Kalman mean-reversion")
    ax.plot(returns_series.index, baseline["equity"], label="buy and hold", alpha=0.8)
    ax.set_title("Equity curve: strategy vs. buy-and-hold (starting equity = 1.0)")
    ax.legend()
    fig.tight_layout()

    out_path = OUT_DIR / "stage6_backtest.png"
    fig.savefig(out_path, dpi=120)
    print(f"\nsaved plot to {out_path}")
