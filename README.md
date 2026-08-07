# DSP Signals Project

Applying classical electrical-engineering signal processing (spectral analysis, Kalman filtering, adaptive filters) to market data - treating price/return series as noisy signals, extracting structure, and turning that into a tradeable signal.

Built as a second self-study project alongside [vol_quant_project](../vol_quant_project), aimed at the "signal processing" and "numerical methods" skills called out in the Akuna Capital Quant Strategy internship JD.

Ticker: SPY, daily bars, ~5 years.

## Stages

1. **Markets as signals** (`src/stage1_signals.py`) - raw price is non-stationary, so everything downstream works on log-returns instead. `notebooks/stage1_price_vs_returns.png`.
2. **Spectral analysis** (`src/stage2_spectral.py`) - periodogram/Welch PSD on returns. Result: flat spectrum, no real cyclical structure (consistent with a semi-efficient market). `notebooks/stage2_spectrum.png`.
3. **Kalman filtering** (`src/kalman.py`, `src/stage3_kalman.py`) - local-level filter extracts a smoothed trend from log price. The residual (price minus smoothed level) is what stage 5's signal is built on. `notebooks/stage3_kalman.png`.
4. **Adaptive filter** (`src/adaptive_filter.py`, `src/stage4_adaptive.py`) - NLMS adaptive linear predictor tries to predict tomorrow's return from the last 5 days' returns. Result: no edge (variance reduction was slightly *negative*, hit rate 48.3%, worse than a coin flip). Matches stage 2's flat-spectrum finding, so it's not used in the final signal. `notebooks/stage4_adaptive.png`.
5. **Signal generation** (`src/signal_generation.py`, `src/stage5_signal.py`) - rolling z-score of the Kalman residual, threshold state machine (enter at |z| > 1, exit at |z| < 0.25) to go long/short/flat. `notebooks/stage5_signal.png`.
6. **Backtest** (`src/backtest.py`, `src/stage6_backtest.py`) - vectorized, positions shifted by one day to avoid lookahead. `notebooks/stage6_backtest.png`.

## Results

| | Kalman mean-reversion | Buy and hold |
|---|---|---|
| Total return | 11.7% | 86.1% |
| Sharpe | 0.15 | 0.73 |
| Max drawdown | -22.6% | -24.5% |

The strategy loses to buy-and-hold, and badly. SPY has been in a strong uptrend basically the whole sample period, and an unhedged mean-reversion strategy is structurally fighting that trend every time it goes short. It also doesn't model transaction costs, which would make daily-turnover mean reversion look worse still. That's a real result, not a bug - the honest takeaway is that filtering out noise from a trending signal and trading the residual isn't enough on its own; it'd need either a regime filter (only mean-revert when there's no strong trend) or to run market-neutral against a basket instead of outright long/short on a single trending index.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas scipy matplotlib yfinance pytest filterpy
```

Run any stage script directly, e.g. `python src\stage6_backtest.py`. Tests: `pytest tests\`.
