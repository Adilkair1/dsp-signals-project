"""Turn the Kalman residual into an actual position - classic mean-reversion
state machine, same idea as a Bollinger Band strategy but on filter residual
instead of raw price.

Residual = log_price - kalman_smoothed_level. When it drifts too far from 0
we're betting it reverts back toward the trend. LMS predictor from stage 4
showed basically no directional edge, so it's not part of the position logic,
just kept around for the writeup as a "here's what didn't work" result.
"""

import numpy as np


def rolling_zscore(x: np.ndarray, window: int) -> np.ndarray:
    n = len(x)
    z = np.full(n, np.nan)
    for t in range(window, n):
        w = x[t - window:t]
        std = w.std()
        # tiny eps instead of an "if std == 0: return 0" special case - a flat
        # window with a real deviation should still register as a spike, not
        # get silently zeroed out
        z[t] = (x[t] - w.mean()) / (std + 1e-8)
    return z


def mean_reversion_positions(z: np.ndarray, entry: float = 1.0, exit: float = 0.25) -> np.ndarray:
    """-1/0/1 position series. Short when residual is way above trend (z > entry),
    long when way below (z < -entry), flatten once it decays back inside the exit band."""
    n = len(z)
    pos = np.zeros(n)
    state = 0
    for t in range(n):
        if np.isnan(z[t]):
            pos[t] = 0
            continue
        if state == 0:
            if z[t] > entry:
                state = -1
            elif z[t] < -entry:
                state = 1
        elif abs(z[t]) < exit:
            state = 0
        pos[t] = state
    return pos
