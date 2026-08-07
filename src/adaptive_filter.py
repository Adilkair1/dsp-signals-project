"""Normalized LMS adaptive filter, used here as an adaptive linear predictor.

Classic EE use case is stuff like acoustic echo cancellation or adaptive line
enhancers - track a target signal from a set of inputs, adjust filter taps
on the fly instead of fitting weights once on a training set. Here the
"inputs" are p lagged returns and the "target" is the next return, so it's
really just an online AR(p) model with adaptive coefficients.

Normalized (vs plain LMS) so the step size adapts to the input power - plain
LMS needs a step size tuned by hand and blows up if the signal scale shifts,
NLMS doesn't care as much.
"""

import numpy as np


class NLMSPredictor:
    def __init__(self, n_taps: int, mu: float = 0.1, eps: float = None):
        self.n_taps = n_taps
        self.mu = mu
        self.eps = eps  # None = auto-scale to the input's variance, see run()
        self.weights = np.zeros(n_taps)

    def run(self, x: np.ndarray):
        n = len(x)
        preds = np.full(n, np.nan)
        errors = np.full(n, np.nan)

        # eps regularizes the normalizer so we don't divide by ~0 when a lag
        # happens to sit near zero. It has to scale with the signal, a fixed
        # tiny constant (1e-6) blows up on anything with real variance since
        # xin^2 dips below it constantly - learned that the hard way.
        eps = self.eps if self.eps is not None else 1e-2 * np.var(x)

        for t in range(self.n_taps, n):
            xin = x[t - self.n_taps:t]  # most recent lag last
            pred = np.dot(self.weights, xin)
            err = x[t] - pred

            norm = np.dot(xin, xin) + eps
            self.weights = self.weights + (self.mu / norm) * err * xin

            preds[t] = pred
            errors[t] = err

        return preds, errors
