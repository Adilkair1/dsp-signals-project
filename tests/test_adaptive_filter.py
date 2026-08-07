import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptive_filter import NLMSPredictor


def test_learns_a_simple_ar1_process():
    # x_t = 0.7 * x_{t-1} + noise - a real linear predictor should be able
    # to recover something close to that 0.7 weight given enough samples
    rng = np.random.default_rng(0)
    n = 3000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + rng.normal(0, 0.1)

    filt = NLMSPredictor(n_taps=1, mu=0.05)
    preds, errors = filt.run(x)

    assert abs(filt.weights[0] - 0.7) < 0.1

    # prediction error variance should have shrunk noticeably vs raw signal
    # variance (theoretical floor here is the innovation noise var, 0.01,
    # so we can't expect much below that - just check it got meaningfully closer)
    valid_errors = errors[~np.isnan(errors)][-500:]
    assert valid_errors.var() < x.var() * 0.7


def test_no_predictability_in_white_noise():
    # pure white noise has nothing to learn - weights should stay near zero
    # and prediction error variance should be close to signal variance
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, size=2000)

    filt = NLMSPredictor(n_taps=3, mu=0.05)
    preds, errors = filt.run(x)

    valid_errors = errors[~np.isnan(errors)][-500:]
    assert abs(valid_errors.var() - x.var()) < 0.3


def test_output_length_matches_input():
    x = np.arange(100, dtype=float)
    filt = NLMSPredictor(n_taps=5)
    preds, errors = filt.run(x)

    assert len(preds) == len(x)
    assert len(errors) == len(x)
    assert np.isnan(preds[:5]).all()
