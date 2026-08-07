import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kalman import LocalLevelKalman


def test_converges_on_constant_signal():
    # feed it a flat line plus noise, filtered output should end up close to the true level
    rng = np.random.default_rng(0)
    true_level = 5.0
    obs = true_level + rng.normal(0, 0.5, size=500)

    kf = LocalLevelKalman(process_var=1e-4, obs_var=0.25)
    x_filt, _, _ = kf.filter(obs)

    assert abs(x_filt[-1] - true_level) < 0.1


def test_high_process_noise_tracks_data_closely():
    # if Q >> R, the filter should barely smooth at all - basically follow the raw data
    obs = np.array([1.0, 10.0, 1.0, 10.0, 1.0])
    kf = LocalLevelKalman(process_var=1e6, obs_var=1.0)
    x_filt, _, gains = kf.filter(obs)

    assert np.all(gains[1:] > 0.9)  # gain near 1 means "trust the new observation"


def test_low_process_noise_smooths_heavily():
    # Q << R means each new point barely moves the estimate - gain should keep
    # shrinking as more data comes in (this becomes plain recursive averaging)
    rng = np.random.default_rng(1)
    obs = 5.0 + rng.choice([-4.0, 4.0], size=200)  # alternating-ish noisy jumps
    kf = LocalLevelKalman(process_var=1e-8, obs_var=1.0)
    x_filt, _, gains = kf.filter(obs)

    assert gains[-1] < gains[10]
    assert gains[-1] < 0.1


def test_output_shapes_match_input():
    obs = np.arange(50, dtype=float)
    kf = LocalLevelKalman(process_var=1e-3, obs_var=1e-2)
    x_filt, P_filt, gains = kf.filter(obs)

    assert x_filt.shape == obs.shape
    assert P_filt.shape == obs.shape
    assert gains.shape == obs.shape
