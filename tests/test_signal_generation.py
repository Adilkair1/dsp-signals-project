import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from signal_generation import mean_reversion_positions, rolling_zscore


def test_zscore_flat_series_is_zero():
    x = np.ones(50) * 3.0
    z = rolling_zscore(x, window=10)
    assert np.all(z[10:] == 0.0)


def test_zscore_detects_outlier():
    x = np.zeros(100)
    x[80] = 10.0  # one big spike after a long flat run
    z = rolling_zscore(x, window=20)
    assert z[80] > 5


def test_positions_enter_short_on_high_z_and_exit_near_zero():
    z = np.array([0, 0, 2.0, 2.0, 2.0, 0.1, 0.0, 0.0])
    pos = mean_reversion_positions(z, entry=1.0, exit=0.25)
    assert pos[2] == -1  # crosses above entry -> short
    assert pos[4] == -1  # stays short while z is still elevated
    assert pos[5] == 0   # decays back inside exit band -> flatten
    assert pos[-1] == 0


def test_positions_enter_long_on_low_z():
    z = np.array([0, -2.0, -2.0, 0.1])
    pos = mean_reversion_positions(z, entry=1.0, exit=0.25)
    assert pos[1] == 1
    assert pos[2] == 1
    assert pos[3] == 0


def test_nan_prefix_gives_flat_position():
    z = np.array([np.nan, np.nan, 2.0])
    pos = mean_reversion_positions(z, entry=1.0, exit=0.25)
    assert pos[0] == 0 and pos[1] == 0
