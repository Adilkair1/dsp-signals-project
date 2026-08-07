import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backtest import equity_curve, max_drawdown, sharpe_ratio, strategy_returns, summarize


def test_strategy_returns_shifts_positions_by_one():
    # position decided on day 0 should apply to return on day 1, not day 0
    positions = np.array([1.0, 1.0, -1.0, 0.0])  # length 4 = len(returns) + 1
    returns = np.array([0.01, -0.02, 0.03])
    out = strategy_returns(positions, returns)
    expected = np.array([1.0 * 0.01, 1.0 * -0.02, -1.0 * 0.03])
    np.testing.assert_allclose(out, expected)


def test_equity_curve_flat_on_zero_returns():
    equity = equity_curve(np.zeros(10))
    np.testing.assert_allclose(equity, np.ones(10))


def test_equity_curve_compounds_correctly():
    # two +10%-ish log returns should compound multiplicatively
    r = np.log(np.array([1.1, 1.1]))
    equity = equity_curve(r)
    np.testing.assert_allclose(equity[-1], 1.1 * 1.1)


def test_sharpe_zero_for_zero_vol():
    r = np.zeros(100)
    assert sharpe_ratio(r) == 0.0


def test_sharpe_positive_for_positive_drift():
    r = np.full(100, 0.001)
    assert sharpe_ratio(r) > 0


def test_max_drawdown_known_case():
    equity = np.array([1.0, 1.2, 0.6, 0.9, 1.5])
    dd = max_drawdown(equity)
    # worst peak-to-trough: 1.2 -> 0.6 = -50%
    assert abs(dd - (-0.5)) < 1e-9


def test_summarize_returns_expected_keys():
    r = np.random.default_rng(0).normal(0, 0.01, 50)
    result = summarize(r)
    assert set(["total_return", "sharpe", "max_drawdown", "equity"]) <= set(result.keys())
    assert len(result["equity"]) == 50
