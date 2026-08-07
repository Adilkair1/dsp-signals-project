"""Vectorized backtest for a position series against log-returns.

Everything here works in log-return space since that's what the rest of the
pipeline produces. Equity curve is just exp(cumsum(strategy log-returns)),
which is the standard shortcut quants use instead of compounding simple
returns - close enough for daily bars, and it keeps the math consistent
with Stage 1-5.
"""

import numpy as np


def strategy_returns(positions: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """positions[t] is decided using info available at close of day t, so it can
    only be applied to day t+1's return - shift by one or this is lookahead bias."""
    assert len(positions) == len(returns) + 1, "positions should be one longer than returns (same length as price)"
    return positions[:-1] * returns


def equity_curve(strat_returns: np.ndarray, starting_equity: float = 1.0) -> np.ndarray:
    return starting_equity * np.exp(np.cumsum(strat_returns))


def sharpe_ratio(strat_returns: np.ndarray, periods_per_year: int = 252) -> float:
    std = strat_returns.std()
    if std == 0:
        return 0.0
    return (strat_returns.mean() / std) * np.sqrt(periods_per_year)


def max_drawdown(equity: np.ndarray) -> float:
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity - running_max) / running_max
    return drawdown.min()


def summarize(strat_returns: np.ndarray) -> dict:
    equity = equity_curve(strat_returns)
    return {
        "total_return": equity[-1] - 1.0,
        "sharpe": sharpe_ratio(strat_returns),
        "max_drawdown": max_drawdown(equity),
        "equity": equity,
    }
