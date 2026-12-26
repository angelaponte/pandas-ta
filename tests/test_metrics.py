# -*- coding: utf-8 -*-
import numpy as np
from pandas import Series, bdate_range, date_range
import pytest

import pandas_ta as ta

from .config import sample_data

CLOSE = sample_data.close.astype(float).iloc[-1500:]
R = CLOSE.pct_change().dropna()
YEARS = (CLOSE.index[-1] - CLOSE.index[0]).days / 365.25
GROWTH = (CLOSE.iloc[-1] / CLOSE.iloc[0]) ** (1 / YEARS) - 1


def approx(x):
    return pytest.approx(x, rel=2e-3)  # The length of a year


def test_cagr():
    # It doubles in each of two years
    close = Series([1.0, 2.0, 4.0], index=date_range("2020", periods=3, freq="YS"))
    assert ta.cagr(close) == pytest.approx(1.0, rel=3e-3)
    assert ta.cagr(CLOSE) == approx(GROWTH)


def test_max_drawdown():
    close = Series([10.0, 20.0, 5.0, 15.0, 30.0, 20.0])
    assert ta.max_drawdown(close) == 15
    assert ta.max_drawdown(close, method="percent") == 0.75
    assert ta.max_drawdown(close, method="log") == pytest.approx(np.log(4))
    assert ta.max_drawdown(close, all_methods=True) == pytest.approx(
        {"dollar": 15, "percent": 0.75, "log": np.log(4)}
    )
    assert ta.log_max_drawdown(close) == pytest.approx(np.log(2) - np.log(4))


def test_calmar_ratio():
    last = CLOSE[CLOSE.index > CLOSE.index[-1] - np.timedelta64(1096, "D")]
    drop = (1 - last / last.cummax()).max()
    assert ta.calmar_ratio(CLOSE) == pytest.approx(ta.cagr(last) / drop)
    drop = (1 - CLOSE / CLOSE.cummax()).max()
    assert ta.calmar_ratio(CLOSE, years=50) == approx(GROWTH / drop)


def test_volatility_and_downside_deviation():
    years = (R.index[-1] - R.index[0]).days / 365.25
    bars = (R.size - 1) / years
    assert ta.metrics.volatility(CLOSE) == approx(R.std() * np.sqrt(bars))
    assert ta.metrics.volatility(R, returns=True) \
        == pytest.approx(ta.metrics.volatility(CLOSE))
    rate = 1.05 ** (1 / bars) - 1
    below = np.minimum(R - rate, 0)
    assert ta.downside_deviation(R, 0.05) \
        == approx(np.sqrt((below ** 2).mean() * bars))
    growth, deviation = GROWTH - 0.05, np.sqrt((below ** 2).mean() * bars)
    assert ta.sortino_ratio(CLOSE, 0.05) == approx(growth / deviation)


def test_sharpe_ratio_and_optimal_leverage():
    excess = 252 * R.mean() - 0.02
    assert ta.sharpe_ratio(CLOSE, 0.02) \
        == pytest.approx(excess / (np.sqrt(252) * R.std()))
    assert ta.optimal_leverage(CLOSE, 0.02) \
        == pytest.approx(excess / (252 * R.var()))
    logs = np.log(CLOSE).diff().dropna()
    assert ta.sharpe_ratio(CLOSE, log=True, period=365) \
        == pytest.approx(np.sqrt(365) * logs.mean() / logs.std())
    assert ta.optimal_leverage(CLOSE, log=True, capital=3) \
        == pytest.approx(3 * logs.mean() / logs.var())
    assert ta.sharpe_ratio(CLOSE, use_cagr=True) \
        == pytest.approx(ta.cagr(CLOSE) / ta.metrics.volatility(CLOSE))


def test_jensens_alpha():
    rng = np.random.default_rng(0)
    benchmark = Series(rng.normal(0, 0.01, 500))
    noise = Series(rng.normal(0, 0.001, 500))
    result = ta.jensens_alpha(0.002 + 1.5 * benchmark + noise, benchmark)
    x = np.column_stack([np.ones(500), benchmark])
    y = 0.002 + 1.5 * benchmark + noise
    assert result == pytest.approx(np.linalg.lstsq(x, y, rcond=None)[0][0])


def test_pure_profit_score():
    r = np.corrcoef(np.arange(CLOSE.size), CLOSE)[0, 1]
    assert ta.pure_profit_score(CLOSE) == approx(r * GROWTH)
    flat = Series(5.0, index=bdate_range("2020", periods=50))
    assert ta.pure_profit_score(flat) == 0


def test_linear_regression():
    x, y = Series([1.0, 2, 3, 4, 6]), Series([2.0, 1, 4, 3, 9])
    result = ta.linear_regression(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    assert result["b"] == pytest.approx(slope)
    assert result["a"] == pytest.approx(intercept)
    assert result["r"] == pytest.approx(r)
    assert result["t"] == pytest.approx(r * np.sqrt(3 / (1 - r * r)))
    np.testing.assert_allclose(result["line"], intercept + slope * x)
    assert np.isnan(ta.linear_regression(Series([1.0, 1]), Series([1.0, 2]))["b"])
    assert ta.linear_regression(x, y.iloc[:3]) is None


@pytest.mark.parametrize("name", [x for x in ta.metrics.__all__ if x != "jensens_alpha"])
def test_missing_and_short_data(name):
    function = getattr(ta, name)
    data = R if name == "downside_deviation" else CLOSE
    missing = data.copy()
    missing.iloc[[0, 500, -1]] = np.nan
    assert function(missing) == pytest.approx(function(missing.dropna()))
    for x in [None, data.iloc[:0], data.iloc[:1], data * np.nan]:
        assert function(x) is None
    function(data.iloc[:2])
    function(data * 0 + 1)
    # Without dates it is None or it does not need them
    result = function(data.reset_index(drop=True))
    assert result is None or np.isfinite(result)
