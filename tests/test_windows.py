# -*- coding: utf-8 -*-
"""The compiled loops: the same results as calculating each window by itself,
and the same results as version 0.5.4, which had loops in Python."""
import tracemalloc
from inspect import Parameter, signature
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pandas_ta as ta
from pandas_ta.candle.patterns import PATTERNS
from pandas_ta.utils import _windows as w
from pandas_ta.utils._arrays import highest, lowest

nan, inf = np.nan, np.inf
RESULTS = Path(__file__).parent / "fixtures" / "results_0.5.4.npz"

# Without TA Lib. Each with its default arguments, and with these
CASES = {
    "alligator": {"jaw": 5, "teeth": 3, "lips": 2},
    "alma": {"length": 5},
    "aroon": {"length": 5},
    "atrts": {"length": 5, "ma_length": 8},
    "cci": {"length": 5},
    "cdl_inside": {"signed": True},
    "cdl_pattern": {"scalar": 10, "offset": 1},
    "cfo": {"length": 5},
    "cg": {"length": 5},
    "crsi": {"rank_length": 20},
    "cti": {"length": 5},
    "ebsw": {"initial_version": True},
    "exhc": {"show_all": False, "length": 2, "cap": 0},
    "fisher": {"length": 5, "signal": 3},
    "fosc": {"length": 5},
    "fwma": {"asc": False},
    "hilo": {"hold": False},
    "ht_dcperiod": {"offset": 1},
    "ht_dcphase": {"offset": 1},
    "ht_phasor": {"offset": 1},
    "ht_sine": {"offset": 1},
    "ht_trendmode": {"offset": 1},
    "hwc": {"scalar": 2, "na": 0.5},
    "hwma": {"na": 0.5, "nb": 0.3, "nc": 0.2},
    "inertia": {"length": 5},
    "jma": {"length": 20, "phase": 50},
    "kama": {"length": 5, "fast": 3, "slow": 20},
    "linreg": {"r": True, "length": 5},
    "linregangle": {"length": 5},
    "linregintercept": {"length": 5},
    "linregslope": {"length": 5},
    "mad": {"length": 10, "min_periods": 3},
    "maxindex": {"length": 5},
    "minindex": {"length": 5},
    "po": {"length": 5},
    "psar": {"af0": 0.05, "af": 0.03, "max_af": 0.3},
    "pwma": {"asc": False},
    "qqe": {"length": 5, "smooth": 3, "bands": True},
    "roc": {"length": 3, "scalar": 1},
    "rsx": {"length": 5},
    "rvgi": {"length": 5, "swma_length": 3},
    "sinwma": {"length": 5},
    "sma": {"length": 40},
    "smma": {"length": 5},
    "stc": {"tc_length": 5, "fast": 5, "slow": 8},
    "supertrend": {"length": 3, "multiplier": 1},
    "swma": {"length": 5},
    "tsf": {"length": 5},
    "vwma": {"length": 40},
    "wma": {"length": 40, "asc": False},
}


# The first results of these have changed since then: they were made up, or the
# start of a recursion had a large effect. So they are compared at the end of a
# longer DataFrame, where it does not have any.
NEW_START = [
    "atrts", "crsi", "ebsw", "fisher", "ht_trendmode", "hwc", "qqe", "rsx",
    "stc", "supertrend"
]
# A missing bar does not change the results after it any more
SKIPS_MISSING = [
    "alligator", "atrts", "crsi", "ebsw", "fisher", "ht_dcperiod",
    "ht_dcphase", "ht_phasor", "ht_sine", "ht_trendmode", "hwc", "hwma", "jma",
    "kama", "psar", "rsx", "smma", "stc", "supertrend"
]


def prices(missing: bool = False, bars: int = 130) -> pd.DataFrame:
    """```close``` moves in steps of 0.25, so there are equal values"""
    r = np.random.default_rng(54)
    close = 100 + np.round(r.normal(0, 4, bars).cumsum()) / 4
    open_ = np.r_[100, close[:-1]]
    df = pd.DataFrame({
        "open": open_,
        "high": np.maximum(open_, close) + r.integers(0, 5, bars) / 4,
        "low": np.minimum(open_, close) - r.integers(0, 5, bars) / 4,
        "close": close,
        "volume": r.integers(100, 999, bars).astype(float),
    }, index=pd.date_range("2024-01-01", periods=bars))
    if missing:
        df.iloc[:3] = nan
        df.iloc[70] = nan
    return df


def calculate(name: str, df: pd.DataFrame, **kwargs) -> np.ndarray:
    function = getattr(ta, name)
    required = [
        key for key, value in signature(function).parameters.items()
        if value.default is Parameter.empty and key.strip("_") in df
    ]
    if "talib" in signature(function).parameters:
        kwargs["talib"] = False
    result = function(**{x: df[x.strip("_")] for x in required}, **kwargs)
    return np.asarray(result, dtype=float).reshape(len(df), -1)


@pytest.fixture
def no_talib(monkeypatch):
    monkeypatch.setitem(ta.Imports, "talib", False)


@pytest.fixture(scope="module")
def recorded():
    with np.load(RESULTS, allow_pickle=False) as data:
        return dict(data)


def close_to(result, expected):
    np.testing.assert_allclose(
        result, expected, rtol=1e-9,
        atol=1e-10 * np.max(np.abs(expected[np.isfinite(expected)]), initial=0)
    )


@pytest.mark.parametrize("name,default,missing", [
    (x, default, missing) for x in CASES
    for default in [True, False] for missing in [False, True]
    if not missing or x not in [*SKIPS_MISSING, "inertia", "qqe"]
])
def test_same_results_as_0_5_4(name, default, missing, recorded, no_talib):
    kwargs = {} if default else CASES[name]
    if name in NEW_START:
        result = calculate(name, prices(bars=600), **kwargs)[-60:]
        expected = recorded[f"{name}-{int(default)}-end"]
    else:
        result = calculate(name, prices(missing), **kwargs)
        expected = recorded[f"{name}-{int(default)}-{int(missing)}"]
    assert missing or np.isfinite(expected).any()
    close_to(result, expected)


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("name", SKIPS_MISSING)
def test_missing_bars_do_not_change_the_others(name, default, no_talib):
    kwargs = {} if default else {**CASES[name], "offset": 0}
    df = prices(missing=True)
    known = df.notna().all(axis=1).to_numpy()
    result = calculate(name, df, **kwargs)
    assert np.isnan(result[~known]).all()
    close_to(result[known], calculate(name, df[known], **kwargs))


# Each window by itself

r = np.random.default_rng(1)
walk = 100 + r.normal(size=90).cumsum()
gaps = walk.copy()
gaps[:4] = gaps[40] = gaps[55:58] = nan
spike = walk.copy()
spike[30] = 1e9
flat = walk.copy()
flat[25:60] = 101.1
DATA = {
    "walk": walk, "gaps": gaps, "spike": spike, "flat": flat,
    "ties": np.round(walk), "rising": np.arange(90.0),
    "falling": -np.arange(90.0), "short": walk[:4], "one": walk[:1],
}
LENGTHS = [1, 2, 3, 7, 30, 90]


def windows(x, n, function):
    """The function of each window without missing values"""
    result = np.full(x.size, nan)
    for i in range(n - 1, x.size):
        window = x[i - n + 1:i + 1]
        if not np.isnan(window).any():
            result[i] = function(window)
    return result


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_rolling_dot(data, n):
    weights = np.arange(1, n + 1) / n
    np.testing.assert_allclose(
        w.rolling_dot(DATA[data], weights),
        windows(DATA[data], n, lambda x: (x * weights).sum()), rtol=1e-12
    )


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", [*DATA, "infinite"])
def test_rolling_mean(data, n, weighted):
    x = DATA.get(data)
    if x is None:
        x = walk.copy()
        x[[20, 50]] = inf
    weights = np.arange(1, n + 1) if weighted else np.ones(n)
    np.testing.assert_allclose(
        w.nb_rolling_mean(x, n, weighted),
        windows(x, n, lambda y: (y * weights).sum() / weights.sum()),
        rtol=1e-9, atol=1e-12
    )


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("price", [101.1, 0.1, 33.337, 1.1e-7])
def test_mean_of_equal_values(price, n, no_talib):
    """Without a rounding error, since prices are compared with averages"""
    x = pd.Series([price] * 90)
    for function in (ta.sma, ta.wma):
        assert (function(x, n).iloc[n - 1:] == price).all()


@pytest.mark.parametrize("missing", [False, True])
def test_shared_candles(missing, no_talib):
    """All of the patterns together, and each one by itself"""
    df = prices(missing)
    candles = df.open, df.high, df.low, df.close
    together = ta.cdl_pattern(*candles)
    for name, function in PATTERNS.items():
        pd.testing.assert_series_equal(
            together[f"CDL_{name.upper()}"], function(*candles)
        )


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", [*DATA, "infinite"])
def test_rolling_extreme(data, n, largest):
    """The most recent one of equal values"""
    x = DATA.get(data)
    if x is None:
        x = walk.copy()
        x[[20, 22]], x[50] = inf, -inf
    extreme = max if largest else min
    ago = windows(x, n, lambda y: list(y[::-1]).index(extreme(y)))
    np.testing.assert_array_equal(
        w.nb_rolling_extreme(x, n, largest), np.arange(x.size) - ago
    )
    function = highest if largest else lowest
    np.testing.assert_array_equal(function(x, n), windows(x, n, extreme))


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_rolling_mad(data, n):
    x = DATA[data]
    for min_periods in {n, (n + 1) // 2, 1, 0}:
        expected = pd.Series(x).rolling(n, min_periods=min_periods).apply(
            lambda y: np.abs(y - y.mean()).mean(), raw=True
        ).to_numpy()
        np.testing.assert_allclose(
            w.nb_rolling_mad(x, n, min_periods), expected,
            rtol=1e-9, atol=1e-12
        )


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("data", DATA)
def test_rolling_rank(data, n):
    x = DATA[data]
    expected = np.full(x.size, nan)
    for i in range(n, x.size):
        if not np.isnan(x[i - n:i + 1]).any():
            expected[i] = 100 * np.mean(x[i - n:i] < x[i])
    np.testing.assert_array_equal(w.nb_rolling_rank(x, n), expected)


@pytest.mark.parametrize("n", LENGTHS[1:])
@pytest.mark.parametrize("data", DATA)
def test_rolling_linreg(data, n):
    x, y = np.arange(1, n + 1), DATA[data]
    slopes, intercepts = w.nb_rolling_linreg(y, n, False)
    scale = np.nanmax(np.abs(y))
    expected = windows(y, n, lambda z: np.polyfit(x, z, 1)[0])
    np.testing.assert_allclose(slopes, expected, rtol=1e-9, atol=1e-12 * scale)
    expected = windows(y, n, lambda z: np.polyfit(x, z, 1)[1])
    np.testing.assert_allclose(
        intercepts, expected, rtol=1e-9, atol=1e-12 * scale
    )


@pytest.mark.parametrize("n", LENGTHS[1:])
@pytest.mark.parametrize("data", DATA)
def test_rolling_correlation(data, n):
    """It is 0 if all of the values are equal"""
    x = np.arange(1, n + 1)
    result = w.nb_rolling_linreg(DATA[data], n, True)[0]
    expected = windows(
        DATA[data], n,
        lambda y: 0 if np.ptp(y) == 0 else np.corrcoef(x, y)[0, 1]
    )
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-10)


def test_linreg_has_no_trace_of_previous_values():
    """Other than with running sums, a large value has no effect on the
    windows without it, and errors do not add up"""
    y = 1 + np.random.default_rng(2).random(200_000) / 100
    y[1000] = 1e15
    n = 14
    result = w.nb_rolling_linreg(y, n, False)[0]
    for i in (999, 1000 + n, 1000 + 2 * n, 199_999):
        window = y[i - n + 1:i + 1]
        expected = np.polyfit(np.arange(n), window, 1)[0]
        assert result[i] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_input_is_not_modified(name, no_talib):
    df = prices()
    calculate(name, df)
    pd.testing.assert_frame_equal(df, prices())


def test_series_with_different_sizes():
    """Compiled code must not read after the end of an array"""
    df = prices().reset_index(drop=True)
    with pytest.raises(ValueError):
        ta.hilo(df.high.iloc[:60], df.low, df.close)
    with pytest.raises(ValueError):
        ta.psar(df.high, df.low.iloc[:60])
    # With dates, only the bars of the first one count
    df = prices()
    pd.testing.assert_frame_equal(
        ta.hilo(df.high.iloc[:60], df.low, df.close), ta.hilo(
            df.high.iloc[:60], df.low.iloc[:60], df.close.iloc[:60]
        )
    )


@pytest.mark.parametrize("name", [
    "alma", "aroon", "cti", "linreg", "mad", "maxindex", "minindex",
    "minmaxindex", "sinwma",
])
def test_memory_does_not_depend_on_the_length(name, no_talib):
    """A table with every window of 500 bars would need 200 MB"""
    x = pd.Series(np.random.default_rng(3).random(50_000))
    df = pd.DataFrame({"high": x + 1, "low": x, "close": x})
    calculate(name, df.iloc[:600], length=500)  # Compile
    tracemalloc.start()
    try:
        calculate(name, df, length=500)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20e6


@pytest.mark.parametrize("n", [2, 5, 14, 30, 63])
@pytest.mark.parametrize("price", [50, 101.1, 33.337, 1.1e-7, 12345.678])
def test_cci_of_equal_prices(price, n):
    """It is 0, like with TA Lib, and not a division by a rounding error"""
    x = pd.Series(walk * price / 100)
    x = pd.concat([x, pd.Series([float(price)] * 90), x], ignore_index=True)
    result = ta.cci(x, x, x, length=n, talib=False)
    assert (result.iloc[90 + n - 1:180] == 0).all()
    assert result.iloc[:n - 1].isna().all()
    others = np.r_[result.iloc[n - 1:90], result.iloc[180:]]
    assert np.isfinite(others).all() and (others != 0).all()
    if ta.Imports["talib"]:
        expected = ta.cci(x, x, x, length=n, talib=True)
        # Next to equal prices, TA Lib has the rounding errors of its sums
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("rows", [1, 2, 20])
def test_percent_rank_of_short_series(rows):
    x = pd.Series(np.arange(1.0, rows + 1))
    result = ta.utils.percent_rank(x, 20)
    assert len(result) == rows and np.isnan(result).all()


@pytest.mark.parametrize("min_periods", [-1, 11])
def test_mad_min_periods(min_periods):
    with pytest.raises(ValueError):
        ta.mad(prices().close, length=10, min_periods=min_periods)
