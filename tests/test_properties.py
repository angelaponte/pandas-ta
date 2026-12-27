# -*- coding: utf-8 -*-
"""Rules that every indicator must obey, with TA Lib and without it"""
from inspect import Parameter, signature

import numpy as np
from pandas import DataFrame, Series
import pandas.testing as pdt
import pytest

import pandas_ta as ta
from pandas_ta.maps import Category, Imports

from .config import other_series, required_series, sample_data

OHLCV = ["open", "high", "low", "close", "volume"]
DATA = sample_data[OHLCV].iloc[-700:].astype(float)
NAMES = sorted(
    {name for names in Category.values() for name in names}
    | {"cdl_doji", "cdl_inside"}
)

# Their default formula differs from TA Lib's, see their documentation
DIFFERS_FROM_TALIB = ["stdev", "variance", "vidya", "zscore"]
# Every value depends on the previous one (or on the whole Series), so they
# end at a missing bar. With TA Lib this applies to most indicators.
NEEDS_EVERY_BAR = [
    "adaptive_cycle", "alligator", "ebsw", "fisher", "frama", "gator", "ha", "ht_dcperiod",
    "ht_dcphase", "ht_phasor", "ht_sine", "ht_trendline", "hwc", "hwma", "jma",
    "kama", "lrsi", "mama", "reflex", "smma", "ssf", "ssf3", "swak_2php",
    "swak_bp", "swak_butter", "swak_gauss", "swak_hp", "trendflex", "vidya"
]


@pytest.fixture(params=[True, False], ids=["talib", "native"])
def talib(request, monkeypatch):
    """Runs a test with TA Lib and also as if TA Lib is not installed"""
    monkeypatch.setitem(Imports, "talib", request.param)
    return request.param


def arguments(name: str, df: DataFrame) -> dict:
    if name in ["long_run", "short_run"]:
        return {"fast": ta.sma(df.close, 5), "slow": ta.sma(df.close, 20)}
    if name == "mavp":
        # Between 5 and 25 bars
        periods = 5.0 + np.arange(df.shape[0]) % 21
        return {"close": df.close.copy(), "periods": Series(periods, df.index)}

    return {
        x: df[x.strip("_")].copy() if x.strip("_") in OHLCV else other_series(x, df)
        for x in required_series(name)
    }


def run(indicator: str, df: DataFrame, **kwargs) -> DataFrame | None:
    result = getattr(ta, indicator)(**arguments(indicator, df), **kwargs)
    if indicator == "ichimoku":
        result = result[0] if result is not None else None
    return result.to_frame() if isinstance(result, Series) else result


def series_names(name: str) -> list[str]:
    """Additional Series that are required, besides ohlcv"""
    return [
        x for x in required_series(name) if x.strip("_") not in OHLCV
    ]


def equal(result: DataFrame, expected: DataFrame, **kwargs):
    # The names can include the arguments
    pdt.assert_frame_equal(
        result.astype(float).set_axis(range(result.shape[1]), axis=1),
        expected.astype(float).set_axis(range(expected.shape[1]), axis=1),
        check_names=False, check_freq=False, **kwargs
    )


def has(name: str, parameter: str) -> bool:
    return parameter in signature(getattr(ta, name)).parameters


def test_every_indicator_is_listed():
    # Every indicator of a category is also in Category
    # Patterns are listed as cdl_pattern, renko and vp have their own index
    helpers = [
        "breadth_counts", "cdl_doji", "cdl_inside", "depth_slope",
        "dollar_bars", "footprint", "imbalance_bars", "kagi",
        "line_break_bars", "pnf", "range_bars", "renko", "run_bars",
        "tick_bars", "volume_bars", "vp"
    ]
    patterns = {"cdl", "CDL_PATTERN_NAMES", *ta.candle.patterns_all}
    for category, names in Category.items():
        functions = set(getattr(ta, category).__all__) - {*helpers, *patterns}
        assert functions == set(names)
        assert set(ta.category_files(category)) <= {*names, *helpers}
        for name in names:
            assert callable(getattr(ta, name))
            assert callable(getattr(DataFrame().ta, name))


@pytest.mark.parametrize("name", NAMES)
def test_result(name, talib):
    args = arguments(name, DATA)
    originals = {k: v.copy() for k, v in args.items()}
    getattr(ta, name)(**args)
    for k, v in args.items():
        pdt.assert_series_equal(v, originals[k])  # Inputs are not modified

    result = run(name, DATA)
    assert isinstance(result, DataFrame)
    assert result.columns.is_unique
    assert result.index[0] >= DATA.index[0]
    if name != "session_range":  # Only one session with a bar per day
        assert result.notna().any().all()
    assert not np.isinf(result.astype(float).to_numpy()).any()


@pytest.mark.parametrize("name", [x for x in NAMES if has(x, "offset")])
def test_offset_and_fillna(name, talib):
    base = run(name, DATA)
    if base.shape[0] != DATA.shape[0]:
        pytest.skip("Has it's own index")
    equal(run(name, DATA, offset=2), base.astype(float).shift(2))
    equal(run(name, DATA, fillna=-7.0), base.astype(float).fillna(-7.0))
    equal(
        run(name, DATA, offset=2, fillna=-7.0),
        base.astype(float).shift(2).fillna(-7.0)
    )


@pytest.mark.parametrize("name", NAMES)
def test_no_look_ahead(name, talib):
    # Later bars must not change earlier results
    base, n = run(name, DATA), 650
    equal(run(name, DATA.iloc[:n]), base.loc[:DATA.index[n - 1]])


@pytest.mark.parametrize("name", NAMES)
def test_integer_prices(name, talib):
    df = (100 * DATA).round()
    equal(run(name, df.astype("int64")), run(name, df))


@pytest.mark.parametrize("name", [x for x in NAMES if x not in NEEDS_EVERY_BAR])
def test_missing_bar(name, monkeypatch):
    # A single missing bar does not erase all the following results
    monkeypatch.setitem(Imports, "talib", False)
    data = sample_data[OHLCV].iloc[-1000:].astype(float)
    df = data.copy()
    df.iloc[300] = np.nan
    base, result = run(name, data), run(name, df)
    valid = base.iloc[-50:].notna().any()
    assert result.iloc[-50:].notna().any()[valid].all()


@pytest.mark.parametrize("name", NAMES)
def test_short_and_flat_data(name, talib):
    # Neither of them crashes
    for n in [0, 1, 2, 3, 5, 14, 30]:
        run(name, DATA.iloc[:n])
        getattr(DATA.iloc[:n].copy().ta, name)(append=True)

    flat = DATA.copy()
    flat[["open", "high", "low", "close"]] = 100.0
    run(name, flat)
    run(name, flat.assign(volume=0.0))


@pytest.mark.parametrize("name", NAMES)
def test_dataframe_extension(name):
    extra = series_names(name)
    df = DATA.assign(**{
        k: v for k, v in arguments(name, DATA).items() if k in extra
    })
    result = getattr(df.ta, name)(**{x: x for x in extra})
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, Series):
        result = result.to_frame()
    pdt.assert_frame_equal(result, run(name, DATA))


@pytest.mark.parametrize(
    "name", [x for x in NAMES if x not in DIFFERS_FROM_TALIB]
)
def test_talib_equals_native(name, monkeypatch):
    df = sample_data[OHLCV].iloc[-1500:].astype(float)
    expected = run(name, df)
    monkeypatch.setitem(Imports, "talib", False)
    # The initial values of recursive indicators depend on their seed
    equal(run(name, df).iloc[800:], expected.iloc[800:], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_dataframe_method_passes_every_argument(name, monkeypatch):
    # DataFrame methods silently ignore unknown names, so check that every
    # parameter of the indicator arrives
    received = {}

    def recorder(*args, **kwargs):
        received.update(signature(original).bind(*args, **kwargs).arguments)
        received.update(received.pop("kwargs", {}))
        return (None, None) if name == "ichimoku" else None

    original = getattr(ta, name)
    monkeypatch.setattr(ta.core, name, recorder)
    extra = series_names(name)
    columns = ["open_", *OHLCV, "kwargs", *extra]
    expected = {
        x: f"<{x}>" for x in signature(original).parameters if x not in columns
    }
    df = DATA.assign(**{x: 1.0 for x in extra})
    getattr(df.ta, name)(**{x: x for x in extra}, **expected)
    assert {x: received.get(x) for x in expected} == expected


@pytest.mark.parametrize("scale", [2.0 ** -14, 2.0 ** 14])
@pytest.mark.parametrize("name", [
    # Decreases by a fixed amount per bar, the angle of a slope, distances with
    # one unit per bar, and steps on a spiral of prices
    x for x in NAMES
    if x not in ["decay", "gann_square9", "linregangle", "pfe"]
])
def test_does_not_depend_on_the_price_unit(name, scale, talib):
    # A price in another currency has the same signals. A column is either a
    # ratio, a price, or a price squared (variance).
    df = DATA.copy()
    df[OHLCV[:4]] *= scale
    expected, result = run(name, DATA), run(name, df)

    for i in range(expected.shape[1]):
        x = expected.iloc[:, i].to_numpy(dtype=float)
        y = result.iloc[:, i].to_numpy(dtype=float)
        # Pandas 2 rounds the kurtosis less precisely
        limit = 1e-6 * np.nanmax(np.abs(x), initial=0)
        assert any(
            np.allclose(y * k, x, rtol=1e-6, atol=limit, equal_nan=True)
            for k in [1, 1 / scale, scale, 1 / scale ** 2]
        ), expected.columns[i]


@pytest.mark.parametrize("name", [x for x in NAMES if has(x, "drift")])
def test_larger_drift_has_values(name, talib):
    # The longest warm up only gets a few bars longer
    expected = run(name, DATA).notna().any(axis=1).sum()
    assert run(name, DATA, drift=3).notna().any(axis=1).sum() >= expected - 10


def test_indicators_do_not_overwrite_columns(talib):
    # Only identical columns can have the same name
    columns = {}
    for name in NAMES:
        result = run(name, DATA)
        for column in result:
            x = result[column].astype(float)
            if column in columns:
                other, y = columns[column]
                assert x.equals(y), f"{column}: {other} and {name}"
            columns[column] = name, x
