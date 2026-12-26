# -*- coding: utf-8 -*-
"""The candle patterns written in Python must find the same as TA Lib"""
import numpy as np
from pandas import Series
import pandas.testing as pdt
import pytest
import talib as tal

import pandas_ta as ta
from pandas_ta.candle.patterns import PATTERNS

from .config import sample_data

DATA = [sample_data[x].astype(float) for x in ["open", "high", "low", "close"]]


def candles(seed: int, size: int, trend: float) -> list[Series]:
    """Candles with very different bodies, shadows and gaps, so that all the
    patterns occur. ```trend``` is how often a color is repeated."""
    rng = np.random.default_rng(seed)
    body = rng.choice(
        [0, 0.02, 0.1, 0.5, 1, 2, 4], size,
        p=[0.12, 0.1, 0.15, 0.2, 0.2, 0.13, 0.1]
    )
    repeat, flip = rng.random(size) < trend, rng.choice([-1.0, 1.0], size)
    gap = rng.choice([0, 0, 0.02, -0.02, 0.3, -0.3, 1, -1, 2, -2], size)

    open_, close = np.empty(size), np.empty(size)
    color, price = 1.0, 1000.0
    for i in range(size):
        color = color if repeat[i] else flip[i]
        open_[i] = price + gap[i]
        close[i] = open_[i] + color * body[i]
        price = close[i] if 500 <= close[i] <= 1500 else 1000.0

    shadows = [0, 0, 0, 0.02, 0.1, 1, 3]
    high = np.maximum(open_, close) + rng.choice(shadows, size)
    low = np.minimum(open_, close) - rng.choice(shadows, size)
    return [Series(np.round(x, 2)) for x in [open_, high, low, close]]


# It is too rare in the generated candles
MAT_HOLD = [Series(x) for x in [
    [100.0, 96.0, 94.5, 97.5, 97.52, 99.52, 103.5, 103.6, 105.6, 105.64,
     107.64, 107.62, 107.74, 112.74, 112.26, 110.96, 111.48],
    [100.02, 99.5, 98.5, 97.54, 99.52, 103.52, 103.6, 104.6, 105.72, 112.64,
     107.74, 107.72, 111.76, 112.76, 112.26, 111.46, 114.48],
    [95.0, 95.98, 91.5, 96.5, 97.52, 99.52, 103.5, 103.6, 105.5, 102.64,
     107.62, 107.62, 107.72, 112.14, 111.26, 110.96, 110.48],
    [98.0, 96.5, 95.5, 97.52, 99.52, 103.52, 103.6, 104.6, 105.62, 109.64,
     107.64, 107.72, 111.74, 112.24, 111.26, 111.46, 113.48]
]]
GENERATED = [candles(1, 60_000, 0.5), candles(2, 60_000, 0.8)]


@pytest.mark.parametrize("name", PATTERNS)
def test_pattern_equals_talib(name):
    talib_pattern, total = getattr(tal, f"CDL{name.upper()}"), 0
    for ohlc in [DATA, MAT_HOLD, *GENERATED]:
        result = getattr(ta, f"cdl_{name}")(*ohlc)
        assert result.name == f"CDL_{name.upper()}"
        expected = talib_pattern(*ohlc)
        pdt.assert_series_equal(
            result, expected, check_names=False, check_dtype=False
        )
        total += (expected != 0).sum()
    assert total > 0  # The comparison above had at least one pattern


def test_every_pattern_of_talib_exists():
    names = {x[3:].lower() for x in dir(tal) if x.startswith("CDL")}
    assert names <= set(ta.CDL_PATTERN_NAMES)
    assert set(PATTERNS) == set(ta.CDL_PATTERN_NAMES) - {"doji", "inside"}


def test_cdl_pattern_with_and_without_talib(monkeypatch):
    expected = ta.cdl_pattern(*DATA, talib=True)
    pdt.assert_frame_equal(
        ta.cdl_pattern(*DATA, talib=False), expected, check_dtype=False
    )
    monkeypatch.setitem(ta.Imports, "talib", False)
    pdt.assert_frame_equal(
        ta.cdl_pattern(*DATA), expected, check_dtype=False
    )


@pytest.mark.parametrize("name", ["engulfing", "hammer", "morningstar"])
def test_scalar_offset_and_fillna(name):
    pattern = getattr(ta, f"cdl_{name}")
    expected = pattern(*DATA)
    pdt.assert_series_equal(
        pattern(*DATA, scalar=1), expected / 100, check_dtype=False
    )
    pdt.assert_series_equal(
        pattern(*DATA, offset=2, fillna=7), expected.shift(2).fillna(7),
        check_dtype=False
    )


@pytest.mark.parametrize("name", PATTERNS)
def test_pattern_uses_no_later_bars_and_accepts_short_data(name):
    pattern, ohlc = getattr(ta, f"cdl_{name}"), [x.iloc[-300:] for x in DATA]
    expected = pattern(*ohlc)
    for size in [0, 1, 2, 5, 12, 100, 299]:
        result = pattern(*[x.iloc[:size] for x in ohlc])
        if result is not None:
            pdt.assert_series_equal(
                result, expected.iloc[:size], check_dtype=False,
                check_freq=False
            )


def test_missing_candle_only_affects_near_candles():
    ohlc = [x.copy() for x in GENERATED[0]]
    for x in ohlc:
        x.iloc[1000] = np.nan
    result = ta.cdl_hammer(*ohlc)
    expected = ta.cdl_hammer(*GENERATED[0])
    pdt.assert_series_equal(result.iloc[1020:], expected.iloc[1020:])


def test_extension(df):
    result = df.ta.cdl_hammer(append=True)
    assert df.columns[-1] == "CDL_HAMMER"
    pdt.assert_series_equal(
        result, ta.cdl_hammer(df.open, df.high, df.low, df.close)
    )


def test_signed_inside():
    result = ta.cdl_inside(*DATA, signed=True)
    pdt.assert_series_equal(result.abs(), ta.cdl_inside(*DATA))
    down = DATA[3] < DATA[0]
    assert (result[down] <= 0).all() and (result[down] < 0).any()
    assert (result[~down] >= 0).all() and (result[~down] > 0).any()
    for talib in [True, False]:
        pattern = ta.cdl_pattern(*DATA, name="inside", signed=True, talib=talib)
        pdt.assert_series_equal(pattern["CDL_INSIDE"], result)
