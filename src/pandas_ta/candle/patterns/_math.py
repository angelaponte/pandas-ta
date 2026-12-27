# -*- coding: utf-8 -*-
"""Python version of the candle macros and settings of TA Lib.

Adapted from pandas-ta-classic (MIT), which translated them from the C code of
TA Lib (BSD 3-Clause). See LICENSE and THIRD_PARTY_LICENSES.
"""
from enum import IntEnum

import numpy as np
from numba import njit
from pandas import Series
from pandas_ta._typing import Callable, DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_scalar, v_series



# Enums (mirror TA-Lib ta_defs.h)


class RangeType(IntEnum):
    RealBody = 0
    HighLow = 1
    Shadows = 2


class CandleSetting(IntEnum):
    BodyLong = 0
    BodyVeryLong = 1
    BodyShort = 2
    BodyDoji = 3
    ShadowLong = 4
    ShadowVeryLong = 5
    ShadowShort = 6
    ShadowVeryShort = 7
    Near = 8
    Far = 9
    Equal = 10


# Default settings  (range_type, avg_period, factor)
# From TA-Lib ta_global.c  TA_CandleDefaultSettings

CANDLE_DEFAULTS = {
    CandleSetting.BodyLong: (RangeType.RealBody, 10, 1.0),
    CandleSetting.BodyVeryLong: (RangeType.RealBody, 10, 3.0),
    CandleSetting.BodyShort: (RangeType.RealBody, 10, 1.0),
    CandleSetting.BodyDoji: (RangeType.HighLow, 10, 0.1),
    CandleSetting.ShadowLong: (RangeType.RealBody, 0, 1.0),
    CandleSetting.ShadowVeryLong: (RangeType.RealBody, 0, 2.0),
    CandleSetting.ShadowShort: (RangeType.Shadows, 10, 1.0),
    CandleSetting.ShadowVeryShort: (RangeType.HighLow, 10, 0.1),
    CandleSetting.Near: (RangeType.HighLow, 5, 0.2),
    CandleSetting.Far: (RangeType.HighLow, 5, 0.6),
    CandleSetting.Equal: (RangeType.HighLow, 5, 0.05),
}


# CandleArrays — pre-computed numpy arrays + TA-Lib macro equivalents


class CandleArrays:
    """Holds pre-computed OHLC-derived numpy arrays (TA-Lib candle-macro
    equivalents) shared by the candlestick pattern implementations."""

    __slots__ = (
        "_ranges",
        "body_high",
        "body_low",
        "close",
        "color",
        "high",
        "hl_range",
        "low",
        "lower_shadow",
        "open",
        "real_body",
        "shadow_range",
        "upper_shadow",
    )

    def __init__(
        self,
        open_: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
    ) -> None:
        self.open = open_
        self.high = high
        self.low = low
        self.close = close

        self.body_high = np.maximum(close, open_)
        self.body_low = np.minimum(close, open_)
        self.real_body = np.abs(close - open_)
        self.upper_shadow = high - self.body_high
        self.lower_shadow = self.body_low - low
        self.hl_range = high - low
        self.shadow_range = self.upper_shadow + self.lower_shadow
        # +1 = bullish (close >= open), -1 = bearish
        self.color = np.where(close >= open_, 1, -1)

        # Pre-computed range array for each CandleSetting (eliminates
        # per-call range-type branching).
        _rt_arrays = {
            RangeType.RealBody: self.real_body,
            RangeType.HighLow: self.hl_range,
            RangeType.Shadows: self.shadow_range,
        }
        self._ranges = {s: _rt_arrays[CANDLE_DEFAULTS[s][0]] for s in CandleSetting}


# Lookback helper


def candle_avg_period(setting: CandleSetting) -> int:
    return CANDLE_DEFAULTS[setting][1]


def candles_ago(start: int, stop: int) -> Callable:
    """The candles ```start``` until ```stop```, and the ones before each one:

        ago = candles_ago(start, stop)
        close[ago(0)] > close[ago(2)]

    compares each close with the one of two candles before.
    """
    return lambda candles: slice(start - candles, stop - candles)


# Candle averages (TA_CANDLEAVERAGE with its rolling period total)


@njit(cache=True)
def _candle_average_nb(arr, period, lag, start_idx, factor, divisor, total, out):
    # TA-Lib's TA_CANDLEAVERAGE operation for operation, ```factor * (total / period)
    # / divisor```, then ```PeriodTotal += range[i - lag] - range[trailingIdx - lag]```.
    for i in range(start_idx, len(out)):
        out[i] = factor * (total / period) / divisor
        total += arr[i - lag] - arr[i - lag - period]


def candle_average(ca: CandleArrays, setting: CandleSetting, lag: int, start_idx: int) -> np.ndarray:
    """TA-Lib's ```TA_CANDLEAVERAGE(setting, PeriodTotal, i - lag)``` for every candle ```i```.

    Element ```i``` (for ```i >= start_idx```) is the setting's factor times the mean
    range of the ```period``` candles before candle ```i - lag```, or times that
    candle's own range when the period is 0, halved for the Shadows range type.
    It uses TA-Lib's arithmetic -- the total seeded left to right from 0, then
    ```factor * (total / period) / divisor``` -- so a candle that lands exactly on
    the threshold is judged as TA-Lib judges it. Elements before *start_idx*
    are NaN; patterns never read them.

    Raises:
        ValueError: if ```start_idx < lag + period```, which would read before
            the first candle.
    """
    range_type, period, factor = CANDLE_DEFAULTS[setting]
    if start_idx < lag + period:
        raise ValueError(f"candle_average() start_idx must be >= lag + period ({lag + period}) for {setting.name}, got {start_idx}")
    return period_average(ca._ranges[setting], period, factor, 2.0 if range_type == RangeType.Shadows else 1.0, lag, start_idx)


def period_average(arr: np.ndarray, period: int, factor: float, divisor: float, lag: int, start_idx: int) -> np.ndarray:
    """```TA_CANDLEAVERAGE``` arithmetic for an arbitrary *period* and *factor*.

    The engine behind :func:`candle_average`, for patterns whose period and
    factor are parameters rather than TA-Lib settings (```cdl_doji```). The caller
    guarantees ```start_idx >= lag + period```.
    """
    out = np.empty(len(arr))
    out[:start_idx] = np.nan
    if period == 0:
        out[start_idx:] = factor * arr[start_idx - lag : len(arr) - lag] / divisor
    else:
        # An infinite range makes the running total inf - inf = NaN, as in TA-Lib;
        # without numba the loop runs on numpy scalars, which warn about it.
        with np.errstate(invalid="ignore"):
            total = 0.0
            for value in arr[start_idx - lag - period : start_idx - lag]:
                total += value
            _candle_average_nb(arr, period, lag, start_idx, factor, divisor, total, out)
    return out


class Candles:
    """The candles without missing values, and which ones of the original ones
    they are. All of the patterns use the same."""

    __slots__ = ("arrays", "finite", "size")

    def __init__(self, open_: Series, high: Series, low: Series, close: Series):
        arrays = [x.to_numpy(dtype=float) for x in (open_, high, low, close)]
        self.finite = np.isfinite(np.vstack(arrays)).all(axis=0)
        self.size = int(self.finite.sum())
        if self.size < self.finite.size:
            arrays = [x[self.finite] for x in arrays]
        self.arrays = CandleArrays(*arrays)


def run_pattern(
    open_: Series, high: Series, low: Series, close: Series,
    detect: Callable, name: str,
    scalar: IntFloat = None, offset: Int = None, candles: Candles = None,
    **kwargs: DictLike
) -> Series:
    """Validates, runs ```detect``` and finishes the result of a pattern.

    Candles with a missing value are skipped, as if they were not in the data,
    and have a result of ```0```.

    Parameters:
        detect (Callable): ```detect(candles, out, **kwargs)``` sets the
            pattern signals of ```out``` to ```100```, ```-100``` ...
        name (str): Column name, like ```CDL_HAMMER```.
        candles (Candles): The same candles, if they are used more than once.
    """
    # Validate
    open_ = v_series(open_, 1)
    high = v_series(high, 1)
    low = v_series(low, 1)
    close = v_series(close, 1)

    if open_ is None or high is None or low is None or close is None:
        return

    scalar = v_scalar(scalar, 100)
    offset = v_offset(offset)

    # Calculate
    if candles is None:
        candles = Candles(open_, high, low, close)

    result = np.zeros(close.size)
    if candles.size > 0:
        found = np.zeros(candles.size)
        detect(candles.arrays, found, **kwargs)
        result[candles.finite] = 0.01 * scalar * found

    result = Series(result, index=close.index)

    # Offset
    if offset != 0:
        result = result.shift(offset)

    # Fill
    if "fillna" in kwargs:
        result.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    result.name = name
    result.category = "candle"

    return result
