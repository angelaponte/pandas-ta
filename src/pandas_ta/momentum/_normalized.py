# -*- coding: utf-8 -*-
"""Normalized momentum: ranks, ratios to the volatility and bounded scales."""
from numba import njit
from numpy import abs as np_abs
from numpy import empty, isnan, median, nan, tanh, where
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import (
    divide, ema, highest, shift, sma, total, v_arrays, wilder_atr, wilder_rsi
)
from pandas_ta.utils._result import finish


__all__ = [
    "accel", "dv2", "dvi", "eam", "ift_rsi", "msr", "pzo", "siroc", "snr",
    "value_charts", "vbm"
]

# Below this a difference between two ratios is only a rounding error
TINY = 1e-12


def accel(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Price Acceleration

    The second difference of the price: the momentum minus the momentum
    ```length``` bars before. Above zero the price gains speed upwards, below
    zero downwards.

    Sources:
        * The second difference of the price

    See Also:
        ```mom```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 1))
    arrays = v_arrays(2 * length + 1, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    change = c - shift(c, length)
    result = change - shift(change, length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"ACCEL_{length}", "momentum", close.index, offset, kwargs
    )


def dv2(
    high: Series, low: Series, close: Series, length: Int = None,
    rank_length: Int = None, detrend: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """DV2

    The rank (0 to 100) of the average position of the close relative to the
    middle of the bar. Low values follow weak closes, high values strong ones.
    With ```detrend``` the average of so many bars is subtracted before the
    ranking, which removes the trend: this is the DVO.

    Sources:
        * David Varadi, "DV2", CSS Analytics, 2009
        * David Varadi, "De-trending Indicators", CSS Analytics, 2011

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period of the average. Default: ```2```
        rank_length (int): The period of the rank. Default: ```252```
        detrend (int): The period of the average that is subtracted, 0 for
            none. Default: ```0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 2))
    rank_length = int(v_pos_default(rank_length, 252))
    detrend = int(v_lowerbound(detrend, 0, 0))
    arrays = v_arrays(length + rank_length + detrend, high, low, close)
    if arrays is None:
        return None
    h, l, c = arrays

    # Calculate
    x = sma(divide(c, 0.5 * (h + l)), length)
    name = f"DV2_{length}_{rank_length}"
    if detrend > 0:
        x = x - sma(x, detrend)
        name = f"DVO_{length}_{rank_length}_{detrend}"
    result = nb_rank(x, rank_length)

    # Offset, Fill, Name and Category
    return finish(result, name, "momentum", high.index, offset, kwargs)


@njit(cache=True)
def nb_rank(x, n):
    """Percentage of the n values before each bar that are smaller.

    For ratios of prices: values that differ by less than TINY are equal.
    """
    size = x.size
    result = empty(size)
    valid = 0
    for i in range(size):
        result[i] = nan
        valid = 0 if isnan(x[i]) else valid + 1
        if valid > n:
            smaller = 0
            for j in range(i - n, i):
                if x[j] < x[i] - TINY:
                    smaller += 1
            result[i] = 100.0 * smaller / n
    return result


def dvi(
    close: Series, length: Int = None, weight: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """DV Intermediate Oscillator

    Combines the rank of the size of the recent returns (magnitude) with the
    rank of the number of rising and falling bars (stretch), 0 to 100. Below
    50 the price is low, after losses; above 50 it is high, after gains.

    Sources:
        * David Varadi, "DVI", CSS Analytics, 2009

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the ranks. Default: ```252```
        weight (float): The weight of the magnitude, above 0 and up to 1. The
            stretch has the rest. Default: ```0.8```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: the oscillator, the rank of the magnitude,
            the rank of the stretch
    """
    # Validate
    length = int(v_pos_default(length, 252))
    weight = v_scalar(weight, 0.8)
    if not 0 < weight <= 1:
        weight = 0.8
    arrays = v_arrays(length + 106, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    r = divide(c, sma(c, 3)) - 1
    m = sma(0.5 * (sma(r, 5) + 0.1 * sma(r, 100)), 5)

    previous = shift(c)
    b = where(c > previous, 1.0, -1.0)
    b[isnan(c) | isnan(previous)] = nan
    s = sma(0.5 * (total(b, 10) + 0.1 * total(b, 100)), 2)

    magnitude = nb_rank(m, length)
    stretch = nb_rank(s, length)
    data = {
        f"DVI_{length}": weight * magnitude + (1 - weight) * stretch,
        f"DVIm_{length}": magnitude,
        f"DVIs_{length}": stretch
    }

    # Offset, Fill, Name and Category
    return finish(
        data, f"DVI_{length}", "momentum", close.index, offset, kwargs
    )


def eam(
    close: Series, length: Int = None, error_length: Int = None,
    ma_length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Error-Adjusted Momentum

    The average of the returns, each divided by the recent error of a simple
    forecast, so that returns count less when they are hard to predict. Above
    zero the trend is up, below zero down.

    Sources:
        * David Varadi, "Error-Adjusted Momentum", CSS Analytics, 2014

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the forecast. Default: ```10```
        error_length (int): The period of the error. Default: ```10```
        ma_length (int): The period of the average. Default: ```200```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 10))
    error_length = int(v_pos_default(error_length, 10))
    ma_length = int(v_pos_default(ma_length, 200))
    arrays = v_arrays(length + error_length + ma_length + 1, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    r = divide(c, shift(c)) - 1
    error = sma(np_abs(r - shift(sma(r, length))), error_length)
    error[error < TINY] = 0.0
    result = sma(divide(r, error, 0.0), ma_length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"EAM_{length}_{error_length}_{ma_length}", "momentum",
        close.index, offset, kwargs
    )


def ift_rsi(
    close: Series, length: Int = None, smooth: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Inverse Fisher Transform of the RSI

    Moves a smoothed RSI towards -1 or 1, which makes its turns clear. Buy if
    it rises above -0.5 or 0.5, sell if it falls below them.

    Sources:
        * John Ehlers, "The Inverse Fisher Transform", 2004

    See Also:
        ```fisher_rsi```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the RSI. Default: ```5```
        smooth (int): The period of the weighted average. Default: ```9```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 5))
    smooth = int(v_pos_default(smooth, 9))
    arrays = v_arrays(length + smooth, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    x = 0.1 * (wilder_rsi(c - shift(c), length) - 50)
    # With TA-Lib a missing bar would remove more results than its windows
    w = ma("wma", Series(x, index=close.index), length=smooth, talib=False)
    if w is None:
        return None
    # The same as (exp(2w) - 1) / (exp(2w) + 1)
    result = tanh(w.to_numpy())

    # Offset, Fill, Name and Category
    return finish(
        result, f"IFTRSI_{length}_{smooth}", "momentum", close.index,
        offset, kwargs
    )


def msr(
    high: Series, low: Series, close: Series, length: Int = None,
    max_length: Int = None, rank_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """MSR

    The rank (0 to 100) of the distance between the median price of the last
    bars and the highest high. High values show an uptrend, low values a
    price far below its high.

    Sources:
        * David Varadi, "A New Trend Indicator: MSR", CSS Analytics, 2010

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period of the median. Default: ```10```
        max_length (int): The period of the highest high. Default: ```20```
        rank_length (int): The period of the rank. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 10))
    max_length = int(v_pos_default(max_length, 20))
    rank_length = int(v_pos_default(rank_length, 252))
    arrays = v_arrays(max(length, max_length) + rank_length, high, low, close)
    if arrays is None:
        return None
    h, l, c = arrays

    # Calculate
    top = highest(h, max_length)
    x = divide(nb_median(h, l, c, length) - top, top)
    result = nb_rank(x, rank_length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"MSR_{length}_{max_length}_{rank_length}", "momentum",
        high.index, offset, kwargs
    )


@njit(cache=True)
def nb_median(high, low, close, n):
    """Median of all the highs, lows and closes of each window."""
    size = close.size
    result = empty(size)
    window = empty(3 * n)
    valid = 0
    for i in range(size):
        result[i] = nan
        # A ring: the order does not matter for the median
        k = 3 * (i % n)
        window[k] = high[i]
        window[k + 1] = low[i]
        window[k + 2] = close[i]
        missing = isnan(high[i]) or isnan(low[i]) or isnan(close[i])
        valid = 0 if missing else valid + 1
        if valid >= n:
            result[i] = median(window)
    return result


def pzo(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Price Zone Oscillator

    The average of the close, counted as negative on falling bars, as a
    percentage of the average close, -100 to 100. High values are overbought,
    low values oversold.

    Sources:
        * Walid Khalil and David Steckler, "Entering the Price Zone", Stocks
          & Commodities, June 2011

    See Also:
        ```vzo```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 14))
    arrays = v_arrays(length + 1, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    previous = shift(c)
    missing = isnan(c) | isnan(previous)
    signed = where(c > previous, c, -c)
    signed[missing] = nan
    # Both averages start on the same bar and skip the same bars
    price = where(missing, nan, c)
    result = 100 * divide(ema(signed, length), ema(price, length))

    # Offset, Fill, Name and Category
    return finish(
        result, f"PZO_{length}", "momentum", close.index, offset, kwargs
    )


def siroc(
    close: Series, length: Int = None, smooth: Int = None,
    rsi_length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Smoothed Indexed Rate of Change

    The RSI of a smoothed rate of change, 0 to 100. The rate compares the
    price and its average with the average ```length``` bars before. High
    values are overbought, low values oversold.

    Sources:
        * A momentum oscillator known from charts

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the average and of the rate of change.
            Default: ```30```
        smooth (int): The period of the smoothing. Default: ```15```
        rsi_length (int): The period of the RSI. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 30))
    smooth = int(v_pos_default(smooth, 15))
    rsi_length = int(v_pos_default(rsi_length, 14))
    arrays = v_arrays(2 * length + smooth + rsi_length, close)
    if arrays is None:
        return None
    c, = arrays

    # Calculate
    average = ema(c, length)
    s = ema(divide(c - average, shift(average, length)), smooth)
    result = wilder_rsi(s - shift(s), rsi_length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"SIROC_{length}_{smooth}_{rsi_length}", "momentum",
        close.index, offset, kwargs
    )


def snr(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Signal to Noise Ratio

    The size of the price change over ```length``` bars, up or down, divided
    by the Average True Range. High values show a clear trend, values near
    zero a price that goes nowhere.

    Sources:
        * The change of the price in units of the Average True Range

    See Also:
        ```er```, ```vbm```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 14))
    arrays = v_arrays(length + 1, high, low, close)
    if arrays is None:
        return None
    h, l, c = arrays

    # Calculate
    change = np_abs(c - shift(c, length))
    result = divide(change, wilder_atr(h, l, c, length))

    # Offset, Fill, Name and Category
    return finish(
        result, f"SNR_{length}", "momentum", high.index, offset, kwargs
    )


def value_charts(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Value Charts

    The prices of the bar relative to the average middle price, in units of a
    fifth of the average range. Above 8 the price is very high, below -8 very
    low.

    Sources:
        * Mark W. Helweg and David C. Stendahl, "Dynamic Trading Indicators",
          2002

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: the relative open, high, low and close
    """
    # Validate
    length = int(v_pos_default(length, 5))
    arrays = v_arrays(length, open_, high, low, close)
    if arrays is None:
        return None
    o, h, l, c = arrays

    # Calculate
    axis = sma(0.5 * (h + l), length)
    unit = sma(h - l, length) / 5
    data = {
        f"VCo_{length}": divide(o - axis, unit),
        f"VCh_{length}": divide(h - axis, unit),
        f"VCl_{length}": divide(l - axis, unit),
        f"VCc_{length}": divide(c - axis, unit)
    }

    # Offset, Fill, Name and Category
    return finish(
        data, f"VC_{length}", "momentum", open_.index, offset, kwargs
    )


def vbm(
    high: Series, low: Series, close: Series, length: Int = None,
    atr_length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volatility-Based Momentum

    The price change over ```length``` bars, divided by the Average True
    Range, so that markets with a different volatility can be compared. Above
    zero the trend is up, below zero down.

    Sources:
        * Rate of change in units of the Average True Range

    See Also:
        ```roc```, ```snr```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period of the change. Default: ```22```
        atr_length (int): The period of the Average True Range.
            Default: ```65```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = int(v_pos_default(length, 22))
    atr_length = int(v_pos_default(atr_length, 65))
    arrays = v_arrays(max(length + 1, atr_length), high, low, close)
    if arrays is None:
        return None
    h, l, c = arrays

    # Calculate
    atr = wilder_atr(h, l, c, atr_length)
    result = divide(c - shift(c, length), atr)

    # Offset, Fill, Name and Category
    return finish(
        result, f"VBM_{length}_{atr_length}", "momentum", high.index,
        offset, kwargs
    )
