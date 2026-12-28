# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Cycle indicators from the R community"""
from numba import njit
from numpy import (
    clip,
    cos,
    exp,
    floor,
    full,
    isnan,
    nan,
    pi,
    sin,
    sqrt,
    where,
    zeros
)
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from .ht_dcperiod import ht_dcperiod
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    divide,
    highest,
    lowest,
    shift,
    sma,
    v_arrays
)
from pandas_ta.utils._memory import v_memory
from pandas_ta.utils._result import finish

__all__ = [
    "acp",
    "adaptive_cycle",
    "cyber",
    "decycler",
    "decycler_osc",
    "ehlers_stoch",
    "emd",
    "itrend",
]


@njit(cache=True)
def nb_highpass(x, n):
    """Ehlers's high pass filter with two poles"""
    result = full(x.size, nan)
    angle = 0.707 * 2 * pi / n
    a = (cos(angle) + sin(angle) - 1) / cos(angle)
    x1 = x2 = nan
    hp1 = hp2 = 0.0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        hp = 0.0
        if not isnan(x2):
            hp = (1 - a / 2) ** 2 * (x[i] - 2 * x1 + x2) \
                + 2 * (1 - a) * hp1 - (1 - a) ** 2 * hp2
        x2, x1, hp2, hp1 = x1, x[i], hp1, hp
        result[i] = hp
    return result


@njit(cache=True)
def nb_roofing(x, low, high):
    """Ehlers's high pass filter with one pole and his super smoother"""
    result = full(x.size, nan)
    angle = 2 * pi / high
    a = (cos(angle) + sin(angle) - 1) / cos(angle)
    r = exp(-sqrt(2) * pi / low)
    c2, c3 = 2 * r * cos(sqrt(2) * pi / low), -r * r
    x1 = y1 = y2 = nan
    hp1 = 0.0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        hp = 0.0 if isnan(x1) else (1 - a / 2) * (x[i] - x1) + (1 - a) * hp1
        y = hp
        if not isnan(y2):
            y = (1 - c2 - c3) * (hp + hp1) / 2 + c2 * y1 + c3 * y2
        x1, hp1, y2, y1 = x[i], hp, y1, y
        result[i] = y
    return result


def decycler(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Simple Decycler

    John Ehlers's trend without lag: the ```close``` minus its cycles that are
    shorter than the period, from a high pass filter with two poles.

    Sources:
        * John F. Ehlers, "Decyclers", Technical Analysis of Stocks &
          Commodities, September 2015

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Longest cycle that is removed, more than 2. Default:
            ```125```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 2, 125)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        c - nb_highpass(c, length), f"DECYCLER_{length}", "cycle", close.index,
        offset, kwargs
    )


def decycler_osc(
    close: Series, fast: Int = None, slow: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Decycler Oscillator

    John Ehlers's difference of a fast and a slow ```decycler```. It crosses
    zero when the trend changes.

    Sources:
        * John F. Ehlers, "Decyclers", Technical Analysis of Stocks &
          Commodities, September 2015

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Cycles of the fast one, more than 2. Default: ```100```
        slow (int): Cycles of the slow one, more than 2. Default: ```125```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = v_lowerbound(fast, 2, 100)
    slow = v_lowerbound(slow, 2, 125)
    data = v_arrays(max(fast,slow), close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_highpass(c, slow) - nb_highpass(c, fast), f"DECOSC_{fast}_{slow}",
        "cycle", close.index, offset, kwargs
    )


def cyber(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Cyber Cycle

    John Ehlers's filter that only keeps the cycles of the price.

    Sources:
        * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures",
          2004

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. The weight of a bar is 2 / (length + 1).
            Default: ```28```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 28)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_cyber(c, 2 / (length + 1)), f"CYBER_{length}", "cycle", close.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_cyber(x, a):
    result = full(x.size, nan)
    x1 = x2 = x3 = s1 = s2 = c1 = c2 = 0.0
    count = 0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        if count == 0:
            x1 = x2 = x3 = x[i]
        elif count == 1:
            x2 = x[i]
        s = x[i] if count < 3 else (x[i] + 2 * x1 + 2 * x2 + x3) / 6
        if count < 2:
            c = (x[i] - 2 * x1 + x2) / 4
        else:
            c = (1 - a / 2) ** 2 * (s - 2 * s1 + s2) \
                + 2 * (1 - a) * c1 - (1 - a) ** 2 * c2
        x3, x2, x1, s2, s1, c2, c1 = x2, x1, x[i], s1, s, c1, c
        result[i] = c
        count += 1
    return result


def itrend(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Instantaneous Trendline

    John Ehlers's trend line: a filter with two poles and very little lag. See
    also ```ht_trendline```.

    Sources:
        * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures",
          2004

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. The weight of a bar is 2 / (length + 1).
            Default: ```28```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 28)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        nb_itrend(c, 2 / (length + 1)), f"ITREND_{length}", "cycle",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_itrend(x, a):
    result = full(x.size, nan)
    x1 = x2 = y1 = y2 = 0.0
    count = 0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        if count == 0:
            x1 = x2 = x[i]
        elif count == 1:
            x2 = x[i]
        if count < 6:
            y = (x[i] + 2 * x1 + x2) / 4
        else:
            y = (a - a * a / 4) * x[i] + a * a / 2 * x1 \
                - (a - 0.75 * a * a) * x2 + 2 * (1 - a) * y1 - (1 - a) ** 2 * y2
        x2, x1, y2, y1 = x1, x[i], y1, y
        result[i] = y
        count += 1
    return result


def ehlers_stoch(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ehlers's Stochastic

    John Ehlers's stochastic of the price after his roofing filter, which
    removes the trend and the noise. It is between -1 and 1.

    Sources:
        * John F. Ehlers, "Cycle Analytics for Traders", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of the stochastic. Default: ```20```
        fast (int): Shortest cycle that remains. Default: ```10```
        slow (int): Longest cycle that remains, more than 4. Default: ```48```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    fast = v_pos_default(fast, 10)
    slow = v_lowerbound(slow, 4, 48)
    data = v_arrays(max(length,slow), close)
    if data is None:
        return

    # Calculate
    c = data[0]
    x = nb_roofing(c, fast, slow)
    bottom = lowest(x, length)
    raw = 2 * divide(x - bottom, highest(x, length) - bottom, 0.5) - 1
    previous = shift(raw)
    result = (raw + where(isnan(previous), raw, previous)) / 2

    # Offset, Fill, Name and Category
    return finish(
        result, f"ESTOCH_{length}_{fast}_{slow}", "cycle", close.index, offset,
        kwargs
    )


def emd(
    close: Series, length: Int = None, fraction: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Empirical Mode Decomposition

    John Ehlers and Ric Way's trend from the average of a band pass filter. The
    market has a trend if it is above the upper or below the lower level, which
    are a part of the average size of the last 50 peaks and valleys of the
    filter.

    Sources:
        * John F. Ehlers and Ric Way, "Empirical Mode Decomposition",
          Technical Analysis of Stocks & Commodities, March 2010

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of the cycle, more than 4. Default: ```20```
        fraction (float): Part of the average peak and valley. Default:
            ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: trend, upper level and lower level
    """
    # Validate
    length = v_pos_default(length, 20)
    fraction = v_pos_default(fraction, 0.1)
    data = v_arrays(2*length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    band, peak, valley = nb_band(c, max(length, 5))
    trend = sma(band, 2 * length)
    ready = where(isnan(trend), nan, fraction)
    _props = f"_{length}_{fraction}"

    # Offset, Fill, Name and Category
    data = {
        f"EMD{_props}": where(isnan(sma(peak, 50)), nan, trend),
        f"EMDu{_props}": ready * sma(peak, 50),
        f"EMDl{_props}": ready * sma(valley, 50)
    }
    return finish(data, f"EMD{_props}", "cycle", close.index, offset, kwargs)


@njit(cache=True)
def nb_band(x, n):
    """Ehlers's band pass filter, and its last peak and valley"""
    m = x.size
    bands, peaks, valleys = full(m, nan), full(m, nan), full(m, nan)
    beta, gamma = cos(2 * pi / n), 1 / cos(4 * pi * 0.1 / n)
    alpha = gamma - sqrt(gamma * gamma - 1)
    x1 = x2 = nan
    b1 = b2 = peak = valley = 0.0
    for i in range(m):
        if isnan(x[i]):
            continue
        b = 0.0
        if not isnan(x2):
            b = 0.5 * (1 - alpha) * (x[i] - x2) + beta * (1 + alpha) * b1 - alpha * b2
        if b1 > b and b1 > b2:
            peak = b1
        if b1 < b and b1 < b2:
            valley = b1
        b2, b1, x2, x1 = b1, b, x1, x[i]
        bands[i], peaks[i], valleys[i] = b, peak, valley
    return bands, peaks, valleys


def acp(
    close: Series, fast: Int = None, slow: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Autocorrelation Periodogram

    John Ehlers's measure of the dominant cycle: the periods with the most
    power in the spectrum of the correlation of the filtered price with its own
    past.

    Sources:
        * John F. Ehlers, "Cycle Analytics for Traders", 2013

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Shortest cycle in bars. Default: ```10```
        slow (int): Longest cycle in bars, more than 4. Default: ```48```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. The number of bars of the dominant cycle
    """
    # Validate
    fast = v_lowerbound(fast, 1, 10)
    slow = max(fast, v_lowerbound(slow, 4, 48))
    data = v_arrays(slow+3, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    v_memory(slow + 1, 16 * (slow + 1), "acp(slow)")  # Two tables

    # Offset, Fill, Name and Category
    return finish(
        nb_periodogram(nb_roofing(c, 10, slow), fast, slow),
        f"ACP_{fast}_{slow}", "cycle", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_periodogram(x, low, high):
    m, size = x.size, 3
    result, power = full(m, nan), zeros(high + 1)
    correlation, filtered = zeros(high + 1), zeros(high + size)
    cosines, sines = zeros((high + 1, high + 1)), zeros((high + 1, high + 1))
    for p in range(low, high + 1):
        for k in range(size, high + 1):
            cosines[k, p] = cos(2 * pi * k / p)
            sines[k, p] = sin(2 * pi * k / p)
    real, imaginary = zeros(high + 1), zeros(high + 1)
    count, largest = 0, 0.0
    for i in range(m):
        if isnan(x[i]):
            continue
        for k in range(filtered.size - 1, 0, -1):  # The last one is the first
            filtered[k] = filtered[k - 1]
        filtered[0] = x[i]
        count += 1
        if count < high + size:
            continue
        a0, a1, a2 = filtered[0], filtered[1], filtered[2]
        sa = a0 + a1 + a2
        square_a = size * (a0 * a0 + a1 * a1 + a2 * a2) - sa * sa
        for lag in range(high + 1):
            b0, b1, b2 = filtered[lag], filtered[lag + 1], filtered[lag + 2]
            sb = b0 + b1 + b2
            square = square_a * (size * (b0 * b0 + b1 * b1 + b2 * b2) - sb * sb)
            product = size * (a0 * b0 + a1 * b1 + a2 * b2) - sa * sb
            correlation[lag] = product / sqrt(square) if square > 0 else 0.0
        # All of the periods at once
        real[:], imaginary[:] = 0.0, 0.0
        for k in range(size, high + 1):
            value = correlation[k]
            for p in range(low, high + 1):
                real[p] += value * cosines[k, p]
                imaginary[p] += value * sines[k, p]
        largest *= 0.995
        for p in range(low, high + 1):
            power[p] = 0.2 * (real[p] * real[p] + imaginary[p] * imaginary[p]) ** 2 \
                + 0.8 * power[p]
            largest = max(largest, power[p])
        weights = weighted = 0.0
        for p in range(low, high + 1):
            part = power[p] / largest if largest > 0 else 0.0
            if part >= 0.5:
                weights += part
                weighted += p * part
        result[i] = weighted / weights if weights > 0 else low
    return result


def adaptive_cycle(
    close: Series, min_length: Int = None, max_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Adaptive Cycle

    Half of the dominant cycle: John Ehlers's best period for oscillators like
    the ```rsi```.

    Sources:
        * John F. Ehlers, "Rocket Science for Traders", 2001

    See Also:
        ```ht_dcperiod```

    Parameters:
        close (pd.Series): ```close``` Series
        min_length (int): Smallest result. Default: ```3```
        max_length (int): Largest result. Default: ```25```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. A number of bars

    Note:
        There is no cycle if the price does not move, for example during a
        halt. Then the result depends on rounding errors.
    """
    # Validate
    min_length = v_pos_default(min_length, 3)
    max_length = v_pos_default(max_length, 25)
    data = v_arrays(33, close)
    if data is None:
        return

    # Calculate
    period = ht_dcperiod(close)
    if period is None:
        return  # Not enough data
    result = clip(floor(period.to_numpy() / 2 + 0.5), min_length, max_length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"ACYCLE_{min_length}_{max_length}", "cycle", close.index,
        offset, kwargs
    )
