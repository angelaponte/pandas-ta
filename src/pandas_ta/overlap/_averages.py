# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Moving averages from the R community"""
from numba import njit
from numpy import exp, full, isnan, log, median, nan, where, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import ema, sma, total, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "alf",
    "ehma",
    "evwma",
    "gd",
    "gma",
    "holt",
]


def alf(
    close: Series, length: Int = None, median_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Adaptive Laguerre Filter

    John Ehlers's Laguerre filter with four stages. It follows the price faster
    while the distance between both is large compared with the last bars.

    Sources:
        * John F. Ehlers, "Time Warp - Without Space Travel", 2004

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars to compare the distance with. Default: ```20```
        median_length (int): Bars of the median that smooths the speed, at most
            50. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    median_length = v_pos_default(median_length, 5)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = nb_laguerre(c, length, min(median_length, 50))

    # Offset, Fill, Name and Category
    return finish(
        result, f"ALF_{length}_{median_length}", "overlap", close.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_laguerre(x, n, k):
    m = x.size
    result, distances, speeds = full(m, nan), zeros(n), zeros(k)
    count = found = 0
    alpha, value = 1.0, nan
    l0 = l1 = l2 = l3 = 0.0
    for i in range(m):
        if isnan(x[i]):
            continue
        if count == 0:
            l0 = l1 = l2 = l3 = value = x[i]
        distance = abs(x[i] - value)
        distances[count % n] = distance
        count += 1
        window = distances[:min(count, n)]
        low, high = window.min(), window.max()
        if high > low:
            speeds[found % k] = (distance - low) / (high - low)
            found += 1
            alpha = median(speeds[:min(found, k)])
        gamma = 1 - alpha
        p0, p1, p2 = l0, l1, l2
        l0 = alpha * x[i] + gamma * l0
        l1 = -gamma * l0 + p0 + gamma * l1
        l2 = -gamma * l1 + p1 + gamma * l2
        l3 = -gamma * l2 + p2 + gamma * l3
        value = (l0 + 2 * l1 + 2 * l2 + l3) / 6
        if count >= n:
            result[i] = value
    return result


def ehma(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Exponential Hull Moving Average

    The Hull Moving Average with exponential instead of weighted averages.

    Sources:
        * Alan Hull, [Hull Moving Average](https://alanhull.com/hull-moving-average)

    See Also:
        ```hma```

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
    length = v_lowerbound(length, 1, 14)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    half, smooth = max(length // 2, 1), max(round(length ** 0.5), 1)

    # Offset, Fill, Name and Category
    return finish(
        ema(2 * ema(c, half) - ema(c, length), smooth), f"EHMA_{length}",
        "overlap", close.index, offset, kwargs
    )


def evwma(
    close: Series, volume: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Elastic Volume Weighted Moving Average

    Christian Fries's average of the price per share. Each bar replaces the
    part of the average that its volume has of the volume of the window.

    Sources:
        * Christian P. Fries, "Elastic Moving Averages", 2001

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, close, volume)
    if data is None:
        return

    # Calculate
    c, v = data

    # Offset, Fill, Name and Category
    return finish(
        nb_evwma(c, v, total(v, length)), f"EVWMA_{length}", "overlap",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_evwma(close, volume, total_volume):
    m, value = close.size, nan
    result = full(m, nan)
    for i in range(m):
        if isnan(total_volume[i]) or isnan(close[i]):
            continue
        if isnan(value):
            value = close[i]
        if total_volume[i] > 0:
            part = volume[i] / total_volume[i]
            value = (1 - part) * value + part * close[i]
        result[i] = value
    return result


def gd(
    close: Series, length: Int = None, a: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Generalized DEMA

    Tim Tillson's average with a volume factor, of which the ```t3``` has
    three. It is the EMA with a factor of ```0``` and the DEMA with a factor of
    ```1```.

    Sources:
        * Tim Tillson, "Smoothing Techniques for More Accurate Signals",
          Technical Analysis of Stocks & Commodities, January 1998

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```5```
        a (float): The volume factor. Default: ```0.7```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 5)
    a = v_pos_default(a, 0.7)
    data = v_arrays(2*length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    first = ema(c, length)

    # Offset, Fill, Name and Category
    return finish(
        (1 + a) * first - a * ema(first, length), f"GD_{length}_{a}",
        "overlap", close.index, offset, kwargs
    )


def gma(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Geometric Moving Average

    The nth root of the product of the last n values. It is always at or below
    the simple average.

    Sources:
        * [Wikipedia](https://en.wikipedia.org/wiki/Geometric_mean)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty if there is a value that is not
            above zero
    """
    # Validate
    length = v_pos_default(length, 10)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        exp(sma(log(where(c > 0, c, nan)), length)), f"GMA_{length}",
        "overlap", close.index, offset, kwargs
    )


def holt(
    close: Series, alpha: IntFloat = None, beta: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Holt's Linear Method

    Double exponential smoothing: Charles Holt's average with a level and a
    trend. The result is the forecast for the next bar. See also ```hwma```.

    Sources:
        * Charles C. Holt, "Forecasting Seasonals and Trends by
          Exponentially Weighted Moving Averages", 1957

    Parameters:
        close (pd.Series): ```close``` Series
        alpha (float): Weight of the last value for the level, at most 1.
            Default: ```0.2```
        beta (float): Weight of the last change for the trend, at most 1.
            Default: ```0.1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: forecast, level and trend
    """
    # Validate
    alpha = v_pos_default(alpha, 0.2)
    beta = v_pos_default(beta, 0.1)
    data = v_arrays(2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    alpha, beta = min(alpha, 1.0), min(beta, 1.0)
    level, trend = nb_holt(c, alpha, beta)
    _props = f"_{alpha}_{beta}"

    # Offset, Fill, Name and Category
    data = {
        f"HOLT{_props}": level + trend,
        f"HOLTl{_props}": level,
        f"HOLTt{_props}": trend
    }
    return finish(data, f"HOLT{_props}", "overlap", close.index, offset, kwargs)


@njit(cache=True)
def nb_holt(x, alpha, beta):
    m = x.size
    levels, trends = full(m, nan), full(m, nan)
    level = trend = previous = nan
    for i in range(m):
        if isnan(x[i]):
            continue
        if not isnan(level):
            forecast = level + trend
            value = alpha * x[i] + (1 - alpha) * forecast
            trend = beta * (value - level) + (1 - beta) * trend
            level = value
        elif not isnan(previous):
            level, trend = x[i], x[i] - previous
        previous = x[i]
        levels[i], trends[i] = level, trend
    return levels, trends
