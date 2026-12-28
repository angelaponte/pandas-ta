# -*- coding: utf-8 -*-
# Adapted from klineR (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Chart patterns and gaps of the R package klineR"""
from numba import njit
from numpy import arange, full, inf, isnan, nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    deviation,
    divide,
    highest,
    linear,
    lowest,
    nb_ema,
    residual,
    shift,
    sma,
    v_arrays
)
from pandas_ta.utils._pivots import on_valid
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_dot

__all__ = [
    "chart_broadening",
    "chart_channel",
    "chart_consolidation",
    "chart_diamond",
    "chart_duck_head",
    "chart_gap",
    "chart_golden_pit",
    "chart_island",
    "chart_rounded",
    "chart_v",
]


def chart_broadening(
    high: Series, low: Series, length: Int = None, factor: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Broadening Formation

    If the range of the second half of the period is larger than the one of the
    first half: the swings of the price become larger.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Chart Patterns", 2005

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```40```
        factor (float): The second range divided by the first one must be
            larger than this. Default: ```1.15```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 or 0
    """
    # Validate
    length = v_lowerbound(length, 3, 40)
    factor = v_pos_default(factor, 1.15)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    half = length // 2
    late = highest(h, length - half) - lowest(l, length - half)
    early = shift(highest(h, half) - lowest(l, half), length - half)

    # Offset, Fill, Name and Category
    return finish(
        _signal(late > factor * early, False, late + early),
        f"CP_BROADENING_{length}_{factor}", "pattern", high.index, offset,
        kwargs
    )


def _signal(up: Array, down: Array, *data: Array) -> Array:
    """1, -1 or 0, and empty if some of the data is missing"""
    return where(isnan(sum(data)), nan, 1.0 * up - 1.0 * down)


def chart_channel(
    close: Series, length: Int = None, fit: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trend Channel

    If the price of the period is close to a straight line that rises or falls.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Chart Patterns", 2005

    See Also:
        ```rsquared``` and ```linreg_channel```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```50```
        fit (float): R-Squared of the line must be larger than this. Default:
            ```0.7```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 for an ascending channel, -1 for a descending
            one, or 0
    """
    # Validate
    length = v_lowerbound(length, 2, 50)
    fit = v_pos_default(fit, 0.7)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    slope, _ = linear(c, length)
    variance = deviation(c, length) ** 2
    good = 1 - divide(residual(c, length) ** 2, variance, 1) > fit
    result = _signal(good & (slope > 0), good & (slope < 0), slope)

    # Offset, Fill, Name and Category
    return finish(
        result, f"CP_CHANNEL_{length}_{fit}", "pattern", close.index, offset,
        kwargs
    )


def chart_consolidation(
    high: Series, low: Series, close: Series, length: Int = None,
    percent: IntFloat = None, ma_length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Consolidation Breakout

    If the close leaves the narrow range of the previous bars. An upward
    breakout counts if the price is still below its average, and a downward one
    if it is still above, so that the new trend is young.

    Sources:
        * [klineR](https://cran.r-project.org/package=klineR)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```8```
        percent (float): The range of the previous bars must be at most this
            percentage of its high. Default: ```3.0```
        ma_length (int): The period of the average. Default: ```60```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 for a breakout upwards, -1 downwards, or 0
    """
    # Validate
    length = v_pos_default(length, 8)
    percent = v_pos_default(percent, 3.0)
    ma_length = v_pos_default(ma_length, 60)
    data = v_arrays(length+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    top, bottom = shift(highest(h, length)), shift(lowest(l, length))
    average = sma(c, ma_length)
    narrow = top - bottom <= percent / 100 * top
    result = _signal(
        narrow & (c > top) & (c < average),
        narrow & (c < bottom) & (c > average), top + bottom + c + average
    )

    # Offset, Fill, Name and Category
    return finish(
        result, f"CP_CONSOLIDATION_{length}_{percent}_{ma_length}", "pattern",
        high.index, offset, kwargs
    )


def chart_diamond(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Diamond

    If the ranges of the first three quarters of the period become larger, and
    the one of the last quarter is smaller again.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Chart Patterns", 2005

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```50```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 or 0
    """
    # Validate
    length = v_lowerbound(length, 7, 50)
    data = v_arrays(length, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    quarter = length // 4
    last = length - 3 * quarter
    part = highest(h, quarter) - lowest(l, quarter)
    a, b, c = [shift(part, last + k * quarter) for k in (2, 1, 0)]
    d = highest(h, last) - lowest(l, last)

    # Offset, Fill, Name and Category
    return finish(
        _signal((a < b) & (b < c) & (d < c), False, a + b + c + d),
        f"CP_DIAMOND_{length}", "pattern", high.index, offset, kwargs
    )


def chart_duck_head(
    close: Series, fast: Int = None, medium: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Old Duck Head

    A pattern of the Chinese market: in a rising trend, with all three averages
    in order, the fast average has turned down without reaching the middle one,
    and now rises again.

    Sources:
        * [klineR](https://cran.r-project.org/package=klineR)

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): The period of the fast average. Default: ```5```
        medium (int): The period of the middle average. Default: ```10```
        slow (int): The period of the slow average. Default: ```60```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 on the bar where the fast average turns up, or
            0
    """
    # Validate
    fast = v_pos_default(fast, 5)
    medium = v_pos_default(medium, 10)
    slow = v_pos_default(slow, 60)
    data = v_arrays(slow+2, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    a, b, trend = sma(c, fast), sma(c, medium), sma(c, slow)
    a1, a2 = shift(a), shift(a, 2)
    head = (a1 > shift(b)) & (a1 < a2)
    beak = (a > b) & (b > trend) & (a > a1)

    # Offset, Fill, Name and Category
    return finish(
        _signal(head & beak, False, a2 + b + trend),
        f"CP_DUCKHEAD_{fast}_{medium}_{slow}", "pattern", close.index, offset,
        kwargs
    )


def chart_gap(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, percent: IntFloat = None, factor: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Kinds of Gaps

    Tells apart three gaps between two bars: a breakaway gap leaves the range
    of the previous bars, a continuation gap is in the direction of a trend,
    and an exhaustion gap is at the end of a strong one, with a large volume
    and a bar against the trend.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Number of previous bars that a breakaway gap leaves.
            Default: ```20```
        percent (float): Percentage that the price has moved in 6 bars for a
            continuation gap. It is twice as much in 10 bars for an exhaustion
            gap. Default: ```6.0```
        factor (float): The volume of an exhaustion gap divided by the average
            of the 5 previous bars. Default: ```1.8```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: Breakaway, continuation and exhaustion gap:
            1 for a gap upwards, -1 downwards, or 0
    """
    # Validate
    length = v_pos_default(length, 20)
    percent = v_pos_default(percent, 6.0)
    factor = v_pos_default(factor, 1.8)
    data = v_arrays(length+1, open_, high, low, close, volume)
    if data is None:
        return

    # Calculate
    o, h, l, c, v = data
    high_, low_ = shift(h), shift(l)
    up, down = l > high_, h < low_
    top, bottom = shift(highest(h, length)), shift(lowest(l, length))
    leave = _signal(up & (c > top), down & (c < bottom), top + l + h + c)

    trend = 100 * (divide(c, shift(c, 6)) - 1)
    on = _signal(up & (trend > percent), down & (trend < -percent), trend + l)

    trend = 100 * (divide(c, shift(c, 10)) - 1)
    busy = v > factor * shift(sma(v, 5))
    end = _signal(
        up & busy & (trend > 2 * percent) & (c < o),
        down & busy & (trend < -2 * percent) & (c > o), trend + v + o
    )
    _props = f"_{length}_{percent}_{factor}"

    # Offset, Fill, Name and Category
    data = {
        f"GAPb{_props}": leave,
        f"GAPc{_props}": on,
        f"GAPe{_props}": end
    }
    return finish(data, f"GAP{_props}", "pattern", open_.index, offset, kwargs)


def chart_golden_pit(
    close: Series, volume: Series, length: Int = None, window: Int = None,
    percent: IntFloat = None, rebound: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Golden Pit

    A pattern of the Chinese market: the price falls clearly below its average
    with little volume, and then rises above it again with a large one. The
    MACD has to rise, too.

    Sources:
        * [klineR](https://cran.r-project.org/package=klineR)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period of the average. Default: ```20```
        window (int): The lowest close is one of this number of bars. Default:
            ```8```
        percent (float): Percentage below the average that the price has been.
            Default: ```3.0```
        rebound (float): Percentage that the price has risen from the lowest
            close. Default: ```6.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 or 0
    """
    # Validate
    length = v_pos_default(length, 20)
    window = v_pos_default(window, 8)
    percent = v_pos_default(percent, 3.0)
    rebound = v_pos_default(rebound, 6.0)
    data = v_arrays(max(3*length,60), close, volume)
    if data is None:
        return

    # Calculate
    c, v = data
    average = sma(c, length)
    below = 1.0 * (c < average * (1 - percent / 100))
    below[isnan(average)] = nan
    before = shift(highest(below, 2 * length), window)
    fallen = before > 0
    risen = divide(c, lowest(c, window)) >= 1 + rebound / 100
    busy = v >= 1.3 * sma(v, 10)

    macd = nb_ema(c, 1, 2 / 13) - nb_ema(c, 1, 2 / 27)
    rising = (macd > nb_ema(macd, 1, 0.2)) & (macd > shift(macd))
    quiet = nb_quiet_bottom(c, v, window, 0.85)
    pit = fallen & risen & busy & rising & quiet & (c > average)

    # Offset, Fill, Name and Category
    return finish(
        _signal(pit, False, before + sma(v, max(2 * window, 10))),
        f"CP_GOLDENPIT_{length}_{window}_{percent}_{rebound}", "pattern",
        close.index, offset, kwargs
    )


@njit(cache=True)
def nb_quiet_bottom(close, volume, n, part):
    """If the average volume of the 3 bars since the lowest close of the last
    ```n``` bars was less than a part of the one of the ```n``` bars before"""
    result = full(close.size, False)
    for i in range(2 * n - 1, close.size):
        k = i - n + 1 + close[i - n + 1:i + 1].argmin()
        before = volume[k - n:k].mean()
        result[i] = volume[k:min(k + 3, i + 1)].mean() <= part * before
    return result


def chart_island(
    high: Series, low: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Island Reversal

    If one or some bars are separated from the ones before and after them by
    two gaps in opposite directions. It is known on the first bar after the
    island.

    Sources:
        * Robert D. Edwards and John Magee, "Technical Analysis of Stock
          Trends", 1948

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): Largest number of bars of the island. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 for an island at the bottom, -1 at the top, or
            0
    """
    # Validate
    length = v_pos_default(length, 5)
    data = v_arrays(3, high, low)
    if data is None:
        return

    # Calculate
    h, l = data

    # Offset, Fill, Name and Category
    return finish(
        on_valid(nb_island, h, l, args=(length,)), f"CP_ISLAND_{length}",
        "pattern", high.index, offset, kwargs
    )


@njit(cache=True)
def nb_island(high, low, n):
    result = full(high.size, nan)
    for i in range(2, high.size):
        result[i] = 0.0
        top, bottom = -inf, inf
        for k in range(i - 1, max(i - n, 1) - 1, -1):
            top, bottom = max(top, high[k]), min(bottom, low[k])
            if bottom > max(high[i], high[k - 1]):
                result[i] = -1.0
            elif top < min(low[i], low[k - 1]):
                result[i] = 1.0
    return result


def chart_rounded(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rounded Top and Bottom

    If the parabola that fits the prices of the period best has its lowest or
    highest point within them, and the price already leaves it.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Chart Patterns", 2005

    See Also:
        ```chart_cup_handle```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```60```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 for a rounded bottom, -1 for a rounded top, or
            0
    """
    # Validate
    length = v_lowerbound(length, 10, 60)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    x = arange(1.0, length + 1)
    d = x - x.mean()
    square = d ** 2 - (d ** 2).mean()  # Independent of the line
    curve = rolling_dot(c, square / (square @ square))
    slope = rolling_dot(c, d / (d @ d)) - 2 * x.mean() * curve
    average = sma(c, 10)
    result = _signal(
        (curve > 0) & (slope < 0) & (c > average),
        (curve < 0) & (slope > 0) & (c < average), curve
    )

    # Offset, Fill, Name and Category
    return finish(
        result, f"CP_ROUNDED_{length}", "pattern", close.index, offset, kwargs
    )


def chart_v(
    close: Series, length: Int = None, percent: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """V Top and Bottom

    If the price has fallen by a percentage and then risen by it again within
    the same number of bars, or the other way around.

    Sources:
        * Thomas N. Bulkowski, "Encyclopedia of Chart Patterns", 2005

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of bars of each side. Default: ```5```
        percent (float): The smallest move of each side. Default: ```5.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. 1 for a bottom, -1 for a top, or 0
    """
    # Validate
    length = v_pos_default(length, 5)
    percent = v_pos_default(percent, 5.0)
    data = v_arrays(2*length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    middle = shift(c, length)
    first = 100 * (divide(middle, shift(c, 2 * length)) - 1)
    second = 100 * (divide(c, middle) - 1)
    result = _signal(
        (first <= -percent) & (second >= percent),
        (first >= percent) & (second <= -percent), first + second
    )

    # Offset, Fill, Name and Category
    return finish(
        result, f"CP_V_{length}_{percent}", "pattern", close.index, offset,
        kwargs
    )
