# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Volume indicators from the R community"""
from numba import njit
from numpy import exp, full, isnan, maximum, minimum, nan, sign, where
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_anchor, v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import (
    accumulate,
    divide,
    ema,
    groups,
    highest,
    lowest,
    nb_ema,
    nb_group_sum,
    rma,
    shift,
    sma,
    total,
    v_arrays,
    wilder_rsi
)
from pandas_ta.utils._result import finish

__all__ = [
    "avwap",
    "better_volume",
    "demand_index",
    "intraday_intensity",
    "rvwap",
    "tmf",
    "tvi",
    "vrsi",
    "vzo",
    "wad_osc",
]


def wad_osc(
    high: Series, low: Series, close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Williams A/D Oscillator

    Larry Williams's Accumulation/Distribution without volume, minus its
    average.

    See Also:
        ```wad```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Bars of the average. Default: ```13```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 13)
    data = v_arrays(length+1, high, low, close)
    if data is None:
        return

    # Calculate
    h, l, c = data
    last = shift(c)
    change = where(c > last, c - minimum(last, l), 0.0)
    change = where(c < last, c - maximum(last, h), change)
    line = accumulate(where(isnan(last + c + h + l), nan, change))

    # Offset, Fill, Name and Category
    return finish(
        line - sma(line, length), f"WADOSC_{length}", "volume", high.index,
        offset, kwargs
    )


def avwap(
    high: Series, low: Series, close: Series, volume: Series,
    anchor: str = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Anchored VWAP

    The average price of all the volume since a bar, for the typical price of
    each bar. The first bar of the data is the anchor, so give it the data from
    the event on: an earnings report, a gap, a high or a low.

    Sources:
        * Brian Shannon, "Maximum Trading Gains with Anchored VWAP", 2022

    See Also:
        ```vwap```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        anchor (str): Start again every day "D", week "W", month "M", ..., if
            the index has dates. By default, it starts only at the first bar.
            Default: ```""```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty until there is volume
    """
    # Validate
    anchor = v_anchor(anchor, "")
    data = v_arrays(1, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    typical, group = (h + l + c) / 3, groups(close.index, anchor)
    value = nb_group_sum(group, typical * v)

    # Offset, Fill, Name and Category
    return finish(
        divide(value, nb_group_sum(group, v)),
        f"AVWAP{anchor and f'_{anchor}'}", "volume", high.index, offset, kwargs
    )


def rvwap(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling VWAP

    The average price of all the volume of the period, for the typical price of
    each bar. The ```vwma``` uses the ```close```.

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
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
    data = v_arrays(length, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    value = total((h + l + c) / 3 * v, length)

    # Offset, Fill, Name and Category
    return finish(
        divide(value, total(v, length)), f"RVWAP_{length}", "volume",
        high.index, offset, kwargs
    )


def better_volume(
    open_: Series, high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Better Volume

    Barry Taylor's kind of each bar, from the volume and the range compared
    with the previous bars. 3 is a climax of buying and -3 of selling: the
    largest volume multiplied by the range. 2 is churn: the largest volume
    divided by the range. 4 is both climax and churn, 1 is the lowest volume,
    and 0 is anything else.

    Sources:
        * [Emini-Watch](https://emini-watch.com/emini-trading/better-volume-indicator/)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Bars to compare, with the current one. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, open_, high, low, close, volume)
    if data is None:
        return

    # Calculate
    o, h, l, c, v = data
    ranges, n = h - l, length - 1
    effort, churn = v * ranges, divide(v, ranges, -1)
    is_climax = effort > shift(highest(effort, n))
    is_churn = (churn > shift(highest(churn, n))) & (ranges > 0)
    result = 1.0 * (v < shift(lowest(v, n)))
    result = where(is_climax, where(c >= o, 3.0, -3.0), result)
    result = where(is_churn, where(is_climax, 4.0, 2.0), result)
    ready = isnan(sma(effort + c + o, length))

    # Offset, Fill, Name and Category
    return finish(
        where(ready, nan, result), f"BV_{length}", "volume", open_.index,
        offset, kwargs
    )


def demand_index(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Demand Index

    James Sibbet's comparison of the pressure of buying and selling, from -100
    to 100. The volume counts for the direction of the weighted close, and the
    other side gets less of it the larger the change is.

    Sources:
        * Thomas Aspray, "The Demand Index", Technical Analysis of Stocks &
          Commodities

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Bars of all the averages. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length+1, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    ranges = maximum(h, shift(h)) - minimum(l, shift(l))
    middle = (h + l + 2 * c) / 4
    previous = shift(middle)
    change = divide(middle - previous, minimum(middle, previous))
    size = divide(v, sma(v, length))
    exponent = divide(3 * middle, sma(ranges, length)) * abs(change)
    other = size * exp(-minimum(exponent, 88))
    size = where(isnan(other), nan, size)
    alpha = 2 / (length + 1)
    buying = nb_ema(where(change > 0, size, other), 1, alpha)
    selling = nb_ema(where(change > 0, other, size), 1, alpha)
    result = divide(buying - selling, maximum(buying, selling), 0)

    # Offset, Fill, Name and Category
    return finish(
        100 * result, f"DI_{length}", "volume", high.index, offset, kwargs
    )


def intraday_intensity(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Intraday Intensity

    David Bostian's volume multiplied by the position of the ```close``` in the
    range of the bar: all of it if the bar closes at its high, and all of it
    negative if it closes at the low.

    Sources:
        * John Bollinger, "Bollinger on Bollinger Bands", 2001

    See Also:
        ```ad``` for the sum of all the bars, and ```cmf```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Bars of the sum. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 1)
    data = v_arrays(length, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    part = divide(2 * c - h - l, h - l, 0)

    # Offset, Fill, Name and Category
    return finish(
        total(part * v, length), f"II_{length}", "volume", high.index, offset,
        kwargs
    )


def tvi(
    close: Series, volume: Series, min_tick: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trade Volume Index

    The sum of the volume with the sign of the last change of the price that
    was larger than a minimum.

    See Also:
        ```obv```

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        min_tick (float): Changes that are not larger do not change the
            direction. Default: ```0.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    min_tick = v_scalar(min_tick, 0.0)
    data = v_arrays(2, close, volume)
    if data is None:
        return

    # Calculate
    c, v = data

    # Offset, Fill, Name and Category
    return finish(
        nb_tvi(c, v, min_tick), "TVI", "volume", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_tvi(close, volume, min_tick):
    result = full(close.size, nan)
    last, direction, value = nan, 0.0, 0.0
    for i in range(close.size):
        if isnan(close[i]) or isnan(volume[i]):
            continue
        if not isnan(last):
            if abs(close[i] - last) > min_tick:
                direction = 1.0 if close[i] > last else -1.0
            value += direction * volume[i]
            result[i] = value
        last = close[i]
    return result


def tmf(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Twiggs Money Flow

    Colin Twiggs's version of the Chaikin Money Flow. The range of each bar
    includes the previous ```close```, so gaps count, and the averages are
    Wilder's.

    Sources:
        * [Incredible Charts](https://www.incrediblecharts.com/indicators/twiggs_money_flow.php)

    See Also:
        ```cmf```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```21```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 21)
    data = v_arrays(length+1, high, low, close, volume)
    if data is None:
        return

    # Calculate
    h, l, c, v = data
    top, bottom = maximum(h, shift(c)), minimum(l, shift(c))
    flow = v * divide(2 * c - top - bottom, top - bottom, 0)
    average = rma(where(isnan(flow), nan, v), length)

    # Offset, Fill, Name and Category
    return finish(
        divide(rma(flow, length), average), f"TMF_{length}", "volume",
        high.index, offset, kwargs
    )


def vrsi(
    volume: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume RSI

    The Relative Strength Index of the volume.

    See Also:
        ```rsi```

    Parameters:
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length+1, volume)
    if data is None:
        return

    # Calculate
    v = data[0]

    # Offset, Fill, Name and Category
    return finish(
        wilder_rsi(v - shift(v), length), f"VRSI_{length}", "volume",
        volume.index, offset, kwargs
    )


def vzo(
    close: Series, volume: Series, length: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Volume Zone Oscillator

    Walid Khalil and David Steckler's average of the volume with the sign of
    the change of the price, in percent of the average volume.

    Sources:
        * Walid Khalil and David Steckler, "In the Volume Zone", Technical
          Analysis of Stocks & Commodities, May 2011

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length+1, close, volume)
    if data is None:
        return

    # Calculate
    c, v = data
    signed = sign(c - shift(c)) * v
    average = ema(where(isnan(signed), nan, v), length)

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(ema(signed, length), average), f"VZO_{length}", "volume",
        close.index, offset, kwargs
    )
