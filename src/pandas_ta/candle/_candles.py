# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Candles from the R community"""
from numba import njit
from numpy import full, isnan, maximum, minimum, nan, sign, where
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import divide, ema, shift, sma, total, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "candle_shape",
    "candle_volume",
    "cdl_frying_pan",
    "cdl_new_price",
    "cdl_tower",
    "cdl_tweezer",
    "equivolume",
    "ha_osc",
    "ha_smooth",
]


def ha_osc(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Heikin Ashi Oscillator

    The average body of the Heikin Ashi candles: their ```close``` minus their
    ```open```.

    See Also:
        ```ha```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Bars of the exponential average. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    data = v_arrays(length, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    opens, _, _, closes = nb_heikin_ashi(o, h, l, c)

    # Offset, Fill, Name and Category
    return finish(
        ema(closes - opens, length), f"HAOSC_{length}", "candle", open_.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_heikin_ashi(o, h, l, c):
    result = full((4, c.size), nan)
    last = nan
    for i in range(c.size):
        close = (o[i] + h[i] + l[i] + c[i]) / 4
        if isnan(close):
            continue
        if isnan(last):
            last = (o[i] + c[i]) / 2
        result[0, i], result[1, i] = last, max(h[i], last, close)
        result[2, i], result[3, i] = min(l[i], last, close), close
        last = (last + close) / 2
    return result


def ha_smooth(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Smoothed Heikin Ashi

    The Heikin Ashi candles of the exponential averages of the prices.

    See Also:
        ```ha```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: open, high, low and close
    """
    # Validate
    length = v_pos_default(length, 10)
    data = v_arrays(length, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    data = nb_heikin_ashi(*[ema(x, length) for x in (o, h, l, c)])
    opens, highs, lows, closes = data

    # Offset, Fill, Name and Category
    data = {
        f"HASo_{length}": opens,
        f"HASh_{length}": highs,
        f"HASl_{length}": lows,
        f"HASc_{length}": closes
    }
    return finish(data, f"HAS_{length}", "candle", open_.index, offset, kwargs)


def candle_volume(
    open_: Series, close: Series, volume: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Candle Volume

    The body of each candle, and its width in a chart where the candles with
    more volume are wider: the volume divided by its average.

    See Also:
        ```equivolume```

    Parameters:
        open_ (pd.Series): ```open``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Bars of the average volume. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: body and width
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, open_, close, volume)
    if data is None:
        return

    # Calculate
    o, c, v = data
    width = divide(v, sma(v, length), 0)

    # Offset, Fill, Name and Category
    data = {
        f"CVb_{length}": where(isnan(width), nan, c - o),
        f"CVw_{length}": width
    }
    return finish(data, f"CV_{length}", "candle", open_.index, offset, kwargs)


def equivolume(
    high: Series, low: Series, volume: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Equivolume

    Richard Arms's boxes: the height is the range of the bar, and the width is
    the volume divided by its average. A wide and low box is a move with much
    effort and little result.

    Sources:
        * Richard W. Arms Jr., "Volume Cycles in the Stock Market", 1983

    See Also:
        ```candle_volume```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Bars of the average volume. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: height and width
    """
    # Validate
    length = v_pos_default(length, 20)
    data = v_arrays(length, high, low, volume)
    if data is None:
        return

    # Calculate
    h, l, v = data
    width = divide(v, sma(v, length), 0)

    # Offset, Fill, Name and Category
    data = {
        f"EQVh_{length}": where(isnan(width), nan, h - l),
        f"EQVw_{length}": width
    }
    return finish(data, f"EQV_{length}", "candle", high.index, offset, kwargs)


def cdl_frying_pan(
    close: Series, length: Int = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Candle Type: Frying Pan Bottom and Dumpling Top

    A round bottom or top. The bottom is a lowest ```close``` in the middle
    half of the period and a last ```close``` above the first one. The top is
    the opposite.

    Sources:
        * Steve Nison, "Japanese Candlestick Charting Techniques", 1991

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        scalar (float): Value of a bottom, and with a minus sign of a top.
            Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 3, 20)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    result = nb_round(c, length)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CDL_FRYINGPAN_{length}", "candle", close.index,
        offset, kwargs
    )


@njit(cache=True)
def nb_round(x, n):
    result = full(x.size, nan)
    first, last = n // 4, n - n // 4
    for i in range(n - 1, x.size):
        window = x[i - n + 1:i + 1]
        if isnan(window).any():
            continue
        low, high = window.argmin(), window.argmax()
        result[i] = 0.0
        if first <= low < last and window[-1] > window[0]:
            result[i] = 1.0
        elif first <= high < last and window[-1] < window[0]:
            result[i] = -1.0
    return result


def cdl_new_price(
    close: Series, length: Int = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Candle Type: New Price Lines

    The Japanese "shinne" count: after 8 higher closes in a row a rise is
    exhausted, and after 8 lower ones a fall. Other counts are 10 and 13.

    Sources:
        * Steve Nison, "Beyond Candlesticks", 1994

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Closes in a row. Default: ```8```
        scalar (float): Value after a fall, and with a minus sign after a rise.
            Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 8)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(length+1, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    direction = sign(c - shift(c))
    result = 1.0 * (total(direction, length) == -length) \
        - 1.0 * (total(direction, length) == length)
    result = where(isnan(c - shift(c)), nan, result)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CDL_NEWPRICE_{length}", "candle", close.index,
        offset, kwargs
    )


def cdl_tower(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Candle Type: Tower Top and Tower Bottom

    A small candle between two tall ones of the opposite color. The body of a
    tall one is at least half of its range, and the small one at most 30%.

    Sources:
        * Steve Nison, "Japanese Candlestick Charting Techniques", 1991

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Value of a bottom, and with a minus sign of a top.
            Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(3, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    body = divide(abs(c - o), h - l, 0)
    tall, color = body >= 0.5, sign(c - o)
    found = tall & (shift(body) <= 0.3) & (shift(1.0 * tall, 2) == 1)
    result = where(found & (color > 0) & (shift(color, 2) < 0), 1.0, 0.0)
    result -= found & (color < 0) & (shift(color, 2) > 0)
    result = where(isnan(shift(body, 2) + shift(body) + body), nan, result)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, "CDL_TOWER", "candle", open_.index, offset, kwargs
    )


def cdl_tweezer(
    high: Series, low: Series, tolerance: IntFloat = None,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Candle Type: Tweezer Top and Tweezer Bottom

    Two candles with the same low, or else with the same high.

    Sources:
        * Steve Nison, "Japanese Candlestick Charting Techniques", 1991

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        tolerance (float): Difference that is still the same price, in percent.
            Default: ```0.1```
        scalar (float): Value of a bottom, and with a minus sign of a top.
            Default: ```100.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    tolerance = v_pos_default(tolerance, 0.1)
    scalar = v_scalar(scalar, 100.0)
    data = v_arrays(2, high, low)
    if data is None:
        return

    # Calculate
    h, l = data
    part, last_h, last_l = tolerance / 100, shift(h), shift(l)
    same_low = abs(l - last_l) <= part * maximum(abs(l), abs(last_l))
    same_high = abs(h - last_h) <= part * maximum(abs(h), abs(last_h))
    result = where(same_low, 1.0, where(same_high, -1.0, 0.0))
    result = where(isnan(last_h + last_l + h + l), nan, result)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result, f"CDL_TWEEZER_{tolerance}", "candle", high.index,
        offset, kwargs
    )


def candle_shape(
    open_: Series, high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Candle Shape

    The parts of each bar in relation to each other, for your own rules or for
    machine learning.

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: Body and wicks as part of the range from
            ```-1``` to ```1```: positive if the close is above the open, or if
            the upper wick is longer than the lower one. And the change from
            open to close, and the range, as part of the price
    """
    # Validate
    data = v_arrays(1, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    size = h - l
    upper, lower = h - maximum(o, c), minimum(o, c) - l

    # Offset, Fill, Name and Category
    data = {
        "CBODY": divide(c - o, size, 0),
        "CWICKS": divide(upper - lower, size, 0),
        "CCHANGE": divide(c - o, o),
        "CRANGE": divide(size, c)
    }
    return finish(data, "CSHAPE", "candle", open_.index, offset, kwargs)
