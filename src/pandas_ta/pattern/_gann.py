# -*- coding: utf-8 -*-
"""Lines, levels and cycles after W. D. Gann."""
from numpy import arange, full, isin, isnan, maximum, nan, sqrt, where
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    highest, lowest, shift, v_arrays, wilder_atr
)
from pandas_ta.utils._pivots import swing_points
from pandas_ta.utils._result import finish

__all__ = ["gann_fan", "gann_levels", "gann_square9", "gann_time"]


def gann_fan(
    high: Series, low: Series, close: Series, threshold: IntFloat = None,
    scale: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Gann Fan

    Nine lines from the last swing, upward from a low and downward from a
    high, with slopes from 1/8 to 8 units of price per bar. The unit is the
    average true range when the swing became known. A price that crosses one
    line is expected to go on to the next.

    Sources:
        * W. D. Gann, "How to Make Profits in Commodities", 1942

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        threshold (float): Smallest swing in percent, below 100.
            Default: ```5.0```
        scale (float): Average true ranges per unit. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 9 columns: the lines with the slopes 1/8, 1/4, 1/3,
            1/2, 1, 2, 3, 4 and 8
    """
    # Validate
    arrays = v_arrays(20, high, low, close)
    if arrays is None:
        return
    threshold = float(v_pos_default(threshold, 5.0))
    threshold = threshold if threshold < 100 else 5.0
    scale = float(v_pos_default(scale, 1.0))

    # Calculate
    # Without this, a swing that becomes known on a bar with only the close
    # missing would have no unit.
    missing = isnan(arrays[0] + arrays[1] + arrays[2])
    for x in arrays:
        x[missing] = nan
    prices, bars, kinds, known = swing_points(*arrays[:2], threshold, 1)
    atr = wilder_atr(*arrays, 14)

    bar = arange(atr.size)
    begin = maximum.accumulate(where(known == 1, bar, -1))
    unit = where(begin >= 0, scale * atr[begin], nan)
    move = -kinds * unit * (bar - bars[0])

    # Offset, Fill, Name and Category
    slopes = {
        "1x8": 1 / 8, "1x4": 1 / 4, "1x3": 1 / 3, "1x2": 1 / 2, "1x1": 1.0,
        "2x1": 2.0, "3x1": 3.0, "4x1": 4.0, "8x1": 8.0
    }
    data = {f"GFAN_{s}": prices[0] + k * move for s, k in slopes.items()}
    return finish(data, "GFAN", "pattern", high.index, offset, kwargs)


def gann_levels(
    high: Series, low: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Gann Levels

    Divides the range of the last bars in eighths and thirds. The levels,
    the half above all, are expected to be support and resistance.

    Sources:
        * W. D. Gann, "How to Make Profits in Commodities", 1942

    See Also:
        ```fib_retracement```

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```50```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 11 columns: the levels at 0, 12.5, 25, 33.3, 37.5, 50,
            62.5, 66.7, 75, 87.5 and 100 percent of the range
    """
    # Validate
    length = int(v_lowerbound(length, 1, 50, strict=False))
    arrays = v_arrays(length, high, low)
    if arrays is None:
        return

    # Calculate
    missing = isnan(arrays[0] + arrays[1])
    for x in arrays:
        x[missing] = nan
    bottom = lowest(arrays[1], length)
    span = highest(arrays[0], length) - bottom

    # Offset, Fill, Name and Category
    parts = {
        "0": 0.0, "12.5": 1 / 8, "25": 1 / 4, "33.3": 1 / 3, "37.5": 3 / 8,
        "50": 1 / 2, "62.5": 5 / 8, "66.7": 2 / 3, "75": 3 / 4,
        "87.5": 7 / 8, "100": 1.0
    }
    data = {f"GLEVEL_{x}": bottom + f * span for x, f in parts.items()}
    return finish(
        data, f"GLEVEL_{length}", "pattern", high.index, offset, kwargs
    )


def gann_square9(
    close: Series, unit: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Gann Square of Nine

    The levels that are a part of a turn away from the last close on the
    spiral of numbers, where a full turn changes the square root by 2. Unlike
    the other indicators it depends on the unit of the price: the levels are
    others if the prices are in cents instead of dollars.

    Sources:
        * W. D. Gann, "How to Make Profits in Commodities", 1942

    Parameters:
        close (pd.Series): ```close``` Series
        unit (float): The price of one step on the spiral. Default: ```1.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 8 columns: the levels at -360, -180, -90, -45, 45, 90,
            180 and 360 degrees from the last close
    """
    # Validate
    arrays = v_arrays(2, close)
    if arrays is None:
        return
    unit = float(v_pos_default(unit, 1.0))

    # Calculate
    last = shift(arrays[0])
    last = where((last > 0) & ~isnan(arrays[0]), last, nan)
    root = sqrt(last / unit)

    data = {}
    for degrees in (-360, -180, -90, -45, 45, 90, 180, 360):
        q = root + degrees / 180
        data[f"GSQ9_{degrees}"] = where(q >= 0, unit * q * q, nan)

    # Offset, Fill, Name and Category
    return finish(data, "GSQ9", "pattern", close.index, offset, kwargs)


def gann_time(
    high: Series, low: Series, threshold: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Gann Time Cycles

    The number of bars since the last swing, and if it is one of the numbers
    where a change of the trend is expected, such as 45, 90, 144 or 360.

    Sources:
        * W. D. Gann, "How to Make Profits in Commodities", 1942

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        threshold (float): Smallest swing in percent, below 100.
            Default: ```10.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: bars since the swing, signal (1 or 0)
    """
    # Validate
    arrays = v_arrays(20, high, low)
    if arrays is None:
        return
    threshold = float(v_pos_default(threshold, 10.0))
    threshold = threshold if threshold < 100 else 10.0

    # Calculate
    _, bars, _, _ = swing_points(*arrays, threshold, 1)
    age = arange(bars.shape[1]) - bars[0]
    cycles = (30, 45, 60, 90, 120, 135, 144, 180, 225, 270, 315, 360)
    signal = full(age.size, nan)
    valid = ~isnan(age)
    signal[valid] = isin(age[valid], cycles)

    # Offset, Fill, Name and Category
    data = {f"GTIME_{threshold}": age, f"GTIMEs_{threshold}": signal}
    return finish(
        data, f"GTIME_{threshold}", "pattern", high.index, offset, kwargs
    )
