# -*- coding: utf-8 -*-
# Adapted from Wickra (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Trend indicators from the R community"""
from numba import njit
from numpy import full, isnan, maximum, nan, sign, sqrt, where
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_pos_default
from pandas_ta.utils._arrays import (
    divide,
    ema,
    linear,
    shift,
    sma,
    total,
    v_arrays
)
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_linreg

__all__ = [
    "pfe",
    "tii",
    "tlb",
    "trend_label",
    "trend_strength",
]


def pfe(
    close: Series, length: Int = None, smooth: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Polarized Fractal Efficiency

    Hans Hannula's measure of how straight the way of the price is, from -100
    for a line down to 100 for a line up. The distances include one unit per
    bar, so that the result depends on the unit of the price.

    Sources:
        * Hans Hannula, "Polarized Fractal Efficiency", Technical Analysis
          of Stocks & Commodities, January 1994

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        smooth (int): Bars of the average of the result. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    smooth = v_pos_default(smooth, 5)
    data = v_arrays(length+smooth, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    change = c - shift(c, length)
    path = total(sqrt((c - shift(c)) ** 2 + 1), length)
    raw = 100 * sign(change) * sqrt(change ** 2 + length ** 2) / path

    # Offset, Fill, Name and Category
    return finish(
        ema(raw, smooth), f"PFE_{length}_{smooth}", "trend", close.index,
        offset, kwargs
    )


def tii(
    close: Series, length: Int = None, signal: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Trend Intensity Index

    M. H. Pee's sum of the distances of the ```close``` above its average, in
    percent of all the distances. Values near 100 are a strong uptrend and near
    0 a strong downtrend.

    Sources:
        * M. H. Pee, "Trend Intensity Index", Technical Analysis of Stocks
          & Commodities, June 2002

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars of the average. Default: ```60```
        signal (int): Bars of the distances. Default: ```30```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 60)
    signal = v_pos_default(signal, 30)
    data = v_arrays(length+signal, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    distance = c - sma(c, length)
    above = total(where(isnan(distance), nan, maximum(distance, 0)), signal)

    # Offset, Fill, Name and Category
    return finish(
        100 * divide(above, total(abs(distance), signal), 0.5),
        f"TII_{length}_{signal}", "trend", close.index, offset, kwargs
    )


def trend_label(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trend Label

    The direction of the line of least squares through the period: 1 if it
    rises, -1 if it falls and 0 if it is flat.

    See Also:
        ```linregslope```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        sign(linear(c, length)[0]), f"TRENDLABEL_{length}", "trend",
        close.index, offset, kwargs
    )


def trend_strength(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trend Strength Index

    How well a line fits the prices of the period: the coefficient of
    determination, with the sign of the slope. It is between -1 and 1.

    See Also:
        ```rsquared``` and ```cti```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length, close)
    if data is None:
        return

    # Calculate
    c = data[0]
    r, _ = nb_rolling_linreg(c, length, True)

    # Offset, Fill, Name and Category
    return finish(
        sign(r) * r ** 2, f"TRENDSTR_{length}", "trend", close.index, offset,
        kwargs
    )


def tlb(
    close: Series, lines: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Three Line Break

    The direction of a Three Line Break chart: 1 while its last line rises and
    -1 while it falls. The direction only changes if the ```close``` is beyond
    all of the last three lines.

    Sources:
        * Steve Nison, "Beyond Candlesticks", 1994

    Parameters:
        close (pd.Series): ```close``` Series
        lines (int): Lines that a reversal has to break. Default: ```3```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty until the first line
    """
    # Validate
    lines = v_pos_default(lines, 3)
    data = v_arrays(2, close)
    if data is None:
        return

    # Calculate
    c = data[0]

    # Offset, Fill, Name and Category
    return finish(
        # There can not be more lines than bars
        nb_line_break(c, min(lines, c.size)), f"TLB_{lines}", "trend", close.index, offset,
        kwargs
    )


@njit(cache=True)
def nb_line_break(x, n):
    result = full(x.size, nan)
    ends, count, direction = full(n, nan), 0, 0.0
    for i in range(x.size):
        if isnan(x[i]):
            continue
        last = ends[(count - 1) % n]
        known = ends[:min(count, n)]
        if count == 0 or (direction >= 0 and x[i] > last) \
            or (direction < 0 and x[i] < last) \
            or (direction >= 0 and x[i] < known.min()) \
            or (direction < 0 and x[i] > known.max()):
            if count > 0:
                direction = 1.0 if x[i] > last else -1.0
            ends[count % n] = x[i]
            count += 1
        if count > 1:
            result[i] = direction
    return result
