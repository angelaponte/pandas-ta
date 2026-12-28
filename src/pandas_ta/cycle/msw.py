# -*- coding: utf-8 -*-
from numpy import arange, convolve, cos, hypot, nan, pi, sin, sqrt
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._windows import rolling_sum



def msw(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """MESA Sine Wave

    John Ehlers's sine wave of a cycle with a fixed period: the sine of it's
    phase, and the same 45 degrees ahead. Their crossings anticipate the
    turning points when the price has such a cycle.

    Sources:
        * John F Ehlers's "Rocket Science for Traders" Book

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period of the cycle. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    length = v_lowerbound(length, 1, 5)
    close = v_series(close, length)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    # Measure the cycle of this period: it's cosine and sine parts
    angle = 2 * pi * arange(length) / length
    np_close = close.to_numpy()
    real = convolve(np_close, cos(angle))[:close.size]
    imaginary = convolve(np_close, sin(angle))[:close.size]
    real[:length - 1] = nan

    # sin(phase) and sin(phase + 45), where phase = arctan2(imaginary, real) + 90
    size = hypot(real, imaginary)
    flat = size <= 1e-12 * rolling_sum(close.abs(), length).to_numpy()
    size[flat] = nan
    sine = Series(real / size, index=close.index)
    lead = Series((real - imaginary) / (size * sqrt(2)), index=close.index)

    df = DataFrame({
        f"MSW_SINE_{length}": sine,
        f"MSW_LEAD_{length}": lead
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"MSW_{length}"
    df.category = "cycle"

    return df
