# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import finite, rolling_dot, rolling_sum


def cg(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Center of Gravity

    This indicator, by John Ehlers, attempts to identify turning points with
    minimal to zero lag and smoothing.

    Sources:
        * [MESA Software](http://www.mesasoftware.com/papers/TheCGOscillator.pdf)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    # The most recent close has a weight of 1 and the oldest: length
    coefficients = range(length, 0, -1)
    numerator = rolling_dot(finite(close.to_numpy()), coefficients)
    cg = Series(
        divide(-numerator, rolling_sum(close, length).to_numpy()),
        index=close.index
    )

    # Offset
    if offset != 0:
        cg = cg.shift(offset)

    # Fill
    if "fillna" in kwargs:
        cg.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    cg.name = f"CG_{length}"
    cg.category = "momentum"

    return cg
