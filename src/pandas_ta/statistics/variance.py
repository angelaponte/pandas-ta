# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import rolling_moments



def variance(
    close: Series, length: Int = None,
    ddof: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Variance

    Calculates a rolling Variance.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        ddof (int): Delta Degrees of Freedom. Default: ```1```
        talib (bool): No effect. The result of TA Lib has the rounding errors
            of all the earlier bars.
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        min_periods (int): Number of values that a result needs.
            Default: ```length```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * TA Lib always uses ```ddof=0```.
        * The divisor used in calculations is: ```N - ddof```, where ```N```
          is the number of elements.
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    if "min_periods" in kwargs and kwargs["min_periods"] is not None:
        min_periods = int(kwargs["min_periods"])
    else:
        min_periods = length
    close = v_series(close, max(length, min_periods))

    if close is None:
        return

    ddof = v_lowerbound(ddof, 0, 1, strict=False)
    ddof = int(ddof) if ddof < length else 1
    offset = v_offset(offset)

    # Calculate
    count, _, squares, _, _ = rolling_moments(close, length, min_periods)
    variance = Series(divide(squares, count - ddof), index=close.index)

    # Offset
    if offset != 0:
        variance = variance.shift(offset)

    # Fill
    if "fillna" in kwargs:
        variance.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    variance.name = f"VAR_{length}"
    variance.category = "statistics"

    return variance
