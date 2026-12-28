# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from .variance import variance



def stdev(
    close: Series, length: Int = None,
    ddof: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Standard Deviation

    Calculates a rolling Standard Deviation.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        ddof (int): Delta Degrees of Freedom. Default: ```1```
        talib (bool): No effect. The result of TA Lib has the rounding errors
            of all the earlier bars.
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * TA Lib always uses ```ddof=0```.
        * The divisor used in calculations is: ```N - ddof```, where ```N```
          is the number of elements.
    """
    # Validate
    length = v_pos_default(length, 30)
    close = v_series(close, length)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    stdev = sqrt(variance(close=close, length=length, ddof=ddof))

    # Offset
    if offset != 0:
        stdev = stdev.shift(offset)

    # Fill
    if "fillna" in kwargs:
        stdev.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    stdev.name = f"STDEV_{length}"
    stdev.category = "statistics"

    return stdev
