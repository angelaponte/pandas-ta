# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series



def stderr(
    close: Series,
    length: Int = None, ddof: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Standard Error

    The standard error of the mean of ```length``` values.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        ddof (int): Delta degrees of freedom. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    close = v_series(close, length)

    if close is None:
        return

    ddof = int(ddof) if isinstance(ddof, int) and 0 <= ddof < length else 1
    offset = v_offset(offset)

    # Calculate
    stderr = close.rolling(length).std(ddof=ddof) / sqrt(length)

    # Offset
    if offset != 0:
        stderr = stderr.shift(offset)

    # Fill
    if "fillna" in kwargs:
        stderr.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    stderr.name = f"STDERR_{length}"
    stderr.category = "statistics"

    return stderr
