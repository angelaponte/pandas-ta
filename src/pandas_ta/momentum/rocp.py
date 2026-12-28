# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series



def rocp(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rate of Change Percentage

    The change of the price as a fraction of the previous price.

    Sources:
        * [TA Lib](https://ta-lib.org)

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
    close = v_series(close, length + 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    previous = close.shift(length)
    rocp = (close - previous) / previous.where(previous != 0)

    # Offset
    if offset != 0:
        rocp = rocp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rocp.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rocp.name = f"ROCP_{length}"
    rocp.category = "momentum"

    return rocp
