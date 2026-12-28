# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series



def rocr100(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rate of Change Ratio, 100 Scale

    The price as a percentage of the previous price.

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
    rocr100 = 100 * close / previous.where(previous != 0)

    # Offset
    if offset != 0:
        rocr100 = rocr100.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rocr100.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rocr100.name = f"ROCR100_{length}"
    rocr100.category = "momentum"

    return rocr100
