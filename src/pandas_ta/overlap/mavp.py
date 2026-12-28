# -*- coding: utf-8 -*-
from numpy import floor, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series



def mavp(
    close: Series, periods: Series,
    min_length: Int = None, max_length: Int = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Moving Average with Variable Period

    A moving average whose period can be different at each bar.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        periods (pd.Series): Series with the period of each bar
        min_length (int): The smallest period. Default: ```2```
        max_length (int): The largest period. Default: ```30```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    min_length = v_pos_default(min_length, 2)
    max_length = v_pos_default(max_length, 30)
    if max_length < min_length:
        min_length, max_length = max_length, min_length
    close = v_series(close, 1)
    periods = v_series(periods, 1)

    if close is None or periods is None:
        return

    mamode = v_mamode(mamode, "sma")
    offset = v_offset(offset)

    # Calculate
    # As in TA Lib, periods outside of the limits become the nearest limit
    lengths = floor(periods.reindex(close.index)).clip(min_length, max_length)

    mavp = Series(nan, index=close.index)
    for length in lengths.dropna().unique():
        average = ma(mamode, close, length=int(length))
        if average is not None:
            mavp = mavp.mask(lengths == length, average)

    # Offset
    if offset != 0:
        mavp = mavp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        mavp.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    mavp.name = f"MAVP_{min_length}_{max_length}"
    mavp.category = "overlap"

    return mavp
