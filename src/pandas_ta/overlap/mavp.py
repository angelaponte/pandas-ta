# -*- coding: utf-8 -*-
from numpy import floor, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series



def mavp(
    close: Series, periods: Series,
    minperiod: Int = None, maxperiod: Int = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Moving Average with Variable Period

    A moving average whose period can be different at each bar.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        periods (pd.Series): Series with the period of each bar
        minperiod (int): The smallest period. Default: ```2```
        maxperiod (int): The largest period. Default: ```30```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    minperiod = v_pos_default(minperiod, 2)
    maxperiod = v_pos_default(maxperiod, 30)
    if maxperiod < minperiod:
        minperiod, maxperiod = maxperiod, minperiod
    close = v_series(close, 1)
    periods = v_series(periods, 1)

    if close is None or periods is None:
        return

    mamode = v_mamode(mamode, "sma")
    offset = v_offset(offset)

    # Calculate
    # As in TA Lib, periods outside of the limits become the nearest limit
    lengths = floor(periods.reindex(close.index)).clip(minperiod, maxperiod)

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
    mavp.name = f"MAVP_{minperiod}_{maxperiod}"
    mavp.category = "overlap"

    return mavp
