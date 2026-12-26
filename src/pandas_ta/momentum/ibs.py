# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_series



def ibs(
    high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Internal Bar Strength

    The position of ```close``` in the range of the bar, from ```0``` (the low)
    to ```1``` (the high). A bar without a range is ```0.5```.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    high = v_series(high, 1)
    low = v_series(low, 1)
    close = v_series(close, 1)

    if high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    hl_range = high - low
    ibs = (close - low) / hl_range.where(hl_range != 0)
    ibs = ibs.mask(hl_range == 0, 0.5)

    # Offset
    if offset != 0:
        ibs = ibs.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ibs.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    ibs.name = "IBS"
    ibs.category = "momentum"

    return ibs
