# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.hlc3 import hlc3
from pandas_ta.utils import v_offset, v_series



def typprice(
    high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Typical Price

    The TA Lib name of ```hlc3```.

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
    typprice = hlc3(high, low, close)

    # Offset
    if offset != 0:
        typprice = typprice.shift(offset)

    # Fill
    if "fillna" in kwargs:
        typprice.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    typprice.name = "TYPPRICE"
    typprice.category = "overlap"

    return typprice
