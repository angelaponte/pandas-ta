# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.ohlc4 import ohlc4
from pandas_ta.utils import v_offset, v_series



def avgprice(
    open_: Series, high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Average Price

    The TA Lib name of ```ohlc4```.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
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
    open_ = v_series(open_, 1)
    high = v_series(high, 1)
    low = v_series(low, 1)
    close = v_series(close, 1)

    if open_ is None or high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    avgprice = ohlc4(open_, high, low, close)

    # Offset
    if offset != 0:
        avgprice = avgprice.shift(offset)

    # Fill
    if "fillna" in kwargs:
        avgprice.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    avgprice.name = "AVGPRICE"
    avgprice.category = "overlap"

    return avgprice
