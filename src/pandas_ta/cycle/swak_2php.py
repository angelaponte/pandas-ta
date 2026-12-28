# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils._filters import swiss_army_knife
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def swak_2php(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Two Pole High Pass Filter

    The two pole high pass mode of John Ehlers's Swiss Army Knife Indicator. It
    removes more of the trend than the one pole filter.

    Sources:
        * John F Ehlers, "Swiss Army Knife Indicator", Technical Analysis of Stocks & Commodities, January 2006
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    close = v_series(close, 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    result = swiss_army_knife(close.to_numpy(), "2php", length)
    swak_2php = Series(result, index=close.index)

    # Offset
    if offset != 0:
        swak_2php = swak_2php.shift(offset)

    # Fill
    if "fillna" in kwargs:
        swak_2php.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    swak_2php.name = f"SWAK2PHP_{length}"
    swak_2php.category = "cycle"

    return swak_2php
