# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils._filters import swiss_army_knife
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def swak_butter(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Butterworth Filter

    A smooth two pole filter with little lag, also known as the Two Pole
    Butterworth mode of John Ehlers's Swiss Army Knife Indicator.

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
    result = swiss_army_knife(close.to_numpy(), "butter", length)
    swak_butter = Series(result, index=close.index)

    # Offset
    if offset != 0:
        swak_butter = swak_butter.shift(offset)

    # Fill
    if "fillna" in kwargs:
        swak_butter.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    swak_butter.name = f"SWAKBUTTER_{length}"
    swak_butter.category = "overlap"

    return swak_butter
