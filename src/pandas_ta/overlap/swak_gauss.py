# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils._filters import swiss_army_knife
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def swak_gauss(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Gaussian Filter

    The two pole Gaussian mode of John Ehlers's Swiss Army Knife Indicator. It
    has less lag than the Butterworth filter.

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
    result = swiss_army_knife(close.to_numpy(), "gauss", length)
    swak_gauss = Series(result, index=close.index)

    # Offset
    if offset != 0:
        swak_gauss = swak_gauss.shift(offset)

    # Fill
    if "fillna" in kwargs:
        swak_gauss.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    swak_gauss.name = f"SWAKGAUSS_{length}"
    swak_gauss.category = "overlap"

    return swak_gauss
