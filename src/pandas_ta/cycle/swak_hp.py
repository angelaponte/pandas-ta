# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils._filters import swiss_army_knife
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def swak_hp(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """High Pass Filter

    The one pole high pass mode of John Ehlers's Swiss Army Knife Indicator. It
    removes the trend and keeps cycles shorter than the period.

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
    length = v_lowerbound(length, 4, 20)
    close = v_series(close, 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    result = swiss_army_knife(close.to_numpy(), "hp", length)
    swak_hp = Series(result, index=close.index)

    # Offset
    if offset != 0:
        swak_hp = swak_hp.shift(offset)

    # Fill
    if "fillna" in kwargs:
        swak_hp.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    swak_hp.name = f"SWAKHP_{length}"
    swak_hp.category = "cycle"

    return swak_hp
