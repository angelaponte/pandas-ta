# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.hl2 import hl2
from pandas_ta.utils import v_offset, v_series



def medprice(
    high: Series, low: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Median Price

    The TA Lib name of ```hl2```.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    high = v_series(high, 1)
    low = v_series(low, 1)

    if high is None or low is None:
        return

    offset = v_offset(offset)

    # Calculate
    medprice = hl2(high, low)

    # Offset
    if offset != 0:
        medprice = medprice.shift(offset)

    # Fill
    if "fillna" in kwargs:
        medprice.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    medprice.name = "MEDPRICE"
    medprice.category = "overlap"

    return medprice
