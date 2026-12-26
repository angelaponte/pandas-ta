# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def adr(
    high: Series, low: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Average Daily Range

    The average range of the bars, without the gaps between them that the ```atr```
    includes.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```14```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    high = v_series(high, length)
    low = v_series(low, length)

    if high is None or low is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    adr = sma(high - low, length=length, talib=mode_tal)

    # Offset
    if offset != 0:
        adr = adr.shift(offset)

    # Fill
    if "fillna" in kwargs:
        adr.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    adr.name = f"ADR_{length}"
    adr.category = "volatility"

    return adr
