# -*- coding: utf-8 -*-
from numpy import maximum, minimum
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_series



def wad(
    high: Series, low: Series, close: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Williams Accumulation/Distribution

    Larry Williams's running total of how far each bar closed from it's true low
    when the price rose, or from it's true high when it fell. Despite the name,
    it does not use the volume.

    Sources:
        * [tulipindicators](https://tulipindicators.org/wad)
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
    high = v_series(high, 2)
    low = v_series(low, 2)
    close = v_series(close, 2)

    if high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    prev_close = close.shift(1)
    rise = close - minimum(low, prev_close)
    fall = close - maximum(high, prev_close)
    move = rise.where(close > prev_close, fall.where(close < prev_close, 0.0))
    wad = move.where(close.notna() & prev_close.notna()).cumsum()

    # Offset
    if offset != 0:
        wad = wad.shift(offset)

    # Fill
    if "fillna" in kwargs:
        wad.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    wad.name = "WAD"
    wad.category = "volume"

    return wad
