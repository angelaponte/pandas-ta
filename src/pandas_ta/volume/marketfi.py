# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_series



def marketfi(
    high: Series, low: Series, volume: Series,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Market Facilitation Index

    Bill Williams's price range per unit of volume.

    Sources:
        * Bill Williams's "Trading Chaos" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        volume (pd.Series): ```volume``` Series
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    high = v_series(high, 1)
    low = v_series(low, 1)
    volume = v_series(volume, 1)

    if high is None or low is None or volume is None:
        return

    offset = v_offset(offset)

    # Calculate
    hl_range = high - low
    marketfi = hl_range / volume.where(volume != 0)
    marketfi = marketfi.mask((volume == 0) & (hl_range == 0), 0.0)

    # Offset
    if offset != 0:
        marketfi = marketfi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        marketfi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    marketfi.name = "MARKETFI"
    marketfi.category = "volume"

    return marketfi
