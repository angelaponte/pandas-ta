# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_drift,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._windows import rolling_sum



def mfi(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, talib: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Money Flow Index

    This indicator is an oscillator that attempts to quantify buying and
    selling pressure.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Money_Flow_(MFI))

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```14```
        talib (bool): It has no effect, both are the same. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    price = (high + low + close) / 3.0
    change, flow = price.diff(drift), price * volume
    known = change.notna() & flow.notna()
    rises = rolling_sum(flow.where(change > 0, 0.0).where(known), length)
    falls = rolling_sum(flow.where(change < 0, 0.0).where(known), length)
    # It is neutral without any flow
    mfi = Series(divide(100 * rises, rises + falls, 50), index=close.index)

    # Offset
    if offset != 0:
        mfi = mfi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        mfi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    mfi.name = f"MFI_{length}"
    mfi.category = "volume"

    return mfi
