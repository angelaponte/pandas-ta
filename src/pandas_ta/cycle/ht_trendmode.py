# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.cycle._hilbert import hilbert
from pandas_ta.utils import v_offset, v_series, v_talib
from pandas_ta.utils._inputs import has_talib, skip_missing



@skip_missing
def ht_trendmode(
    close: Series,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Hilbert Transform - Trend vs Cycle Mode

    ```1``` when the price has a trend and ```0``` when it has a cycle.

    Sources:
        * John F Ehlers's "Rocket Science for Traders" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        There is no cycle if the price does not move, for example during a
        halt. Then the result depends on rounding errors.
    """
    # Validate
    close = v_series(close, 2)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, close):
        from talib import HT_TRENDMODE
        mode = HT_TRENDMODE(close)
    else:
        ht = hilbert(close, phase=True)
        mode = ht["trendmode"]
    # TA Lib has zeros instead of missing values for the first bars
    mode = mode.astype(float).where(close.notna().cumsum() > 63)

    # Offset
    if offset != 0:
        mode = mode.shift(offset)

    # Fill
    if "fillna" in kwargs:
        mode.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    mode.name = "HT_TRENDMODE"
    mode.category = "cycle"

    return mode
