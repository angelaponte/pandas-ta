# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.cycle._hilbert import hilbert
from pandas_ta.maps import Imports
from pandas_ta.utils import v_offset, v_series, v_talib



def ht_dcperiod(
    close: Series,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Hilbert Transform - Dominant Cycle Period

    The length, in bars, of the dominant cycle of the price.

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
    """
    # Validate
    close = v_series(close, 2)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    if Imports["talib"] and mode_tal:
        from talib import HT_DCPERIOD
        period = HT_DCPERIOD(close)
    else:
        ht = hilbert(close, phase=False)
        period = ht["period"]

    # Offset
    if offset != 0:
        period = period.shift(offset)

    # Fill
    if "fillna" in kwargs:
        period.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    period.name = "HT_DCPERIOD"
    period.category = "cycle"

    return period
