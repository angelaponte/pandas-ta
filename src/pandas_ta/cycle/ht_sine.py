# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.cycle._hilbert import hilbert
from pandas_ta.maps import Imports
from pandas_ta.utils import v_offset, v_series, v_talib



def ht_sine(
    close: Series,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hilbert Transform - Sine Wave

    The sine of the phase of the dominant cycle, and the same 45 degrees ahead.
    Their crossings anticipate the turning points when the price has a cycle.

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
        (pd.DataFrame): 2 columns
    """
    # Validate
    close = v_series(close, 2)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    if Imports["talib"] and mode_tal:
        from talib import HT_SINE
        sine, lead = HT_SINE(close)
    else:
        ht = hilbert(close, phase=True)
        sine, lead = ht["sine"], ht["lead"]

    df = DataFrame({
        "HT_SINE": sine,
        "HT_LEADSINE": lead
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = "HT_SINE"
    df.category = "cycle"

    return df
