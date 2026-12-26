# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.momentum import dm
from pandas_ta.utils import v_offset, v_pos_default, v_series



def minus_dm(
    high: Series, low: Series,
    length: Int = None, mamode: str = None, talib: bool = None,
    drift: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Minus Directional Movement

    The column of the downward movement of ```dm```.

    Sources:
        * J. Welles Wilder's "New Concepts in Technical Trading Systems" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period. Default: ```14```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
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

    offset = v_offset(offset)

    # Calculate
    df = dm(high, low, length=length, mamode=mamode, talib=talib, drift=drift)
    if df is None:
        return
    minus_dm = df.iloc[:, 1].copy()

    # Offset
    if offset != 0:
        minus_dm = minus_dm.shift(offset)

    # Fill
    if "fillna" in kwargs:
        minus_dm.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    minus_dm.name = f"MINUS_DM_{length}"
    minus_dm.category = "trend"

    return minus_dm
