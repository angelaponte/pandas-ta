# -*- coding: utf-8 -*-
from functools import partial
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import from_first



def hma(
    close: Series, length: Int = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Hull Moving Average

    This indicator, by Alan Hull, attempts to reduce lag compared to
    classical moving averages.

    Sources:
        * [Alan Hull](https://alanhull.com/hull-moving-average)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        mamode (str): See ```help(ta.ma)```. Default: ```"wma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        talib (bool): If installed, use TA Lib. Default: ```True```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length + 2)

    if close is None:
        return

    mamode = v_mamode(mamode, "wma")
    offset = v_offset(offset)

    # Calculate
    half_length = max(int(length / 2), 1)
    sqrt_length = int(sqrt(length))
    talib = kwargs.get("talib")

    from pandas_ta.ma import ma  # It also has this one
    maf = ma(mamode, close, length=half_length, talib=talib)
    mas = ma(mamode, close, length=length, talib=talib)
    if maf is None or mas is None:
        return  # Not enough data
    hma = from_first(
        partial(ma, mamode), 2 * maf - mas, length=sqrt_length, talib=talib
    )
    if hma is None:
        return  # Not enough data

    # Offset
    if offset != 0:
        hma = hma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        hma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    average = {"wma": "", "ema": "e", "sma": "s"}.get(mamode, mamode)
    hma.name = f"HMA{average}_{length}"
    hma.category = "overlap"

    return hma
