# -*- coding: utf-8 -*-
from numpy import nan
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.momentum import dm
from pandas_ta.utils import v_lowerbound, v_offset, v_scalar, v_series
from pandas_ta.utils._inputs import skip_missing



@skip_missing
def dx(
    high: Series, low: Series, close: Series,
    length: Int = None, scalar: IntFloat = None, mamode: str = None,
    talib: bool = None, drift: Int = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Directional Movement Index

    Welles Wilder's difference between the up and down movement as a percentage
    of both. The ```adx``` is it's average.

    Sources:
        * J. Welles Wilder's "New Concepts in Technical Trading Systems" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): How much to magnify. Default: ```100```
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
    length = v_lowerbound(length, 1, 14)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    scalar = v_scalar(scalar, 100)
    offset = v_offset(offset)

    # Calculate
    df = dm(high, low, length=length, mamode=mamode, talib=talib, drift=drift)
    if df is None:
        return
    pos, neg = df.iloc[:, 0], df.iloc[:, 1]

    total = pos + neg
    dx = scalar * (pos - neg).abs() / total.where(total != 0)
    dx = dx.mask(total == 0, 0.0)
    dx.iloc[:length] = nan  # There is no true range at the first bar

    # Offset
    if offset != 0:
        dx = dx.shift(offset)

    # Fill
    if "fillna" in kwargs:
        dx.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    dx.name = f"DX_{length}"
    dx.category = "trend"

    return dx
