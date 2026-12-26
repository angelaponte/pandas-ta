# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap.linreg import linreg
from pandas_ta.utils import v_lowerbound, v_offset, v_series, v_talib



def linregslope(
    close: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Linear Regression Slope

    The change per bar of the linear regression line. See
    ```linreg```.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    close = v_series(close, length)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    linregslope = linreg(close, length=length, talib=mode_tal, slope=True)

    # Offset
    if offset != 0:
        linregslope = linregslope.shift(offset)

    # Fill
    if "fillna" in kwargs:
        linregslope.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    linregslope.name = f"LINREGm_{length}"
    linregslope.category = "overlap"

    return linregslope
