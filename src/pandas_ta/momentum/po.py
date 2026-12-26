# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import linreg
from pandas_ta.utils import v_lowerbound, v_offset, v_series, v_talib



def po(
    close: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Projection Oscillator

    The percentage difference between ```close``` and it's linear regression.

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
    regression = linreg(close, length=length, talib=mode_tal)
    po = 100 * (close - regression) / regression.where(regression != 0)

    # Offset
    if offset != 0:
        po = po.shift(offset)

    # Fill
    if "fillna" in kwargs:
        po.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    po.name = f"PO_{length}"
    po.category = "momentum"

    return po
