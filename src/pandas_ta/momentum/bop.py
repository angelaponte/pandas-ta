# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_offset,
    v_scalar,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._inputs import has_talib



def bop(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Balance of Power

    This indicator attempts to quantify the market strength of buyers
    versus sellers.

    Sources:
        * [worden](http://www.worden.com/TeleChartHelp/Content/Indicators/Balance_of_Power.htm)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): Scalar. Default: ```1```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    open_ = v_series(open_)
    high = v_series(high)
    low = v_series(low)
    close = v_series(close)

    if open_ is None or high is None or low is None or close is None:
        return

    scalar = v_scalar(scalar, 1)
    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, open_, high, low, close) and close.size:
        from talib import BOP
        bop = scalar * BOP(open_, high, low, close)
    else:
        range_ = (high - low).clip(lower=0)
        bop = scalar * Series(divide(close - open_, range_, 0), close.index)

    # Offset
    if offset != 0:
        bop = bop.shift(offset)

    # Fill
    if "fillna" in kwargs:
        bop.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    bop.name = f"BOP"
    bop.category = "momentum"

    return bop
