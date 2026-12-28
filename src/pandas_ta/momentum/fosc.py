# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import linreg
from pandas_ta.utils import v_lowerbound, v_offset, v_series, v_talib



def fosc(
    close: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Forecast Oscillator

    Tushar Chande's oscillator is the percentage difference between ```close```
    and the value forecasted by the previous linear regression.

    Sources:
        * Tushar Chande and Stanley Kroll's "The New Technical Trader" Book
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
    close = v_series(close, length + 1)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    forecast = linreg(close, length=length, tsf=True, talib=mode_tal).shift(1)
    fosc = 100 * (close - forecast) / close.where(close != 0)

    # Offset
    if offset != 0:
        fosc = fosc.shift(offset)

    # Fill
    if "fillna" in kwargs:
        fosc.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    fosc.name = f"FOSC_{length}"
    fosc.category = "momentum"

    return fosc
