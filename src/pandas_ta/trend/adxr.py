# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.trend.adx import adx
from pandas_ta.utils import v_lowerbound, v_offset, v_pos_default, v_series



def adxr(
    high: Series, low: Series, close: Series,
    length: Int = None, signal_length: Int = None, scalar: IntFloat = None,
    mamode: str = None, talib: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Average Directional Movement Rating

    Welles Wilder's average of the current ```adx``` and that of a period
    earlier, which is smoother.

    Sources:
        * J. Welles Wilder's "New Concepts in Technical Trading Systems" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        signal_length (int): ```adx``` period. Default: ```length```
        scalar (float): How much to magnify. Default: ```100```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    signal_length = v_pos_default(signal_length, length)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    df_ = adx(
        high, low, close, length=length, signal_length=signal_length,
        adxr_length=length - 1, scalar=scalar, mamode=mamode, talib=talib,
        drift=drift
    )
    if df_ is None:
        return

    df = DataFrame({
        f"ADXR_{signal_length}": df_.iloc[:, 1],
        f"DMP_{length}": df_.iloc[:, 2],
        f"DMN_{length}": df_.iloc[:, 3]
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"ADXR_{signal_length}"
    df.category = "trend"

    return df
