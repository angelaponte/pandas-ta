# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.volume import vwma
from pandas_ta.utils import v_choice, v_offset, v_pos_default, v_series
from pandas_ta.utils._validate import AVERAGES



def vwmacd(
    close: Series, volume: Series,
    fast: Int = None, slow: Int = None, signal: Int = None,
    mamode: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volume Weighted MACD

    Buff Dormeier's ```macd``` with volume weighted averages, so that bars with a
    large volume count more.

    Sources:
        * Buff Dormeier's "Investing with Volume Analysis" Book

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        fast (int): Fast period. Default: ```12```
        slow (int): Slow period. Default: ```26```
        signal (int): Signal period. Default: ```9```
        mamode (str): Average of the signal line: ```"vwma"``` or see
            ```help(ta.ma)```. Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    fast = v_pos_default(fast, 12)
    slow = v_pos_default(slow, 26)
    if slow < fast:
        fast, slow = slow, fast
    signal = v_pos_default(signal, 9)
    _length = slow + signal - 1
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if close is None or volume is None:
        return

    mamode = v_choice(mamode, "ema", (*AVERAGES, "vwma"))
    offset = v_offset(offset)

    # Calculate
    fast_ma = vwma(close, volume, length=fast)
    slow_ma = vwma(close, volume, length=slow)
    vwmacd = fast_ma - slow_ma

    if mamode == "vwma":
        signalma = vwma(vwmacd, volume, length=signal)
    else:
        signalma = ma(mamode, vwmacd, length=signal)
    if signalma is None:
        return  # Not enough data

    _props = f"_{fast}_{slow}_{signal}"

    df = DataFrame({
        f"VWMACD{_props}": vwmacd,
        f"VWMACDh{_props}": vwmacd - signalma,
        f"VWMACDs{_props}": signalma
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"VWMACD{_props}"
    df.category = "momentum"

    return df
