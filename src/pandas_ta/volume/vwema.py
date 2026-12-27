# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.overlap import hlc3
from pandas_ta.utils import v_mamode, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from .vwma import vwma



def vwema(
    high: Series, low: Series, close: Series, volume: Series,
    length: Int = None, ma_length: Int = None, mamode: str = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Volume Weighted Exponential Moving Average

    An exponential moving average of the volume weighted average of the typical
    price.

    Sources:
        * [ta-numba](https://github.com/JadenJ09/ta-numba)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): Period of the volume weighted average. Default: ```14```
        ma_length (int): Period of its moving average. Default: ```20```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    ma_length = v_pos_default(ma_length, 20)
    _length = length + ma_length - 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)
    volume = v_series(volume, _length)

    if high is None or low is None or close is None or volume is None:
        return

    mamode = v_mamode(mamode, "ema")

    # Calculate
    typical_price = hlc3(high, low, close, talib=v_talib(talib))
    average = vwma(typical_price, volume, length=length)
    if average is None:
        return
    vwema = ma(mamode, average, length=ma_length)
    if vwema is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    return finish(
        vwema, f"VWEMA_{length}_{ma_length}", "volume",
        close.index, offset, kwargs
    )
