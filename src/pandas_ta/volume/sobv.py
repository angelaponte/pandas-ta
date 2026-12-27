# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from .obv import obv



def sobv(
    close: Series, volume: Series, length: Int = None, mamode: str = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Smoothed On-Balance Volume

    A moving average of ```obv```.

    Sources:
        * [talipp](https://github.com/nardew/talipp)

    Parameters:
        close (pd.Series): ```close``` Series
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```7```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 7)
    close = v_series(close, length)
    volume = v_series(volume, length)

    if close is None or volume is None:
        return

    mamode = v_mamode(mamode, "sma")

    # Calculate
    sobv = ma(mamode, obv(close, volume, talib=v_talib(talib)), length=length)
    if sobv is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    return finish(sobv, f"SOBV_{length}", "volume", close.index, offset, kwargs)
