# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.momentum.rsi import rsi
from pandas_ta.overlap import ema, sma
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def dosc(
    close: Series,
    length: Int = None, first: Int = None, second: Int = None,
    signal: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Derivative Oscillator

    Constance Brown's oscillator is a twice smoothed ```rsi``` less it's own
    moving average, shown as a histogram.

    Sources:
        * Constance Brown's "Technical Analysis for the Trading Professional" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The ```rsi``` period. Default: ```14```
        first (int): First smoothing period. Default: ```5```
        second (int): Second smoothing period. Default: ```3```
        signal (int): Period of the average. Default: ```9```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    first = v_pos_default(first, 5)
    second = v_pos_default(second, 3)
    signal = v_pos_default(signal, 9)
    close = v_series(close, length + first + second + signal - 2)

    if close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    rsi_ = rsi(close, length=length, talib=mode_tal)
    smoothed = ema(rsi_, length=first, talib=mode_tal)
    smoothed = ema(smoothed, length=second, talib=mode_tal)
    dosc = smoothed - sma(smoothed, length=signal, talib=mode_tal)

    # Offset
    if offset != 0:
        dosc = dosc.shift(offset)

    # Fill
    if "fillna" in kwargs:
        dosc.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    dosc.name = f"DOSC_{length}_{first}_{second}_{signal}"
    dosc.category = "momentum"

    return dosc
