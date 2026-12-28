# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema, hlc3, sma
from pandas_ta.utils import (
    v_lowerbound,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)



def wavetrend(
    high: Series, low: Series, close: Series,
    length: Int = None, ma_length: Int = None, signal: Int = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """WaveTrend Oscillator

    The distance of the typical price to it's average, relative to the average
    distance, similar to the ```cci```, and smoothed.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Channel period. Default: ```10```
        ma_length (int): Smoothing period. Default: ```21```
        signal (int): Signal period. Default: ```4```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    length = v_lowerbound(length, 1, 10)
    ma_length = v_pos_default(ma_length, 21)
    signal = v_pos_default(signal, 4)
    _length = 2 * length + ma_length + signal - 3
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    typical = hlc3(high, low, close, talib=mode_tal)
    distance = typical - ema(typical, length=length, talib=mode_tal)
    # Rounding errors are not a distance
    equal = distance.abs() <= 1e-12 * typical.abs()
    distance = distance.mask(equal, 0.0)
    deviation = 0.015 * ema(distance.abs(), length=length, talib=mode_tal)
    index = (distance / deviation.where(deviation > 0)).mask(deviation <= 0, 0.0)

    wt = ema(index, length=ma_length, talib=mode_tal)
    wt_signal = sma(wt, length=signal, talib=mode_tal)

    _props = f"_{length}_{ma_length}_{signal}"

    df = DataFrame({
        f"WT{_props}": wt,
        f"WTs{_props}": wt_signal
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"WAVETREND{_props}"
    df.category = "momentum"

    return df
