# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def stoch_mi(
    high: Series, low: Series, close: Series,
    length: Int = None, fast: Int = None, slow: Int = None,
    signal: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Stochastic Momentum Index

    William Blau's oscillator compares ```close``` with the midpoint of the
    recent range, both twice smoothed. Not to be confused with the SMI Ergodic,
    ```smi```.

    Sources:
        * William Blau's "Momentum, Direction, and Divergence" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the range. Default: ```13```
        fast (int): Second smoothing period. Default: ```2```
        slow (int): First smoothing period. Default: ```25```
        signal (int): Signal period. Default: ```9```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    length = v_pos_default(length, 13)
    fast = v_pos_default(fast, 2)
    slow = v_pos_default(slow, 25)
    if slow < fast:
        fast, slow = slow, fast
    signal = v_pos_default(signal, 9)
    _length = length + fast + slow + signal - 3
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    highest = high.rolling(length).max()
    lowest = low.rolling(length).min()

    def smooth(x):
        x = ema(x, length=slow, talib=mode_tal)
        return ema(x, length=fast, talib=mode_tal)

    distance = smooth(close - 0.5 * (highest + lowest))
    half_range = 0.5 * smooth(highest - lowest)

    smi = 100 * distance / half_range.where(half_range > 0)
    smi = smi.mask(half_range <= 0, 0.0)
    signalma = ema(smi, length=signal, talib=mode_tal)

    _props = f"_{length}_{fast}_{slow}_{signal}"

    df = DataFrame({
        f"STOCHMI{_props}": smi,
        f"STOCHMIs{_props}": signalma
    }, index=close.index)

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    df.name = f"STOCHMI{_props}"
    df.category = "momentum"

    return df
