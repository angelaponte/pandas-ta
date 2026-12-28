# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import ema
from pandas_ta.utils import v_pos_default, v_series, v_talib
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._result import finish
from pandas_ta.volatility.atr import atr



def macdv(
    high: Series, low: Series, close: Series, fast: Int = None,
    slow: Int = None, signal: Int = None, scalar: IntFloat = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """MACD-V

    This indicator, by Alex Spiroglou, is the ```macd``` as a percentage of the
    average true range. Its values are comparable between markets and periods
    with a different volatility.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/macdv)
        * Alex Spiroglou, "MACD-V: Volatility Normalised Momentum", 2022

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        fast (int): The short period. Default: ```12```
        slow (int): The long period, also of the ATR. Default: ```26```
        signal (int): Period of the signal line. Default: ```9```
        scalar (float): Scalar. Default: ```100```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: macdv, histogram, signal
    """
    # Validate
    fast = v_pos_default(fast, 12)
    slow = v_pos_default(slow, 26)
    signal = v_pos_default(signal, 9)
    if slow < fast:
        fast, slow = slow, fast
    _length = slow + signal
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    scalar = v_pos_default(scalar, 100)
    mode_tal = v_talib(talib)

    # Calculate
    fast_ma = ema(close, length=fast, talib=mode_tal)
    slow_ma = ema(close, length=slow, talib=mode_tal)
    atr_ = atr(high, low, close, length=slow, talib=mode_tal)
    if fast_ma is None or slow_ma is None or atr_ is None:
        return  # Not enough data

    # Without any movement of the price it is neutral
    difference = fast_ma - slow_ma
    # Rounding errors are not a difference
    equal = difference.abs() <= 1e-12 * slow_ma.abs()
    macdv = scalar * Series(
        divide(difference.mask(equal, 0.0), atr_, 0), index=close.index
    )
    average = ema(macdv, length=signal, talib=mode_tal)
    if average is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    _props = f"_{fast}_{slow}_{signal}"
    data = {
        f"MACDV{_props}": macdv,
        f"MACDVh{_props}": macdv - average,
        f"MACDVs{_props}": average,
    }
    return finish(
        data, f"MACDV{_props}", "momentum", close.index, offset, kwargs
    )
