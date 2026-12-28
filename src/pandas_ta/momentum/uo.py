# -*- coding: utf-8 -*-
from numpy import maximum, minimum
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_drift,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._arrays import divide, shift, total
from pandas_ta.utils._inputs import has_talib



def uo(
    high: Series, low: Series, close: Series,
    fast: Int = None, medium: Int = None, slow: Int = None,
    fast_w: IntFloat = None, medium_w: IntFloat = None, slow_w: IntFloat = None,
    talib: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ultimate Oscillator

    This indicator, by Larry Williams, attempts to identify momentum.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Ultimate_Oscillator_(UO))

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        fast (int): The Fast %K period. Default: ```7```
        medium (int): The Slow %K period. Default: ```14```
        slow (int): The Slow %D period. Default: ```28```
        fast_w (float): The Fast %K period. Default: ```4.0```
        medium_w (float): The Slow %K period. Default: ```2.0```
        slow_w (float): The Slow %D period. Default: ```1.0```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = v_pos_default(fast, 7)
    medium = v_pos_default(medium, 14)
    slow = v_pos_default(slow, 28)
    fast, medium, slow = sorted((fast, medium, slow))
    _length = max(fast, medium, slow) + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    fast_w = v_pos_default(fast_w, 4.0)
    medium_w = v_pos_default(medium_w, 2.0)
    slow_w = v_pos_default(slow_w, 1.0)
    mode_tal = v_talib(talib)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, high, low, close) and drift == 1 \
        and (fast_w, medium_w, slow_w) == (4.0, 2.0, 1.0):
        from talib import ULTOSC
        uo = ULTOSC(high, low, close, fast, medium, slow)
    else:
        previous = shift(close.to_numpy(), drift)
        lowest = minimum(low.to_numpy(), previous)
        bp = close.to_numpy() - lowest  # Buying Pressure
        tr = maximum(high.to_numpy(), previous) - lowest

        # As in TA Lib, it is zero without any range
        uo = 100 * sum(
            w * divide(total(bp, int(n)), total(tr, int(n)), 0)
            for n, w in ((fast, fast_w), (medium, medium_w), (slow, slow_w))
        ) / (fast_w + medium_w + slow_w)
        uo = Series(uo, index=close.index)

    # Offset
    if offset != 0:
        uo = uo.shift(offset)

    # Fill
    if "fillna" in kwargs:
        uo.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    uo.name = f"UO_{fast}_{medium}_{slow}"
    uo.category = "momentum"

    return uo
