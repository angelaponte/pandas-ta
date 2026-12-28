# -*- coding: utf-8 -*-
from numpy import isnan, maximum, minimum, where
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_offset,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import has_talib



def true_range(
    high: Series, low: Series, close: Series,
    talib: bool = None, prenan: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """True Range

    This indicator attempts to quantify a High-Low range including potential
    gap scenarios.

    Sources:
        * [macroption](https://www.macroption.com/true-range/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        talib (bool): If installed, use TA Lib. Default: ```True```
        prenan (bool): The first bar has no close before it, so it has no
            result. If ```False```, it is ```high - low``` there.
            Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    _length = 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mode_tal = v_talib(talib)
    prenan = v_bool(prenan, True)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, high, low, close) and drift == 1 and prenan:
        from talib import TRANGE
        true_range = TRANGE(high, low, close)
    else:
        np_high, np_low = high.to_numpy(), low.to_numpy()
        # The last close that is known, if one is missing
        previous = close.ffill().shift(drift).to_numpy()
        true_range = maximum(np_high, previous) - minimum(np_low, previous)
        if not prenan:
            true_range = where(isnan(previous), np_high - np_low, true_range)
        true_range = Series(true_range, index=close.index)

    if all(isnan(true_range)):
        return  # Emergency Break

    # Offset
    if offset != 0:
        true_range = true_range.shift(offset)

    # Fill
    if "fillna" in kwargs:
        true_range.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    true_range.name = f"TRUERANGE_{drift}"
    true_range.category = "volatility"

    return true_range
