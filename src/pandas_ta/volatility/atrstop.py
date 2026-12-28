# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numba import njit
from numpy import full, isnan, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_lowerbound, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import v_sizes
from .atr import atr



@njit(cache=True)
def nb_atrstop(close, above, below):
    """The stops only move in the direction of the trend. ```above``` and
    ```below``` are the ones that the current bar would have."""
    m = close.size
    stop, direction = full(m, nan), full(m, nan)
    upper = lower = last = nan
    trend = 1
    for i in range(m):
        if isnan(close[i]):
            continue
        if not (isnan(above[i]) or isnan(below[i])):
            if isnan(upper):
                trend = 1 if not close[i] < last else -1
                upper, lower = above[i], below[i]
            if above[i] < upper or last > upper:
                upper = above[i]
            if below[i] > lower or last < lower:
                lower = below[i]
            if above[i] > below[i]:  # Without a range nothing has changed
                trend = -1 if close[i] <= (lower if trend > 0 else upper) else 1
            stop[i] = lower if trend > 0 else upper
            direction[i] = trend
        last = close[i]
    return stop, direction


def atrstop(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, wicks: bool = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """ATR Trailing Stop

    This stop, by Welles Wilder, is at a multiple of the average true range
    from the price. It only moves with the trend, and changes to the other
    side when the price closes beyond it.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/AtrStop/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the ATR. Default: ```21```
        multiplier (float): Multiple of the ATR. Default: ```3```
        wicks (bool): The distance is from the high and the low instead of the
            close. Default: ```False```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns: stop, direction, stop if long and stop if
            short
    """
    # Validate
    length = v_lowerbound(length, 1, 21)
    high = v_series(high, length + 1)
    low = v_series(low, length + 1)
    close = v_series(close, length + 1)

    if high is None or low is None or close is None:
        return

    multiplier = float(v_pos_default(multiplier, 3))
    wicks = v_bool(wicks, False)

    # Calculate
    atr_ = atr(high, low, close, length=length, talib=v_talib(talib))
    if atr_ is None:
        return  # Not enough data
    np_close = close.to_numpy()
    above = ((high if wicks else close) + multiplier * atr_).to_numpy()
    below = ((low if wicks else close) - multiplier * atr_).to_numpy()
    v_sizes(np_close, above, below)
    stop, direction = nb_atrstop(np_close, above, below)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{multiplier}"
    data = {
        f"ATRSTOP{_props}": stop,
        f"ATRSTOPd{_props}": direction,
        f"ATRSTOPl{_props}": Series(stop).where(direction > 0).to_numpy(),
        f"ATRSTOPs{_props}": Series(stop).where(direction < 0).to_numpy(),
    }
    return finish(
        data, f"ATRSTOP{_props}", "volatility", close.index, offset, kwargs
    )
