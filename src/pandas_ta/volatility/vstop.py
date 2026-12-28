# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numba import njit
from numpy import full, isnan, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import v_sizes
from .atr import atr



@njit(cache=True)
def nb_vstop(close, arc, n):
    """```arc``` is the distance of the stop from the most favorable close. The
    first ```n``` closes select the first direction, which is only a guess, so
    there are no results until the first reversal."""
    m = close.size
    stop, direction = full(m, nan), full(m, nan)
    count, last_arc = 0, nan
    first = extreme = highest = lowest = nan
    trend, reversed_ = 0, False
    for i in range(m):
        if isnan(close[i]):
            continue
        if count < n:
            if count == 0:
                first = highest = lowest = close[i]
            highest, lowest = max(highest, close[i]), min(lowest, close[i])
            count += 1
            if count == n:
                trend = 1 if close[i] > first else -1
                extreme = highest if trend > 0 else lowest
        elif not isnan(last_arc):
            sar = extreme - trend * last_arc
            if reversed_:
                stop[i], direction[i] = sar, trend
            if trend * (close[i] - sar) < 0:
                trend, extreme, reversed_ = -trend, close[i], True
            elif trend * (close[i] - extreme) > 0:
                extreme = close[i]
        if not isnan(arc[i]):
            last_arc = arc[i]
    return stop, direction


def vstop(
    high: Series, low: Series, close: Series, length: Int = None,
    multiplier: IntFloat = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Volatility Stop

    This system, by Welles Wilder, has a stop at a multiple of the average true
    range from the best close of the current trade. It reverses when the price
    closes beyond it.

    Sources:
        * J. Welles Wilder, "New Concepts in Technical Trading Systems", 1978
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/VolatilityStop/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the ATR. Default: ```7```
        multiplier (float): Multiple of the ATR. Default: ```3```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: stop, and direction of the trade that has
            it, ```1``` or ```-1```. They start after the first reversal.

    Note:
        The stop of a bar only uses the previous bars, so it is known before
        the bar starts.
    """
    # Validate
    length = v_lowerbound(length, 1, 7)
    high = v_series(high, length + 1)
    low = v_series(low, length + 1)
    close = v_series(close, length + 1)

    if high is None or low is None or close is None:
        return

    multiplier = float(v_pos_default(multiplier, 3))

    # Calculate
    atr_ = atr(high, low, close, length=length, talib=v_talib(talib))
    if atr_ is None:
        return  # Not enough data
    np_close, arc = close.to_numpy(), (multiplier * atr_).to_numpy()
    v_sizes(np_close, arc)
    stop, direction = nb_vstop(np_close, arc, length)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{multiplier}"
    data = {f"VSTOP{_props}": stop, f"VSTOPd{_props}": direction}
    return finish(
        data, f"VSTOP{_props}", "volatility", close.index, offset, kwargs
    )
