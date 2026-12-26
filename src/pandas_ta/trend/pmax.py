# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.volatility import atr
from pandas_ta.utils import (
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)



@njit(cache=True)
def nb_trailing_stop(x, distance):
    """A stop below ```x``` that only rises, until ```x``` falls below it. Then
    it is above ```x``` and it only falls, until ```x``` rises above it."""
    result = full(x.size, nan)
    lower, upper, rising = nan, nan, True
    for i in range(x.size):
        if isnan(x[i]) or isnan(distance[i]):
            continue

        if x[i] > upper:
            rising = True
        elif x[i] < lower:
            rising = False

        new_lower, new_upper = x[i] - distance[i], x[i] + distance[i]
        lower = max(lower, new_lower) if x[i] > lower else new_lower
        upper = min(upper, new_upper) if x[i] < upper else new_upper
        result[i] = lower if rising else upper
    return result


def pmax(
    high: Series, low: Series, close: Series,
    length: Int = None, multiplier: IntFloat = None, mamode: str = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Profit Maximizer

    Kivanc Ozbilgic's trailing stop is a ```supertrend``` around a moving average
    of the price instead of the price itself, for fewer false signals.

    Sources:
        * Kivanc Ozbilgic, "Profit Maximizer"

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the average and the ```atr```. Default:
            ```10```
        multiplier (float): How many ```atr``` the stop is away from the
            average. Default: ```3.0```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    multiplier = v_pos_default(multiplier, 3.0)
    mamode = v_mamode(mamode, "ema")
    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    average = ma(mamode, close, length=length, talib=mode_tal)
    distance = atr(high, low, close, length=length, talib=mode_tal)
    if average is None or distance is None:
        return

    stop = nb_trailing_stop(
        average.to_numpy(), (multiplier * distance).to_numpy()
    )
    pmax = Series(stop, index=close.index)

    # Offset
    if offset != 0:
        pmax = pmax.shift(offset)

    # Fill
    if "fillna" in kwargs:
        pmax.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    pmax.name = f"PMAX_{mamode[0].upper()}_{length}_{multiplier}"
    pmax.category = "trend"

    return pmax
