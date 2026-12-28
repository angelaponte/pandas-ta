# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma as _ma
from pandas_ta.utils import (
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.volatility import atr



@njit(cache=True)
def nb_atrts(x, ma, atr_, start):
    """Below the price in an uptrend, else above it"""
    m = x.size
    result = full(m, nan)
    for i in range(start, m):
        if isnan(ma[i]) or isnan(atr_[i]):
            continue  # Some averages start later
        up = x[i] > ma[i]
        stop = x[i] - atr_[i] if up else x[i] + atr_[i]
        # Only trail within the same trend, a new trend has a new stop
        if not isnan(result[i - 1]) and up == (x[i - 1] > ma[i - 1]):
            prior = result[i - 1]
            if (stop < prior) if up else (stop > prior):
                stop = prior
        result[i] = stop
    return result


@skip_missing
def atrts(
    high: Series, low: Series, close: Series, length: Int = None,
    ma_length: Int = None, multiplier: IntFloat = None,
    mamode: str = None, talib: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """ATR Trailing Stop

    This indicator attempts to identify exits for long and short positions.
    To determine trend, it uses a moving average with a scalable ATR.

    Sources:
        * [motivewave](https://www.motivewave.com/studies/atr_trailing_stops.htm)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        ma_length (int): MA Length. Default: ```20```
        multiplier (float): ATR multiplier. Default: ```3.0```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        percent (bool): Return as percent. Default: ```False```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    ma_length = v_pos_default(ma_length, 20)
    _length = length + ma_length
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    multiplier = v_pos_default(multiplier, 3.0)
    mamode = v_mamode(mamode, "ema")
    mode_tal = v_talib(talib)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    # mamode is for the trend's moving average, the ATR is always Wilder's
    atr_ = atr(
        high=high, low=low, close=close, length=length,
        drift=drift, talib=mode_tal
    )
    if atr_ is None or all(isnan(atr_)):
        return  # Emergency Break

    atr_ *= multiplier
    ma_ = _ma(mamode, close, length=ma_length, talib=mode_tal)
    if ma_ is None:
        return  # Not enough data

    np_close, np_ma, np_atr = close.to_numpy(), ma_.to_numpy(), atr_.to_numpy()
    np_atrts_ = nb_atrts(np_close, np_ma, np_atr, max(length, ma_length))

    percent = kwargs.pop("percent", False)
    if percent:
        np_atrts_ *= 100 / np_close

    atrts = Series(np_atrts_, index=close.index)

    # Offset
    if offset != 0:
        atrts = atrts.shift(offset)

    # Fill
    if "fillna" in kwargs:
        atrts.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"ATRTS{mamode[0]}{'p' if percent else ''}"
    atrts.name = f"{_props}_{length}_{ma_length}_{multiplier}"
    atrts.category = "volatility"

    return atrts
