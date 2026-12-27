# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.maps import Imports
from pandas_ta.utils import (
    v_drift, v_offset, v_pos_default, v_series, v_talib
)
from pandas_ta.utils._result import finish


@njit(cache=True)
def _variable_average(x, weight, begin):
    """Exponential average from 0 with a weight per bar, hidden until it has
    left 0 (or until 0 is the price)."""
    out = np.full(x.size, np.nan)
    value = 0.0
    visible = False
    for t in range(begin, x.size):
        value = weight[t] * x[t] + (1 - weight[t]) * value
        visible = visible or value != 0 or x[t] == 0
        if visible:
            out[t] = value
    return out


def _momentum_ratio(close, length, drift):
    """Chande Momentum Oscillator between -1 and 1"""
    change = close.diff(drift)
    net = change.rolling(length).sum()
    gross = change.abs().rolling(length).sum()
    # Counting is exact, but a rolling sum of prices can leave a residue
    # where it should be 0.
    moves = change.ne(0).astype(float).rolling(length).sum()
    return (net / gross).mask(moves == 0, 0.0)


def vidya(
    close: Series, length: Int = None, talib: bool = None,
    drift: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Variable Index Dynamic Average

    This indicator, by Tushar Chande, is similar to an EMA but it has a
    dynamically adjusted lookback period dependent based on CMO.

    Sources:
        * Tushar S. Chande, "Adapting Moving Averages to Market Volatility",
            Stocks & Commodities V10:3, 1992
        * [perfecttrendsystem](https://www.perfecttrendsystem.com/blog_mt4_2/en/vidya-indicator-for-mt4)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        talib (bool): If installed, use TA Lib. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        Sometimes used as a moving average or a trend identifier.
    """
    length = v_pos_default(length, 14)
    drift = v_drift(drift)
    close = v_series(close, length + abs(drift))
    if close is None:
        return None

    use_talib = v_talib(talib) and Imports["talib"] and drift == 1
    offset = v_offset(offset)

    price = close.to_numpy()
    present = np.flatnonzero(~np.isnan(price))
    if present.size:
        # TA-Lib has no CMO of a single bar
        if use_talib and length > 1:
            from talib import CMO
            ratio = 0.01 * CMO(price, length)
        else:
            ratio = _momentum_ratio(close, length, drift).to_numpy()
        weight = 2 / (length + 1) * np.abs(ratio)
        # Without a negative drift: the first changes are not missing then
        begin = int(present[0]) + length + max(drift, 0) - 1
        result = _variable_average(price, weight, begin)
    else:
        result = np.full(price.size, np.nan)

    return finish(
        result, f"VIDYA_{length}", "overlap", close.index, offset, kwargs
    )
