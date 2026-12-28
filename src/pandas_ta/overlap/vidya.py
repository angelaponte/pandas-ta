# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_drift, v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import divide, shift, total
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._result import finish


@njit(cache=True)
def _variable_average(x, weight, begin):
    """Exponential average with a weight per bar, which starts at the price
    before ```begin```"""
    out = np.full(x.size, np.nan)
    if not 1 <= begin < x.size:
        return out
    value = x[begin - 1]
    for t in range(begin, x.size):
        value += weight[t] * (x[t] - value)
        out[t] = value
    return out


def _momentum_ratio(price, length, drift):
    """Chande Momentum Oscillator between -1 and 1, 0 without any change"""
    change = price - shift(price, drift)
    return divide(total(change, length), total(abs(change), length), 0)


@skip_missing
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
        talib (bool): No effect. TA Lib's CMO has smoothed changes, unlike
            Chande's, so the result would depend on the installation.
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
    close = v_series(close, length + drift)
    if close is None:
        return None
    offset = v_offset(offset)

    price = close.to_numpy()
    ratio = _momentum_ratio(price, length, drift)
    weight = 2 / (length + 1) * np.abs(ratio)
    # The first change is at the bar drift
    result = _variable_average(price, weight, length + drift - 1)

    return finish(
        result, f"VIDYA_{length}", "overlap", close.index, offset, kwargs
    )
