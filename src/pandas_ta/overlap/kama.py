# -*- coding: utf-8 -*-
import numpy as np
from numba import njit
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_drift, v_mamode, v_offset, v_pos_default, v_series
)
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_sum


@njit(cache=True)
def _adaptive_average(x, weight, begin, value):
    """Exponential average with a weight per bar. ```value``` is the average
    at the bar before ```begin```."""
    out = np.full(x.size, np.nan)
    out[begin - 1] = value
    for t in range(begin, x.size):
        value += weight[t] * (x[t] - value)
        out[t] = value
    return out


def _first_valid(values):
    """Position of the first value that is not missing, or None"""
    present = np.flatnonzero(~np.isnan(values))
    return int(present[0]) if present.size else None


@skip_missing
def kama(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    mamode: str = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Kaufman's Adaptive Moving Average

    This indicator, by Perry Kaufman, attempts to find the overall trend by
    adapting to volatility.

    Sources:
        * Perry J. Kaufman, "Smarter Trading", 1995
        * [stockcharts](https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:kaufman_s_adaptive_moving_average)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        fast (int): Fast MA period. Default: ```2```
        slow (int): Slow MA period. Default: ```30```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 10)
    fast = v_pos_default(fast, 2)
    slow = v_pos_default(slow, 30)
    drift = v_drift(drift)
    warmup = length + drift - 1
    close = v_series(close, max(fast, slow, warmup))
    if close is None:
        return None

    mamode = v_mamode(mamode, "sma")
    offset = v_offset(offset)

    options = {
        key: value for key, value in kwargs.items()
        if key not in ("fillna", "length")
    }
    average = ma(mamode, close.iloc[drift - 1:], length=length, **options)
    if average is None:
        return None
    start = np.full(close.size, np.nan)
    start[drift - 1:] = average.to_numpy()
    start_valid = _first_valid(start)
    if start_valid is None:
        return None

    travel = close.diff(length).abs()
    path = rolling_sum(close.diff(drift).abs(), length)
    efficiency = divide(travel, path, 0)
    quickest, slowest = 2 / (fast + 1), 2 / (slow + 1)
    weight = (efficiency * (quickest - slowest) + slowest) ** 2

    begin = max(warmup, start_valid + 1, _first_valid(weight) or 0)
    result = _adaptive_average(
        close.to_numpy(), weight, begin, start[begin - 1]
    )
    return finish(
        result, f"KAMA_{length}_{fast}_{slow}", "overlap", close.index,
        offset, kwargs
    )
