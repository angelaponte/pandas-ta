# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, isnan, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_series
from pandas_ta.utils._result import finish



@njit(cache=True, error_model="numpy")
def nb_rolling_maxdd(x, n):
    result = full(x.size, nan)
    for end in range(n - 1, x.size):
        peak, worst = x[end - n + 1], 0.0
        for i in range(end - n + 1, end + 1):
            if isnan(x[i]):
                worst = nan
                break
            peak = max(peak, x[i])
            if peak > 0:
                worst = max(worst, 1 - x[i] / peak)
        result[end] = 100 * worst
    return result


def maxdd(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Maximum Drawdown

    The largest decrease, in percent, from a high to a later price of the same
    window.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/maxdd)

    See Also:
        ```ta.max_drawdown()``` for a whole Series

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column, from ```0``` to ```100```
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    close = v_series(close, length)

    if close is None:
        return

    # Calculate
    result = nb_rolling_maxdd(close.to_numpy(), length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"MAXDD_{length}", "performance", close.index, offset, kwargs
    )
