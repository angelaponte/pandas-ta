# -*- coding: utf-8 -*-
from numpy import full, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_ascending,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._windows import nb_rolling_mean


def np_wma(x, n, asc):
    if asc:
        return nb_rolling_mean(x, n, True)
    # The same backwards, where each window ends at its first bar
    result = full(x.size, nan)
    backwards = nb_rolling_mean(x[::-1].copy(), n, True)[::-1]
    result[n - 1:] = backwards[:x.size - n + 1]
    return result


def wma(
    close: Series, length: Int = None,
    asc: bool = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Weighted Moving Average

    This indicator is a Moving Average where the weights are linearly
    increasing and the most recent data has the heaviest weight.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Moving_average#Weighted_moving_average)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        asc (bool): Recent values weigh more. Default: ```True```
        talib (bool): It has no effect. The sums of TA Lib keep the rounding
            errors of all the bars before. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length)

    if close is None:
        return

    asc = v_ascending(asc)
    offset = v_offset(offset)

    # Calculate
    wma = Series(np_wma(close.to_numpy(), length, asc), index=close.index)

    # Offset
    if offset != 0:
        wma = wma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        wma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    wma.name = f"WMA_{length}"
    wma.category = "overlap"

    return wma
