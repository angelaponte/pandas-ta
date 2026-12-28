# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._windows import nb_rolling_mean, rolling_moments


def sma(
    close: Series, length: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Simple Moving Average

    This indicator is the the textbook moving average, a rolling sum of
    values divided by the window period (or length).

    Sources:
        * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/simple-moving-average-sma/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        talib (bool): It has no effect. The sums of TA Lib keep the rounding
            errors of all the bars before. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        min_periods (int): Number of values that a result needs.
            Default: ```length```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    if "min_periods" in kwargs and kwargs["min_periods"] is not None:
        min_periods = int(kwargs["min_periods"])
    else:
        min_periods = length
    close = v_series(close, max(length, min_periods))

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    if min_periods != length:
        sma = rolling_moments(close, length, min_periods)[1]
        sma = Series(sma, index=close.index)
    else:
        np_close = close.to_numpy()
        sma = nb_rolling_mean(np_close, length, False)
        sma = Series(sma, index=close.index)

    # Offset
    if offset != 0:
        sma = sma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        sma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    sma.name = f"SMA_{length}"
    sma.category = "overlap"

    return sma
