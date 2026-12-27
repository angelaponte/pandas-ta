# -*- coding: utf-8 -*-
from numpy import zeros
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_series
from pandas_ta.utils._result import finish
from ._ehlers import filtered, nb_peak_ratio, nb_super_smoother, smoother



def uniosc(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Universal Oscillator

    This indicator, by John Ehlers, is the smoothed change of the price in two
    bars, relative to its own recent peak. It is always between ```-1``` and
    ```1```, and it turns where it crosses zero.

    Sources:
        * John F Ehlers, "The Universal Oscillator", Technical Analysis of
            Stocks & Commodities, January 2015
        * [TA Lib](https://ta-lib.org/functions/uniosc)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Shorter cycles are removed. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    start = max(length - 1, 3) + 2
    close = v_series(close, start + 1)

    if close is None:
        return

    # Calculate
    def oscillator(x):
        change = zeros(x.size)
        change[2:] = 0.5 * (x[2:] - x[:-2])
        return nb_peak_ratio(nb_super_smoother(change, *smoother(length)), 0.991)

    result = filtered(close, oscillator, start)

    # Offset, Fill, Name and Category
    return finish(
        result, f"UNIOSC_{length}", "cycle", close.index, offset, kwargs
    )
