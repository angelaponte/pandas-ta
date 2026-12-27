# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_series
from pandas_ta.utils._result import finish
from ._ehlers import (
    filtered,
    nb_high_pass,
    nb_super_smoother,
    roofing_coefficients,
    smoother
)



def roofing(
    close: Series, length: Int = None, hp_length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Roofing Filter

    This filter, by John Ehlers, removes the trend with a high pass filter and
    the noise with a SuperSmoother. What remains are the cycles between both
    periods, around zero.

    Sources:
        * John F Ehlers, "Cycle Analytics for Traders", 2013
        * [TA Lib](https://ta-lib.org/functions/roofing)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Shorter cycles are removed. Default: ```10```
        hp_length (int): Longer cycles are removed. Default: ```48```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 10)
    hp_length = v_lowerbound(hp_length, 2, 48)
    start = max(length - 1, 3)
    close = v_series(close, start + 1)

    if close is None:
        return

    # Calculate
    c0, c1, c2 = roofing_coefficients(hp_length)
    result = filtered(close, lambda x: nb_super_smoother(
        nb_high_pass(x, c0, c1, c2, 1), *smoother(length)
    ), start)

    # Offset, Fill, Name and Category
    return finish(
        result, f"ROOFING_{length}_{hp_length}", "cycle",
        close.index, offset, kwargs
    )
