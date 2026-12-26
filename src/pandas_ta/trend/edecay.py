# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series



@njit(cache=True)
def nb_edecay(x, factor):
    result = full(x.size, nan)
    previous = nan
    for i in range(x.size):
        previous *= factor
        if not isnan(x[i]):
            if isnan(previous) or x[i] > previous:
                previous = x[i]
            result[i] = previous
    return result


def edecay(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Exponential Decay

    The highest recent value, which decays by a fixed fraction per bar until the
    price is above it.

    Sources:
        * [tulipindicators](https://tulipindicators.org/edecay)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The decay per bar is ```1 / length```. Default:
            ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 5)
    close = v_series(close, 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    result = nb_edecay(close.to_numpy(), 1 - 1 / length)
    edecay = Series(result, index=close.index)

    # Offset
    if offset != 0:
        edecay = edecay.shift(offset)

    # Fill
    if "fillna" in kwargs:
        edecay.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    edecay.name = f"EDECAY_{length}"
    edecay.category = "trend"

    return edecay
