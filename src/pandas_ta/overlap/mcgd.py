# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series



@njit(cache=True)
def nb_mcgd(x, n, k):
    m = x.size
    result = full(m, nan)

    previous = nan
    for i in range(m):
        if isnan(x[i]):
            continue  # Missing values do not affect the later results
        if isnan(previous):
            previous = x[i]
            continue
        if previous == 0:  # There is no ratio to it, so it starts again
            previous = x[i]
        else:
            # After a large fall it would be less than 1. Then the average
            # would be on the other side of the price.
            d = max(k * n * (x[i] / previous) ** 4, 1.0)
            previous += (x[i] - previous) / d
        result[i] = previous
    return result


def mcgd(
    close: Series, length: Int = None, c: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """McGinley Dynamic Indicator

    This indicator, by John R. McGinley, is not a moving average but a
    differential smoothing technique.

    Sources:
        * John R. McGinley, a Certified Market Technician (CMT) and former
          editor of the Market Technicians Association's Journal of
          Technical Analysis.
        * [investopedia](https://www.investopedia.com/articles/forex/09/mcginley-dynamic-indicator.asp)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        c (float): Denominator multiplier. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        Sometimes ```c``` is set to ```0.6```.
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length)

    if close is None:
        return

    c = float(c) if isinstance(c, float) and 0 < c <= 1 else 1
    offset = v_offset(offset)

    # Calculate
    mcg_ds = Series(
        nb_mcgd(close.to_numpy(), length, float(c)), index=close.index
    )

    # Offset
    if offset != 0:
        mcg_ds = mcg_ds.shift(offset)

    # Fill
    if "fillna" in kwargs:
        mcg_ds.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    mcg_ds.name = f"MCGD_{length}"
    mcg_ds.category = "overlap"

    return mcg_ds
