# -*- coding: utf-8 -*-
from numpy import where
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_offset, v_scalar, v_series
from pandas_ta.utils._result import finish


def cdl_inside(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    asbool: bool = None,
    scalar: IntFloat = None,
    offset: Int = None,
    *, signed: bool = None,
    **kwargs: DictLike
) -> Series:
    """Inside Bar

    Attempts to identify an "Inside" candle which is smaller than it's
    previous candle.

    Sources:
        * A bar inside the range of the bar before it, a common price pattern

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        asbool (bool): Return booleans. Default: ```False```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```
        signed (bool): Negative if ```close < open```. Default: ```False```

    Other Parameters:
        fillna (value): Replaces ```na```'s with ```value```.

    Returns:
        (pd.Series): 1 column
    """
    open_, high, low, close = map(v_series, (open_, high, low, close))
    if any(price is None for price in (open_, high, low, close)):
        return None

    result = (high < high.shift(1)) & (low > low.shift(1))
    if not v_bool(asbool, False):
        size = v_scalar(scalar, 100)
        if v_bool(signed, False):
            size = where(close >= open_, size, -size)
        result = where(result, size, 0.0)

    return finish(
        result, "CDL_INSIDE", "candle", close.index, v_offset(offset), kwargs
    )
