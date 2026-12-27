# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar, v_series
from pandas_ta.utils._result import finish, seeded_ewm



def cdl_longshadow(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, percent: IntFloat = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Long Shadow

    A candle with a small body and one long shadow. It is bullish if the lower
    shadow is long, and bearish if the upper shadow is long.

    Sources:
        * [kand](https://github.com/rust-ta/kand)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the exponential average of the bodies. A small
            body is not larger than it. Default: ```14```
        percent (float): Size of a long shadow as a percentage of the candle.
            Default: ```75```
        scalar (float): Value of a bullish candle. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    open_ = v_series(open_, length)
    high = v_series(high, length)
    low = v_series(low, length)
    close = v_series(close, length)

    if open_ is None or high is None or low is None or close is None:
        return

    percent = v_pos_default(percent, 75)
    scalar = v_scalar(scalar, 100)

    # Calculate
    body = (close - open_).abs()
    small = body <= seeded_ewm(body, length, 2 / (length + 1))
    size = 0.01 * percent * (high - low)
    top, bottom = close.where(close > open_, open_), close.where(close < open_, open_)
    upper, lower = high - top >= size, bottom - low >= size
    result = scalar * (
        (small & lower & ~upper).astype(int) - (small & upper & ~lower).astype(int)
    )

    # Offset, Fill, Name and Category
    return finish(
        result, "CDL_LONGSHADOW", "candle", close.index, offset, kwargs
    )
