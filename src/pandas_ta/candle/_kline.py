# -*- coding: utf-8 -*-
# Adapted from klineR (MIT License), rewritten in Python with changes. See
# THIRD_PARTY_LICENSES.
"""Candlestick patterns of the R package klineR that TA-Lib does not have"""
from numpy import isnan, maximum, minimum, nan, sign, where
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default
from pandas_ta.utils._arrays import shift, v_arrays
from pandas_ta.utils._result import finish

__all__ = [
    "cdl_cannon",
    "cdl_rising_sun",
]


def cdl_cannon(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Cannon

    A pattern of the Chinese market that is also known as Red-Green-Red: a
    rising bar, a falling one, and a rising one that closes above the first.
    And the same for a falling market.

    Sources:
        * [klineR](https://cran.r-project.org/package=klineR)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): How much to magnify. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. ```scalar```, ```-scalar``` or 0
    """
    # Validate
    scalar = v_pos_default(scalar, 100)
    data = v_arrays(3, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    up = where(isnan(c - o), nan, sign(c - o))
    up1, up2, c2 = shift(up), shift(up, 2), shift(c, 2)
    rise = (up2 > 0) & (up1 < 0) & (up > 0) & (c > c2)
    fall = (up2 < 0) & (up1 > 0) & (up < 0) & (c < c2)
    result = where(isnan(up + up1 + up2), nan, 1.0 * rise - fall)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result + 0.0, "CDL_CANNON", "candle", open_.index, offset,
        kwargs
    )


def cdl_rising_sun(
    open_: Series, high: Series, low: Series, close: Series,
    scalar: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rising Sun and Downpour

    Two patterns of the Chinese market. Rising Sun: after a falling bar, the
    next one opens above its close and closes above its open. Downpour: after a
    rising bar, the next one opens below its close and closes below its open.

    Sources:
        * [klineR](https://cran.r-project.org/package=klineR)

    See Also:
        ```cdl_pattern``` with ```name="engulfing"```

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        scalar (float): How much to magnify. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. ```scalar``` for Rising Sun, ```-scalar``` for
            Downpour, or 0
    """
    # Validate
    scalar = v_pos_default(scalar, 100)
    data = v_arrays(2, open_, high, low, close)
    if data is None:
        return

    # Calculate
    o, h, l, c = data
    o1, c1 = shift(o), shift(c)
    rise = (c1 < o1) & (o > c1) & (c > maximum(o, o1))
    fall = (c1 > o1) & (o < c1) & (c < minimum(o, o1))
    result = where(isnan(o + c + o1 + c1), nan, 1.0 * rise - fall)

    # Offset, Fill, Name and Category
    return finish(
        scalar * result + 0.0, "CDL_RISINGSUN", "candle", open_.index, offset,
        kwargs
    )
