# -*- coding: utf-8 -*-
from numpy import cos, exp, nan, sqrt, zeros_like
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_weight
from pandas_ta.utils._inputs import skip_missing



# Ehlers's Trendflex
# http://traders.com/Documentation/FEEDbk_docs/2020/02/TradersTips.html
@njit(cache=True)
def nb_trendflex(x, n, k, alpha, pi, sqrt2):
    m, ratio = x.size, 2 * sqrt2 / k
    a = exp(-pi * ratio)
    b = 2 * a * cos(pi * ratio)  # Ehlers's 180 is in degrees
    c = a * a - b + 1

    # The filter starts at the price
    _f = x.copy()
    result = zeros_like(x)
    # Weighted average of the squares since the start. Its weights only have a
    # sum of 1 after many bars, so it is divided by the sum.
    square = weights = 0.0

    for i in range(2, m):
        _f[i] = 0.5 * c * (x[i] + x[i - 1]) + b * _f[i - 1] - a * a * _f[i - 2]

    for i in range(n, m):
        _sum = 0
        for j in range(1, n + 1):
            _sum += _f[i] - _f[i - j]
        _sum /= n

        square = alpha * _sum * _sum + (1 - alpha) * square
        weights = alpha + (1 - alpha) * weights
        if square != 0.0:
            result[i] = _sum / sqrt(square / weights)

    return result


@skip_missing
def trendflex(
    close: Series, length: Int = None,
    smooth: Int = None, alpha: IntFloat = None,
    pi: IntFloat = None, sqrt2: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Trendflex

    This trend indicator, by John F. Ehlers, complements the "reflex"
    indicator.

    Sources:
        * [rengel8](https://github.com/rengel8) (2021-08-11) based on the
          implementation from "ProRealCode" (2021-08-11)
        * [prorealcode](https://www.prorealcode.com/prorealtime-indicators/reflex-and-trendflex-indicators-john-f-ehlers/)
        * [traders](http://traders.com/Documentation/FEEDbk_docs/2020/02/TradersTips.html)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        smooth (int): Super Smoother period. Default: ```20````
        alpha (float): Alpha weight. Default: ```0.04```
        pi (float): Ehlers's truncated value: ```3.14159```.
            Default: ```3.14159```
        sqrt2 (float): Ehlers's truncated value: ```1.414```.
            Default: ```1.414```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        John F. Ehlers introduced two indicators within the article
        "Reflex: A New Zero-Lag Indicator” in February 2020, TASC magazine.
        One of which is Reflex, a lag reduced cycle indicator. Both indicators
        (Reflex/Trendflex) are oscillators that complement each other with the
        focus for cycle and trend.
    """
    # Validate
    length = v_pos_default(length, 20)
    smooth = v_pos_default(smooth, 20)
    close = v_series(close, max(length, smooth) + 1)

    if close is None:
        return

    alpha = v_weight(alpha, 0.04)
    pi = v_pos_default(pi, 3.14159)
    sqrt2 = v_pos_default(sqrt2, 1.414)
    offset = v_offset(offset)

    # Calculate
    np_close = close.to_numpy()
    result = nb_trendflex(np_close, length, smooth, alpha, pi, sqrt2)
    result[:length] = nan
    result = Series(result, index=close.index)

    # Offset
    if offset != 0:
        result = result.shift(offset)

    # Fill
    if "fillna" in kwargs:
        result.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    result.name = f"TRENDFLEX_{length}_{smooth}_{alpha}"
    result.category = "trend"

    return result
