# -*- coding: utf-8 -*-
from numpy import exp, full, isnan, log2, maximum, minimum, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._inputs import skip_missing



@njit(cache=True)
def nb_frama(x, alpha):
    m = x.size
    result = full(m, nan)

    # Starts with the price before the first alpha
    first = 1
    while first < m and isnan(alpha[first]):
        first += 1
    if first >= m:
        return result
    previous = x[first]

    for i in range(first + 1, m):
        previous = alpha[i] * x[i] + (1 - alpha[i]) * previous
        result[i] = previous
    return result


@skip_missing
def frama(
    high: Series, low: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Fractal Adaptive Moving Average

    John Ehlers's average adapts to the fractal dimension of the price. It
    follows large moves closely and it is almost flat when the price is not
    going anywhere.

    Sources:
        * [mesasoftware](https://www.mesasoftware.com/papers/FRAMA.pdf)
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        length (int): The period, an even number. Default: ```16```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 16)
    length += length % 2  # Must be even
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    offset = v_offset(offset)

    # Calculate
    half = length // 2
    hh, ll = high.rolling(half).max(), low.rolling(half).min()
    recent, earlier = hh - ll, (hh - ll).shift(half)
    total = maximum(hh, hh.shift(half)) - minimum(ll, ll.shift(half))

    # One less than the fractal dimension: 0 is a line and 1 is a plane
    ratio = (recent + earlier) / total.where(total > 0)
    trend = (recent <= 0) | (earlier <= 0) | ~(ratio > 1)
    alpha = exp(-4.6 * log2(ratio.mask(trend, 1.0)))
    alpha = alpha.where(hh.shift(half).notna())

    price = 0.5 * (high + low)
    result = nb_frama(price.to_numpy(), alpha.to_numpy())
    frama = Series(result, index=high.index)

    # Offset
    if offset != 0:
        frama = frama.shift(offset)

    # Fill
    if "fillna" in kwargs:
        frama.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    frama.name = f"FRAMA_{length}"
    frama.category = "overlap"

    return frama
