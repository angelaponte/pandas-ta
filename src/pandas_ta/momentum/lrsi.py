# -*- coding: utf-8 -*-
from numpy import full, isnan, nan
from numba import njit
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_scalar, v_series
from pandas_ta.utils._inputs import skip_missing



@njit(cache=True)
def nb_lrsi(x, gamma):
    m = x.size
    result = full(m, nan)

    # The first value fills the filter
    first = 0
    while first < m and isnan(x[first]):
        first += 1
    if first >= m:
        return result

    l0 = l1 = l2 = l3 = x[first]
    value = 0.5
    for i in range(first + 1, m):
        p0, p1, p2 = l0, l1, l2
        l0 = (1 - gamma) * x[i] + gamma * l0
        l1 = p0 - gamma * l0 + gamma * l1
        l2 = p1 - gamma * l1 + gamma * l2
        l3 = p2 - gamma * l2 + gamma * l3

        up = down = 0.0
        for change in (l0 - l1, l1 - l2, l2 - l3):
            if change > 0:
                up += change
            else:
                down -= change

        # It does not change where only the rounding of the price is left
        if up + down > 1e-12 * abs(x[i]):
            value = up / (up + down)
        result[i] = value

    return result


@skip_missing
def lrsi(
    close: Series,
    gamma: IntFloat = None, scalar: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Laguerre RSI

    John Ehlers's version of the ```rsi``` uses the four elements of a Laguerre
    filter instead of prices. It needs few bars and it has few false signals.

    Sources:
        * John F Ehlers's "Cybernetic Analysis for Stocks and Futures" Book

    Parameters:
        close (pd.Series): ```close``` Series
        gamma (float): Damping factor, between ```0``` and ```1```. A
            larger value smooths more. Default: ```0.5```
        scalar (float): How much to magnify. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    gamma = v_pos_default(gamma, 0.5)
    if gamma >= 1:
        gamma = 0.5
    close = v_series(close, 2)

    if close is None:
        return

    scalar = v_scalar(scalar, 100)
    offset = v_offset(offset)

    # Calculate
    np_close = close.to_numpy()
    lrsi = Series(scalar * nb_lrsi(np_close, gamma), index=close.index)

    # Offset
    if offset != 0:
        lrsi = lrsi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        lrsi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    lrsi.name = f"LRSI_{gamma}"
    lrsi.category = "momentum"

    return lrsi
