# -*- coding: utf-8 -*-
"""The length of the dominant cycle."""
from numba import njit
from numpy import empty, full, isnan, nan
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound
from pandas_ta.utils._arrays import v_arrays
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_dot

__all__ = ["hurst_cycle"]


def hurst_cycle(
    close: Series, length: Int = None, fast: Int = None, slow: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hurst Cycle Length

    The length of the cycle in the prices: the lag with the highest peak of
    the autocorrelation, after the straight trend of the window is removed.
    The strength is the autocorrelation at this lag.

    Sources:
        * J. M. Hurst, "The Profit Magic of Stock Transaction Timing", 1970

    See Also:
        ```acp```, ```ht_dcperiod```

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period, at least 20. Default: ```100```
        fast (int): The shortest cycle, at least 2. Default: ```6```
        slow (int): The longest cycle, at most half of the length.
            Default: ```48```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: length of the cycle in bars (missing if
            there is none), its strength (0 if there is none)
    """
    # Validate
    length = int(v_lowerbound(length, 20, 100, strict=False))
    half = length // 2
    _low, _high = min(6, half), min(48, half)
    fast = int(v_lowerbound(fast, 2, _low, strict=False))
    slow = int(v_lowerbound(slow, 2, _high, strict=False))
    if not fast < slow <= half:
        fast, slow = _low, _high
    arrays = v_arrays(length, close)
    if arrays is None:
        return

    # Calculate
    cycle, strength = nb_hurst_cycle(arrays[0], length, fast, slow)

    # Offset, Fill, Name and Category
    data = {f"HCYCLE_{length}": cycle, f"HCYCLEs_{length}": strength}
    return finish(
        data, f"HCYCLE_{length}", "cycle", close.index, offset, kwargs
    )


@njit(cache=True)
def nb_hurst_cycle(close, n, low, high):
    size = close.size
    cycle, strength = full(size, nan), full(size, nan)
    rest = empty(n)
    # The correlations of the lags from low - 1 to high + 1
    r = empty(high - low + 3)
    middle = (n - 1) / 2
    spread = n * (n * n - 1.0) / 12
    valid = 0

    for t in range(size):
        valid = 0 if isnan(close[t]) else valid + 1
        if valid < n:
            continue

        begin = t - n + 1
        mean = squares = 0.0
        for j in range(n):
            x = close[begin + j]
            mean += x
            squares += x * x
        mean /= n
        slope = 0.0
        for j in range(n):
            slope += (j - middle) * (close[begin + j] - mean)
        slope /= spread
        energy = 0.0
        for j in range(n):
            rest[j] = close[begin + j] - mean - slope * (j - middle)
            energy += rest[j] * rest[j]
        if energy <= 1e-18 * squares:
            continue

        # Not divided by the number of products: multiples of the cycle would
        # fit as well as the cycle
        for i in range(r.size):
            k = low - 1 + i
            r[i] = nb_dot(rest[k:], rest[:n - k]) / energy

        best = 0.0
        for i in range(1, r.size - 1):
            if r[i] > best and r[i] >= r[i - 1] and r[i] >= r[i + 1]:
                best = r[i]
                cycle[t] = low - 1 + i
        strength[t] = best

    return cycle, strength
