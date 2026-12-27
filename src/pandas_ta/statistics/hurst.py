# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from math import exp, lgamma, log, pi, sqrt

from numba import njit
from numpy import array, full, nan
from numpy import log as np_log
from pandas import DataFrame, Series
from pandas_ta._typing import Array, DictLike, Int
from pandas_ta.utils import v_lowerbound, v_series
from pandas_ta.utils._result import finish



def expected_range(n: Int) -> float:
    """Expected rescaled range of ```n``` independent values, by Anis and
    Lloyd"""
    if n <= 340:
        factor = exp(lgamma((n - 1) / 2) - lgamma(n / 2)) / sqrt(pi)
    else:  # Almost the same
        factor = sqrt(2 / (pi * (n - 1)))
    return factor * sum(sqrt((n - i) / i) for i in range(1, n))


def chunk_sizes(length: Int) -> Array:
    """The window is divided into 1, 2, 4, ... 32 parts of at least 8 bars"""
    return array([length // 2 ** i for i in range(6) if length // 2 ** i >= 8])


@njit(cache=True, error_model="numpy")
def nb_rolling_range(x, n, sizes):
    """Average rescaled range of the parts of each window, a column for each
    size"""
    m = x.size
    result = full((m, sizes.size), nan)
    for end in range(n - 1, m):
        for column in range(sizes.size):
            size = sizes[column]
            total, count = 0.0, 2 ** column
            start = end + 1 - size * count
            for part in range(count):
                mean = 0.0
                for i in range(start, start + size):
                    mean += x[i]
                mean /= size
                s = squares = 0.0
                highest, lowest = -1e308, 1e308
                for i in range(start, start + size):
                    d = x[i] - mean
                    s += d
                    squares += d * d
                    highest, lowest = max(highest, s), min(lowest, s)
                deviation = (squares / size) ** 0.5
                if deviation > 0:
                    total += (highest - lowest) / deviation
                else:  # Also if a value is missing
                    total = nan
                start += size
            result[end, column] = total / count
    return result


def slope(x: Array, y: Array) -> Array:
    """Slope of the regression line of each row of ```y```"""
    d = x - x.mean()
    return y @ d / (d @ d)


def hurst(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Hurst Exponent

    Measures the memory of the returns with their rescaled range. A trend tends
    to continue if it is above ```0.5```, and to reverse if it is below. It is
    about ```0.5``` for a random walk.

    Sources:
        * [wikipedia](https://en.wikipedia.org/wiki/Hurst_exponent)
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Hurst/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns, ```16``` or more. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns: the exponent, and the exponent with the
            correction of Anis and Lloyd. The first one is too large with a
            short period.
    """
    # Validate
    length = v_lowerbound(length, 16, 100, strict=False)
    close = v_series(close, length + 1)

    if close is None:
        return

    # Calculate
    ratio = close / close.shift(1)
    returns = np_log(ratio.where(ratio > 0)).to_numpy()
    sizes = chunk_sizes(length)
    ranges = nb_rolling_range(returns, length, sizes)
    ranges[:length] = nan  # The first bar has no return
    correction = array([sqrt(pi * x / 2) - expected_range(x) for x in sizes])
    x = array([log(x) for x in sizes])

    # Offset, Fill, Name and Category
    data = {
        f"HURST_{length}": slope(x, np_log(ranges)),
        f"HURSTc_{length}": slope(x, np_log(ranges + correction))
    }
    return finish(
        data, f"HURST_{length}", "statistics", close.index, offset, kwargs
    )
