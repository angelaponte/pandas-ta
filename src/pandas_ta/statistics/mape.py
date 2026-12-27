# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numba import njit
from numpy import full, nan
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_mean



@njit(cache=True, error_model="numpy")
def nb_rolling_mape(x, average, n):
    result = full(x.size, nan)
    for i in range(n - 1, x.size):
        total = 0.0
        for j in range(i - n + 1, i + 1):
            total += abs((x[j] - average[i]) / x[j]) if x[j] != 0 else nan
        result[i] = total / n
    return result


def mape(
    close: Series, length: Int = None, scalar: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Mean Absolute Percentage Error

    The average distance, in percent, of the prices of each window from their
    simple moving average.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Sma/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        scalar (float): Scalar. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 30)
    close = v_series(close, length)

    if close is None:
        return

    scalar = v_pos_default(scalar, 100)

    # Calculate
    x = close.to_numpy()
    result = scalar * nb_rolling_mape(x, nb_rolling_mean(x, length, False), length)

    # Offset, Fill, Name and Category
    return finish(
        result, f"MAPE_{length}", "statistics", close.index, offset, kwargs
    )
