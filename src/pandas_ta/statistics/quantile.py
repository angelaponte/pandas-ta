# -*- coding: utf-8 -*-
from math import ceil

from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_choice, v_lowerbound, v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import quantile as rolling_quantile
from pandas_ta.utils._windows import finite



def quantile(
    close: Series, length: Int = None, q: IntFloat = None,
    offset: Int = None, *, method: str = None, **kwargs: DictLike
) -> Series:
    """Rolling Quantile

    Calculates a rolling Quantile.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        q (float): The quantile. Default: ```0.5```
        offset (int): Post shift. Default: ```0```
        method (str): ```"linear"``` interpolates between two values.
            ```"nearest_rank"``` always returns a value of the window, like
            PERCENTILE of TA Lib. Default: ```"linear"```

    Other Parameters:
        min_periods (int): Number of values that a result needs.
            Default: ```length```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 30)
    if "min_periods" in kwargs and kwargs["min_periods"] is not None:
        min_periods = int(kwargs["min_periods"])
    else:
        min_periods = length
    close = v_series(close, max(length, min_periods))

    if close is None:
        return

    q = float(v_lowerbound(q, 0, 0.5, strict=False))
    q = q if q <= 1 else 0.5
    method = v_choice(method, "linear", ("linear", "nearest_rank"))
    offset = v_offset(offset)

    # Calculate
    rolling = close.rolling(length, min_periods=min_periods)
    if method == "nearest_rank":
        rank = max(ceil(q * length - 1e-9), 1)
        quantile = rolling.quantile(
            (rank - 1) / max(length - 1, 1), interpolation="nearest"
        )
    elif min_periods == length and 0 <= q <= 1:
        x = rolling_quantile(finite(close.to_numpy()), length, q)
        quantile = Series(x, index=close.index)
    else:
        quantile = rolling.quantile(q)

    # Offset
    if offset != 0:
        quantile = quantile.shift(offset)

    # Fill
    if "fillna" in kwargs:
        quantile.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    quantile.name = f"QTL_{length}_{q}"
    if method == "nearest_rank":
        quantile.name = f"QTLn_{length}_{q}"
    quantile.category = "statistics"

    return quantile
