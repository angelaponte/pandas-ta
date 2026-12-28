# -*- coding: utf-8 -*-
from numpy import nan, sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.utils._arrays import divide
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_moments



def skew(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Skew

    Calculates a rolling Skew.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        min_periods (int): Number of values that a result needs.
            Default: ```length```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is zero if all values are equal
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

    # Calculate
    count, _, m2, m3, _ = rolling_moments(close, length, min_periods)
    count[count < 3] = nan
    skew = sqrt(count * (count - 1)) / (count - 2) \
        * divide(sqrt(count) * m3, m2 ** 1.5, 0)

    # Offset, Fill, Name and Category
    return finish(
        skew, f"SKEW_{length}", "statistics", close.index, offset, kwargs
    )
