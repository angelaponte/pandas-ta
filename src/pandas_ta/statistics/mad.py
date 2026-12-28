# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._windows import finite, nb_rolling_mad


def mad(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Mean Absolute Deviation

    Calculates a rolling Mean Absolute Deviation (MAD.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
        offset (int): Post shift. Default: ```0```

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

    offset = v_offset(offset)

    # Calculate
    if not 0 <= min_periods <= length:
        raise ValueError(f"min_periods must be between 0 and {length}")
    mad = nb_rolling_mad(finite(close.to_numpy()), length, min_periods)
    mad = Series(mad, index=close.index)

    # Offset
    if offset != 0:
        mad = mad.shift(offset)

    # Fill
    if "fillna" in kwargs:
        mad.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    mad.name = f"MAD_{length}"
    mad.category = "statistics"

    return mad
