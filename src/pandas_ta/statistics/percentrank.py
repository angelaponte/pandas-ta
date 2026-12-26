# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series



def percentrank(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Percent Rank

    The percentage of the previous values that are less than the current one.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```100```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 100)
    close = v_series(close, length + 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    rank = close.rolling(length + 1).rank(method="min")
    percentrank = 100 * (rank - 1) / length

    # Offset
    if offset != 0:
        percentrank = percentrank.shift(offset)

    # Fill
    if "fillna" in kwargs:
        percentrank.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    percentrank.name = f"PERCENTRANK_{length}"
    percentrank.category = "statistics"

    return percentrank
