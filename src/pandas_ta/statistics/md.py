# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.statistics.mad import mad
from pandas_ta.utils import v_offset, v_pos_default, v_series



def md(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Mean Deviation

    The Tulip Indicators name of ```mad```, the mean absolute deviation.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```30```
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

    offset = v_offset(offset)

    # Calculate
    md = mad(close, length=length)

    # Offset
    if offset != 0:
        md = md.shift(offset)

    # Fill
    if "fillna" in kwargs:
        md.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    md.name = f"MD_{length}"
    md.category = "statistics"

    return md
