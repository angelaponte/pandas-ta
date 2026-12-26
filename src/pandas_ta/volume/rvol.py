# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def rvol(
    volume: Series,
    length: Int = None, talib: bool = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Relative Volume

    The volume divided by the average volume of the previous bars.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```20```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    volume = v_series(volume, length + 1)

    if volume is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    average = sma(volume.shift(1), length=length, talib=mode_tal)
    rvol = volume / average.where(average != 0)

    # Offset
    if offset != 0:
        rvol = rvol.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rvol.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rvol.name = f"RVOL_{length}"
    rvol.category = "volume"

    return rvol
