# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import nb_ema
from pandas_ta.utils._windows import finite



def rma(
    close: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """wildeR's Moving Average

    This indicator, by Wilder, is simply an EMA where _alpha_ is
    the recipical of its _length_. Like Wilder's and the one of TA Lib, it
    starts with the average of the first ```length``` values.

    Sources:
        * [incrediblecharts](https://www.incrediblecharts.com/indicators/wilder_moving_average.php)
        * [thinkorswim](https://tlc.thinkorswim.com/center/reference/Tech-Indicators/studies-library/V-Z/WildersSmoothing)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        presma (bool): If ```False```, it starts with the first value, which
            has a large weight for a long time. Default: ```True```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    close = v_series(close, length)

    if close is None:
        return

    presma = v_bool(kwargs.get("presma"), True)
    offset = v_offset(offset)

    # Calculate
    rma = nb_ema(
        finite(close.to_numpy()), int(length) if presma else 1, 1 / length
    )
    rma = Series(rma, index=close.index)

    # Offset
    if offset != 0:
        rma = rma.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rma.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rma.name = f"RMA_{length}"
    rma.category = "overlap"

    return rma
