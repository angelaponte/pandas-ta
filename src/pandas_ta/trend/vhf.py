# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import (
    v_drift,
    v_offset,
    v_pos_default,
    v_series
)
from pandas_ta.utils._windows import rolling_sum



def vhf(
    close: Series, length: Int = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Vertical Horizontal Filter

    This indicator, by Adam White, attempts to identify trending and
    ranging markets.

    Sources:
        * [incrediblecharts](https://www.incrediblecharts.com/indicators/vertical_horizontal_filter.php)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```28```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 28)
    close = v_series(close, length)

    if close is None:
        return

    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    hcp = close.rolling(length).max()
    lcp = close.rolling(length).min()
    path = rolling_sum(close.diff(drift).abs(), length)
    vhf = (hcp - lcp) / path.where(path != 0)

    # Offset
    if offset != 0:
        vhf = vhf.shift(offset)

    # Fill
    if "fillna" in kwargs:
        vhf.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    vhf.name = f"VHF_{length}"
    vhf.category = "trend"

    return vhf
