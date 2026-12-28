# -*- coding: utf-8 -*-
from numpy import log10, maximum, minimum
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series
from pandas_ta.utils._windows import rolling_sum



def choptr(
    high: Series, low: Series, close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Choppiness Index with True Range

    The ```chop``` with the true high and low, which include the gaps between
    bars. High values are a sideways market and low values a trend.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 14)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    prev_close = close.shift(1)
    known = high.notna() & low.notna() & prev_close.notna()
    true_high = maximum(high, prev_close).where(known)
    true_low = minimum(low, prev_close).where(known)

    total = rolling_sum(true_high - true_low, length)
    hl_range = true_high.rolling(length).max() - true_low.rolling(length).min()
    ratio = (total / hl_range.where(hl_range > 0)).mask(hl_range <= 0, length)
    choptr = 100 * log10(ratio) / log10(length)

    # Offset
    if offset != 0:
        choptr = choptr.shift(offset)

    # Fill
    if "fillna" in kwargs:
        choptr.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    choptr.name = f"CHOPTR_{length}"
    choptr.category = "trend"

    return choptr
