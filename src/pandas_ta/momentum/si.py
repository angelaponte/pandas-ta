# -*- coding: utf-8 -*-
from numpy import maximum
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series



def si(
    open_: Series, high: Series, low: Series, close: Series,
    limit: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Swing Index

    Welles Wilder's index of the strength of a price move compares the current
    _ohlc_ prices with the previous ones, relative to the true range and to the
    largest price change allowed.

    Sources:
        * J. Welles Wilder's "New Concepts in Technical Trading Systems" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        limit (float): The largest price change of a day. Default:
            ```3.0```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    limit = v_pos_default(limit, 3.0)
    open_ = v_series(open_, 2)
    high = v_series(high, 2)
    low = v_series(low, 2)
    close = v_series(close, 2)

    if open_ is None or high is None or low is None or close is None:
        return

    offset = v_offset(offset)

    # Calculate
    prev_close, prev_open = close.shift(1), open_.shift(1)
    prev_body = prev_close - prev_open
    to_high = (high - prev_close).abs()
    to_low = (low - prev_close).abs()
    hl_range = high - low

    # The true range, weighted by which of the ranges is the largest
    largest = maximum(maximum(to_high - 0.5 * to_low, to_low - 0.5 * to_high), hl_range)
    r = largest + 0.25 * prev_body.abs()
    move = close - prev_close + 0.5 * (close - open_) + 0.25 * prev_body
    k = maximum(to_high, to_low) / limit

    si = (50 * k * move / r.where(r != 0)).mask(r == 0, 0.0)

    # Offset
    if offset != 0:
        si = si.shift(offset)

    # Fill
    if "fillna" in kwargs:
        si.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    si.name = "SI" if limit == 3 else f"SI_{limit}"
    si.category = "momentum"

    return si
