# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.momentum.si import si
from pandas_ta.utils import v_offset, v_pos_default, v_series



def asi(
    open_: Series, high: Series, low: Series, close: Series,
    limit: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Accumulative Swing Index

    The running total of Welles Wilder's Swing Index, ```si```. It shows the
    real trend of the market, and its breakouts confirm those of the price.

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
    asi = si(open_, high, low, close, limit=limit).cumsum()

    # Offset
    if offset != 0:
        asi = asi.shift(offset)

    # Fill
    if "fillna" in kwargs:
        asi.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    asi.name = "ASI" if limit == 3 else f"ASI_{limit}"
    asi.category = "momentum"

    return asi
