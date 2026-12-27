# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series
from pandas_ta.utils._result import finish



def bbi(
    close: Series, length1: Int = None, length2: Int = None,
    length3: Int = None, length4: Int = None, mamode: str = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Bull and Bear Index

    The average of four moving averages with different periods. Prices above it
    are bullish and prices below it are bearish.

    Sources:
        * [polars_ta](https://github.com/wukan1986/polars_ta)

    Parameters:
        close (pd.Series): ```close``` Series
        length1 (int): The first period. Default: ```3```
        length2 (int): The second period. Default: ```6```
        length3 (int): The third period. Default: ```12```
        length4 (int): The fourth period. Default: ```24```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    lengths = [
        v_pos_default(length1, 3), v_pos_default(length2, 6),
        v_pos_default(length3, 12), v_pos_default(length4, 24)
    ]
    close = v_series(close, max(lengths))

    if close is None:
        return

    mamode = v_mamode(mamode, "sma")

    # Calculate
    averages = [ma(mamode, close, length=x) for x in lengths]
    if any(x is None for x in averages):
        return  # Not enough data
    bbi = sum(averages) / 4

    # Offset, Fill, Name and Category
    _props = "_".join(str(x) for x in lengths)
    return finish(bbi, f"BBI_{_props}", "overlap", close.index, offset, kwargs)
