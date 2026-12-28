# -*- coding: utf-8 -*-
from numpy import minimum, sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import divide, shift, sma, v_arrays
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_sum



def sortino(
    close: Series, length: Int = None, mar: IntFloat = None,
    annualization: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Sortino Ratio

    For each window, the average return above the minimum
    acceptable return, divided by the deviation of the returns below it, for
    one year.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/sortino)

    See Also:
        ```ta.sortino_ratio()``` for a whole Series

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        mar (float): Minimum acceptable return per bar. Default: ```0```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is empty where the deviation is zero
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    data = v_arrays(length + 1, close)
    if data is None:
        return

    mar = v_scalar(mar, 0)
    annualization = v_pos_default(annualization, 252)

    # Calculate
    c = data[0]
    returns = divide(c, shift(c)) - 1 - mar
    losses = nb_rolling_sum(minimum(returns, 0) ** 2, length)
    ratio = divide(sma(returns, length), sqrt(losses / length))
    ratio *= sqrt(annualization)

    # Offset, Fill, Name and Category
    return finish(
        ratio, f"SORTINO_{length}", "performance",
        close.index, offset, kwargs
    )
