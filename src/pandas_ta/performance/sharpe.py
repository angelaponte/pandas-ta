# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_lowerbound, v_pos_default, v_scalar
from pandas_ta.utils._arrays import deviation, divide, shift, sma, v_arrays
from pandas_ta.utils._result import finish



def sharpe(
    close: Series, length: Int = None, rf: IntFloat = None,
    annualization: IntFloat = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Rolling Sharpe Ratio

    For each window, the average return above the risk-free
    rate, divided by its standard deviation, for one year.

    Sources:
        * [TA Lib](https://ta-lib.org/functions/sharpe)

    See Also:
        ```ta.sharpe_ratio()``` for a whole Series

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Number of returns. Default: ```20```
        rf (float): Risk-free return per bar. Default: ```0```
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

    rf = v_scalar(rf, 0)
    annualization = v_pos_default(annualization, 252)

    # Calculate
    c = data[0]
    returns = divide(c, shift(c)) - 1 - rf
    ratio = divide(sma(returns, length), deviation(returns, length, 1))
    ratio *= sqrt(annualization)

    # Offset, Fill, Name and Category
    return finish(
        ratio, f"SHARPE_{length}", "performance",
        close.index, offset, kwargs
    )
