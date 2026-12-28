# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound
from pandas_ta.utils._arrays import divide, shift, v_arrays
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_products



def beta(
    close: Series, benchmark: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Beta

    How much an asset moves when a benchmark moves by one percent: the
    covariance of their returns divided by the variance of the benchmark's.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` Series of a benchmark
        length (int): The period. Default: ```30```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is zero if the benchmark does not move
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    data = v_arrays(length + 1, close, benchmark)
    if data is None:
        return

    # Calculate
    returns, market = [divide(x, shift(x)) - 1 for x in data]
    covariance = nb_rolling_products(returns, market, length)
    variance = nb_rolling_products(market, market, length)

    # Offset, Fill, Name and Category
    return finish(
        divide(covariance, variance, 0), f"BETA_{length}", "statistics",
        close.index, offset, kwargs
    )
