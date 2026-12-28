# -*- coding: utf-8 -*-
from numpy import clip, sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound
from pandas_ta.utils._arrays import divide, v_arrays
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import nb_rolling_products



def correl(
    close: Series, benchmark: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Correlation Coefficient

    Pearson's correlation of two Series, from ```-1``` to ```1```.

    Sources:
        * [TA Lib](https://ta-lib.org)

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): The other Series, for example a benchmark
        length (int): The period. Default: ```30```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column. It is zero if one of the Series does not change
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    data = v_arrays(length, close, benchmark)
    if data is None:
        return

    # Calculate
    x, y = data
    covariance = nb_rolling_products(x, y, length)
    scale = sqrt(nb_rolling_products(x, x, length)) \
        * sqrt(nb_rolling_products(y, y, length))
    correl = clip(divide(covariance, scale, 0), -1, 1)

    # Offset, Fill, Name and Category
    return finish(
        correl, f"CORREL_{length}", "statistics", close.index, offset, kwargs
    )
