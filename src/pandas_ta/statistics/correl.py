# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series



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
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    close = v_series(close, length)
    benchmark = v_series(benchmark, length)

    if close is None or benchmark is None:
        return

    offset = v_offset(offset)

    # Calculate
    correl = close.rolling(length).corr(benchmark)
    flat = (close.rolling(length).std() == 0) \
        | (benchmark.rolling(length).std() == 0)
    correl = correl.mask(flat, 0.0)

    # Offset
    if offset != 0:
        correl = correl.shift(offset)

    # Fill
    if "fillna" in kwargs:
        correl.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    correl.name = f"CORREL_{length}"
    correl.category = "statistics"

    return correl
