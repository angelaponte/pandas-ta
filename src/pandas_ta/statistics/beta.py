# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_lowerbound, v_offset, v_series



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
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 30)
    _length = length + 1
    close = v_series(close, _length)
    benchmark = v_series(benchmark, _length)

    if close is None or benchmark is None:
        return

    offset = v_offset(offset)

    # Calculate
    returns = close / close.shift(1) - 1
    benchmark_returns = benchmark / benchmark.shift(1) - 1
    covariance = returns.rolling(length).cov(benchmark_returns)
    variance = benchmark_returns.rolling(length).var()
    beta = (covariance / variance.where(variance != 0)).mask(variance == 0, 0.0)

    # Offset
    if offset != 0:
        beta = beta.shift(offset)

    # Fill
    if "fillna" in kwargs:
        beta.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    beta.name = f"BETA_{length}"
    beta.category = "statistics"

    return beta
