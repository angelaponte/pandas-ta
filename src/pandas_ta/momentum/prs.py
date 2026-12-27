# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default, v_series
from pandas_ta.utils._result import finish



def prs(
    close: Series, benchmark: Series, length: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Price Relative Strength

    The price relative to the one of a benchmark, and how much more it changed,
    in percent, during a period. It is not related to the RSI.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/Prs/)

    Parameters:
        close (pd.Series): ```close``` Series
        benchmark (pd.Series): ```close``` Series of a benchmark
        length (int): Period of the change. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    length = v_pos_default(length, 20)
    close = v_series(close, length + 1)
    benchmark = v_series(benchmark, length + 1)

    if close is None or benchmark is None:
        return

    # Calculate
    prs = close / benchmark.where(benchmark != 0)
    change = 100 * (
        close / close.shift(length) - benchmark / benchmark.shift(length)
    )

    # Offset, Fill, Name and Category
    data = {"PRS": prs, f"PRSp_{length}": change}
    return finish(data, f"PRS_{length}", "momentum", close.index, offset, kwargs)
