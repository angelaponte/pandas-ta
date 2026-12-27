# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numpy import arange, full, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import linreg
from pandas_ta.statistics import stdev
from pandas_ta.utils import v_bool, v_lowerbound, v_pos_default, v_series
from pandas_ta.utils._result import finish



def sdc(
    close: Series, length: Int = None, std: IntFloat = None,
    lookahead: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Standard Deviation Channels

    The linear regression of the last bars, and a channel at a multiple of
    their standard deviation above and below it.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/StdDevChannels/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        std (float): Multiple of the standard deviation. Default: ```2```
        lookahead (bool): Split the bars into groups of ```length``` bars,
            that end with the last one, and return the straight channel of
            each group. Default: ```False```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns

    Danger: Possible Data Leak
        By default each bar has the end of the channel of the last bars. With
        ```lookahead=True``` it uses later bars. That is only for charts. Do
        not use it in a backtest.
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    close = v_series(close, length)

    if close is None:
        return

    std = float(v_pos_default(std, 2))
    lookahead = v_bool(lookahead, False)

    # Calculate
    center = linreg(close, length=length)
    width = std * stdev(close, length=length, ddof=0)

    if lookahead:
        slope = linreg(close, length=length, slope=True).to_numpy()
        end, ends = center.to_numpy(), width.to_numpy()
        center, width = full(close.size, nan), full(close.size, nan)
        for last in range(close.size - 1, length - 2, -length):
            bars = slice(last - length + 1, last + 1)
            center[bars] = end[last] + slope[last] * arange(1 - length, 1)
            width[bars] = ends[last]

    # Offset, Fill, Name and Category
    _props = f"_{length}_{std}"
    data = {
        f"SDCl{_props}": center - width,
        f"SDCm{_props}": center,
        f"SDCu{_props}": center + width
    }
    return finish(
        data, f"SDC{_props}", "volatility", close.index, offset, kwargs
    )
