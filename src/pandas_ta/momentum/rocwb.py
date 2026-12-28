# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from numpy import sqrt
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.momentum.roc import roc
from pandas_ta.overlap import ema
from pandas_ta.utils import v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from pandas_ta.utils._windows import rolling_sum



def rocwb(
    close: Series, length: Int = None, ma_length: Int = None,
    std_length: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Rate of Change with Bands

    The rate of change, its moving average, and bands at one standard deviation
    from zero.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/RocWb/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the rate of change. Default: ```20```
        ma_length (int): Period of its moving average. Default: ```5```
        std_length (int): Period of the standard deviation. Default: ```5```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns
    """
    # Validate
    length = v_pos_default(length, 20)
    ma_length = v_pos_default(ma_length, 5)
    std_length = v_pos_default(std_length, 5)
    close = v_series(close, length + max(ma_length, std_length))

    if close is None:
        return

    # Calculate
    change = roc(close, length=length)
    average = ema(change, length=ma_length, talib=v_talib(talib))
    band = sqrt(rolling_sum(change * change, std_length) / std_length)

    # Offset, Fill, Name and Category
    _props = f"_{length}_{ma_length}_{std_length}"
    data = {
        f"ROCWB{_props}": change, f"ROCWBm{_props}": average,
        f"ROCWBl{_props}": -band, f"ROCWBu{_props}": band
    }
    return finish(
        data, f"ROCWB{_props}", "momentum", close.index, offset, kwargs
    )
