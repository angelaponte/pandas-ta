# -*- coding: utf-8 -*-
# Adapted from Stock Indicators for .NET (Apache License 2.0), rewritten in Python
# with changes. See THIRD_PARTY_LICENSES.
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from .atr import atr



def starc(
    high: Series, low: Series, close: Series, length: Int = None,
    atr_length: Int = None, multiplier: IntFloat = None, mamode: str = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Stoller Average Range Channel Bands

    These bands, by Manning Stoller, are at a multiple of the average true
    range above and below a short moving average.

    Sources:
        * [Stock Indicators](https://dotnet.stockindicators.dev/indicators/StarcBands/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the moving average. Default: ```5```
        atr_length (int): Period of the ATR. Default: ```10```
        multiplier (float): Multiple of the ATR. Default: ```2```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    length = v_pos_default(length, 5)
    atr_length = v_pos_default(atr_length, 10)
    _length = max(length, atr_length + 1)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    multiplier = float(v_pos_default(multiplier, 2))
    mamode = v_mamode(mamode, "sma")
    mode_tal = v_talib(talib)

    # Calculate
    average = ma(mamode, close, length=length)
    atr_ = atr(high, low, close, length=atr_length, talib=mode_tal)
    if average is None or atr_ is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    _props = f"_{length}_{atr_length}_{multiplier}"
    data = {
        f"STARCl{_props}": average - multiplier * atr_,
        f"STARCm{_props}": average,
        f"STARCu{_props}": average + multiplier * atr_,
    }
    return finish(
        data, f"STARC{_props}", "volatility", close.index, offset, kwargs
    )
