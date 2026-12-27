# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.statistics import stdev
from pandas_ta.utils import v_mamode, v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from .atr import atr



def sfx(
    high: Series, low: Series, close: Series, length: Int = None,
    std_length: Int = None, signal: Int = None, mamode: str = None,
    talib: bool = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """SFX TOR

    Compares the average true range with the standard deviation of the price,
    and with the average of the latter. The market is trending if the standard
    deviation is larger than the average true range.

    Sources:
        * [talipp](https://github.com/nardew/talipp)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): Period of the ATR. Default: ```12```
        std_length (int): Period of the standard deviation. Default: ```12```
        signal (int): Period of its average. Default: ```3```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    length = v_pos_default(length, 12)
    std_length = v_pos_default(std_length, 12)
    signal = v_pos_default(signal, 3)
    _length = max(length + 1, std_length + signal - 1)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mamode = v_mamode(mamode, "sma")
    mode_tal = v_talib(talib)

    # Calculate
    atr_ = atr(high, low, close, length=length, talib=mode_tal)
    std = stdev(close, length=std_length, ddof=0, talib=mode_tal)
    if atr_ is None or std is None:
        return  # Not enough data
    average = ma(mamode, std, length=signal)
    if average is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    _props = f"_{length}_{std_length}_{signal}"
    data = {
        f"SFXa{_props}": atr_, f"SFXd{_props}": std, f"SFXs{_props}": average
    }
    return finish(
        data, f"SFX{_props}", "volatility", close.index, offset, kwargs
    )
