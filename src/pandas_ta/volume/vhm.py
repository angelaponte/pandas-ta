# -*- coding: utf-8 -*-
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.statistics import stdev
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._result import finish


def vhm(
    volume: Series,
    length: Int = None,
    std_length: Int = None,
    mamode: str = None,
    offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Volume Heatmap

    This indicator attempts to quantify volume trend strength of
    specified length.

    Sources:
        * The idea of the levels is from the TradingView author xdecow

    Parameters:
        volume (pd.Series): ```volume``` Series
        length (int): The period. Default: ```610```
        std_length (int): Period of the standard deviation.
            Default: ```length```
        mamode (str): Mean MA. See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note: Signals
        - Extremely Cold: ```vhm <= -0.5```
        -           Cold: ```-0.5 < vhm <= 1.0```
        -         Medium: ```1.0 < vhm <= 2.5```
        -            Hot: ```2.5 < vhm <= 4.0```
        -  Extremely Hot: ```vhm >= 4```
    """
    length = v_pos_default(length, 610)
    std_length = v_pos_default(std_length, length)
    mamode = v_mamode(mamode, "sma")
    volume = v_series(volume, max(length, std_length))
    if volume is None:
        return None

    average = ma(mamode, volume, length=length)
    if average is None:
        return None

    deviation = stdev(volume, length=std_length, ddof=0)
    score = ((volume - average) / deviation).mask(deviation == 0, 0.0)

    name = f"VHM_{length}"
    if std_length != length:
        name = f"{name}_{std_length}"
    return finish(
        score, name, "volume", volume.index, v_offset(offset), kwargs
    )
