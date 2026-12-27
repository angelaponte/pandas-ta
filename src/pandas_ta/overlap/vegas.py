# -*- coding: utf-8 -*-
from numpy import nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_pos_default, v_series, v_talib
from pandas_ta.utils._result import finish
from .ema import ema



def vegas(
    close: Series, length: Int = None, fast1: Int = None, fast2: Int = None,
    slow1: Int = None, slow2: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Vegas Tunnel

    Two channels between exponential moving averages, and a short one as a
    filter. The trend is up if the filter and the price are above both.

    Sources:
        * [kand](https://github.com/rust-ta/kand)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Period of the filter. Default: ```12```
        fast1 (int): First period of the inner channel. Default: ```144```
        fast2 (int): Second period of the inner channel. Default: ```169```
        slow1 (int): First period of the outer channel. Default: ```576```
        slow2 (int): Second period of the outer channel. Default: ```676```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns. A channel is empty if there are fewer
            bars than its period)
    """
    # Validate
    lengths = [
        v_pos_default(length, 12),
        v_pos_default(fast1, 144), v_pos_default(fast2, 169),
        v_pos_default(slow1, 576), v_pos_default(slow2, 676)
    ]
    close = v_series(close, lengths[0])

    if close is None:
        return

    mode_tal = v_talib(talib)

    # Calculate
    data = {}
    for column, x in zip(["f", "a", "b", "c", "d"], lengths):
        average = ema(close, length=x, talib=mode_tal)
        data[f"VEGAS{column}_{x}"] = nan if average is None else average

    # Offset, Fill, Name and Category
    _props = "_".join(str(x) for x in lengths)
    return finish(
        data, f"VEGAS_{_props}", "overlap", close.index, offset, kwargs
    )
