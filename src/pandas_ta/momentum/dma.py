# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series
from pandas_ta.utils._result import finish



def dma(
    close: Series, fast: Int = None, slow: Int = None, signal: Int = None,
    mamode: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Difference of Moving Averages

    The difference of a fast and a slow moving average, and its average as a
    signal line. Unlike ```macd```, it uses simple moving averages.

    Sources:
        * [stockstats](https://github.com/jealous/stockstats)

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): The short period. Default: ```10```
        slow (int): The long period. Default: ```50```
        signal (int): Period of the signal line. Default: ```10```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns
    """
    # Validate
    fast = v_pos_default(fast, 10)
    slow = v_pos_default(slow, 50)
    signal = v_pos_default(signal, 10)
    if slow < fast:
        fast, slow = slow, fast
    close = v_series(close, slow + signal - 1)

    if close is None:
        return

    mamode = v_mamode(mamode, "sma")

    # Calculate
    fast_ma = ma(mamode, close, length=fast)
    slow_ma = ma(mamode, close, length=slow)
    if fast_ma is None or slow_ma is None:
        return  # Not enough data
    dma = fast_ma - slow_ma
    average = ma(mamode, dma, length=signal)
    if average is None:
        return  # Not enough data

    # Offset, Fill, Name and Category
    _props = f"_{fast}_{slow}_{signal}"
    data = {f"DMA{_props}": dma, f"DMAs{_props}": average}
    return finish(data, f"DMA{_props}", "momentum", close.index, offset, kwargs)
