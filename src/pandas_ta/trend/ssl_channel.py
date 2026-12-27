# -*- coding: utf-8 -*-
from numpy import nan, where
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_pos_default, v_series
from pandas_ta.utils._result import finish



def ssl_channel(
    high: Series, low: Series, close: Series, length: Int = None,
    mamode: str = None, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """SSL Channel

    The moving averages of the high and of the low. They change places when the
    price closes above the first one or below the second one, so that the "up"
    line is above the "down" line during an uptrend.

    Sources:
        * Erwin Beckers, "SSL channel"
        * [stockstats](https://github.com/jealous/stockstats)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns: up, down and direction, which is ```1``` or
            ```-1```. They start with the first close outside of the channel.
    """
    # Validate
    length = v_pos_default(length, 10)
    high = v_series(high, length)
    low = v_series(low, length)
    close = v_series(close, length)

    if high is None or low is None or close is None:
        return

    mamode = v_mamode(mamode, "sma")

    # Calculate
    high_ma = ma(mamode, high, length=length)
    low_ma = ma(mamode, low, length=length)
    if high_ma is None or low_ma is None:
        return  # Not enough data

    direction = Series(
        where(close > high_ma, 1.0, where(close < low_ma, -1.0, nan)),
        index=close.index
    ).ffill()

    # Offset, Fill, Name and Category
    data = {
        f"SSLu_{length}": high_ma.where(direction > 0, low_ma.where(direction < 0)),
        f"SSLd_{length}": low_ma.where(direction > 0, high_ma.where(direction < 0)),
        f"SSLt_{length}": direction
    }
    return finish(data, f"SSL_{length}", "trend", close.index, offset, kwargs)
