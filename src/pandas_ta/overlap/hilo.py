# -*- coding: utf-8 -*-
from numpy import arange, maximum, nan, where, zeros
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_lowerbound,
    v_mamode,
    v_offset,
    v_series
)
from pandas_ta.utils._result import finish


def hilo(
    high: Series, low: Series, close: Series,
    high_length: Int = None, low_length: Int = None,
    mamode: str = None, offset: Int = None, *, hold: bool = None,
    **kwargs: DictLike
) -> DataFrame:
    """Gann HiLo Activator

    This indicator, by Robert Krausz, uses two different Moving Averages to
    identify trends.

    Sources:
        * Robert Krausz, "The New Gann Swing Chartist", Stocks & Commodities
            V16:2, 1998
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=447&Name=Gann_HiLo_Activator)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        high_length (int): High period. Default: ```13```
        low_length (int): Low period. Default: ```21```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        hold (bool): While ```close``` is between both averages, repeat the
            last value in all columns. If ```False```, follow the average of
            the current side instead. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns

    Note:
        Increasing ```high_length``` and decreasing ```low_length``` is
        better for short trades and vice versa for long trades.
    """
    high_length = int(v_lowerbound(high_length, 1, 13, strict=False))
    low_length = int(v_lowerbound(low_length, 1, 21, strict=False))
    bars = max(high_length, low_length) + 1
    high = v_series(high, bars)
    low = v_series(low, bars)
    close = v_series(close, bars)
    if high is None or low is None or close is None:
        return None

    mamode = v_mamode(mamode, "sma")
    offset = v_offset(offset)
    hold = v_bool(hold, True)

    upper = ma(mamode, high, length=high_length)
    lower = ma(mamode, low, length=low_length)
    if upper is None or lower is None:
        return None
    upper = upper.to_numpy(dtype=float)
    lower = lower.to_numpy(dtype=float)
    price = close.to_numpy()

    signal = zeros(price.size, dtype="int64")
    signal[1:] = where(
        price[1:] > upper[:-1], 1, where(price[1:] < lower[:-1], -1, 0)
    )
    # The bar of the latest signal; bar 0, which has none, before the first.
    latest = maximum.accumulate(where(signal != 0, arange(signal.size), 0))
    side = signal[latest]

    line = where(side == 1, lower, where(side == -1, upper, nan))
    if hold:
        # Between signals both sides repeat the line, so only a bar with a
        # signal has an empty side.
        line = line[latest]
        long = where(signal == -1, nan, line)
        short = where(signal == 1, nan, line)
    else:
        long = where(side == 1, line, nan)
        short = where(side == -1, line, nan)

    params = f"{high_length}_{low_length}"
    name = f"HILO_{params}"
    data = {name: line, f"HILOl_{params}": long, f"HILOs_{params}": short}
    return finish(data, name, "overlap", high.index, offset, kwargs)
