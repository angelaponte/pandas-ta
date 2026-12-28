# -*- coding: utf-8 -*-
import numpy as np
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_lowerbound, v_mamode, v_pos_default, v_series
from pandas_ta.utils._result import finish


def ssl_channel(
    high: Series, low: Series, close: Series,
    length: Int = None, mamode: str = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """SSL Channel

    This indicator follows the trend with a moving average of the highs and
    one of the lows. A close above the earlier average of the highs starts an
    uptrend, and a close below the earlier average of the lows starts a
    downtrend. Between the two averages, the trend stays as it was.

    Sources:
        * Robert Krausz, "The New Gann Swing Chartist", Stocks &
          Commodities V16:2 (1998)
        * [sierrachart](https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=447&Name=Gann_HiLo_Activator)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        mamode (str): The type of moving average. Default: ```"sma"```
        drift (int): Bars that the averages are delayed when the close is
            compared with them. ```0``` compares with the averages of the
            same bar. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns. ```SSLu``` is the average of the highs in
            an uptrend and of the lows in a downtrend, ```SSLd``` is the
            other average, and ```SSLt``` is the trend, 1 or -1. They are
            NaN before the first trend.
    """
    # Validate
    length = v_pos_default(length, 10)
    drift = v_lowerbound(drift, 0, 1, strict=False)
    mamode = v_mamode(mamode, "sma")
    minimum = length + drift
    high = v_series(high, minimum)
    low = v_series(low, minimum)
    close = v_series(close, minimum)

    if high is None or low is None or close is None:
        return

    # Calculate
    high_ma = ma(mamode, high, length=length)
    low_ma = ma(mamode, low, length=length)

    if high_ma is None or low_ma is None:
        return

    price = close.to_numpy()
    ceiling = high_ma.shift(drift).to_numpy()
    floor = low_ma.shift(drift).to_numpy()

    # A bar gives a signal only if both averages exist. A comparison with a
    # missing close is False, so that such a bar has no signal either.
    usable = ~(np.isnan(ceiling) | np.isnan(floor))
    signal = np.select(
        [usable & (price > ceiling), usable & (price < floor)],
        [1.0, -1.0], default=np.nan
    )

    # A bar without a signal keeps the trend of the last bar that had one
    trend = Series(signal, index=close.index).ffill().to_numpy()

    # The two lines are the same averages, exchanged when the trend turns
    directions = [trend == 1, trend == -1]
    averages = [high_ma.to_numpy(), low_ma.to_numpy()]
    up = np.select(directions, averages, default=np.nan)
    down = np.select(directions, averages[::-1], default=np.nan)

    # Name and Category
    columns = {
        f"SSLu_{length}": up,
        f"SSLd_{length}": down,
        f"SSLt_{length}": trend
    }
    return finish(
        columns, f"SSL_{length}", "trend", close.index, offset, kwargs
    )
