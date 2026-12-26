# -*- coding: utf-8 -*-
from numpy import exp, tanh
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.overlap import ema
from pandas_ta.utils import v_offset, v_pos_default, v_series, v_talib



def pso(
    high: Series, low: Series, close: Series,
    length: Int = None, smooth: Int = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Premier Stochastic Oscillator

    Lee Leibfarth's stochastic with two exponential averages, normalized with a
    sigmoid function to the range ```[-1, 1]```.

    Sources:
        * Lee Leibfarth, "The Premier Stochastic Oscillator", Technical Analysis of Stocks & Commodities, August 2008
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The stochastic period. Default: ```8```
        smooth (int): Period of both averages. Default: ```5```
        talib (bool): If installed, use TA Lib. Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 8)
    smooth = v_pos_default(smooth, 5)
    _length = length + 2 * (smooth - 1)
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # Calculate
    lowest = low.rolling(length).min()
    hl_range = high.rolling(length).max() - lowest
    k = (100 * (close - lowest) / hl_range.where(hl_range != 0))
    k = k.mask(hl_range == 0, 50.0)

    normalized = 0.1 * (k - 50)
    smoothed = ema(normalized, length=smooth, talib=mode_tal)
    smoothed = ema(smoothed, length=smooth, talib=mode_tal)
    # The same as (exp(x) - 1) / (exp(x) + 1)
    pso = tanh(0.5 * smoothed)

    # Offset
    if offset != 0:
        pso = pso.shift(offset)

    # Fill
    if "fillna" in kwargs:
        pso.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    pso.name = f"PSO_{length}_{smooth}"
    pso.category = "momentum"

    return pso
