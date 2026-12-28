# -*- coding: utf-8 -*-
from numpy import isnan
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import has_talib
from .true_range import true_range



def atr(
    high: Series, low: Series, close: Series, length: Int = None,
    mamode: str = None, talib: bool = None,
    prenan: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Average True Range

    This indicator attempts to quantify volatility with a focus on gaps or
    limit moves.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Average_True_Range_(ATR))

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        prenan (bool): Start with the first bar that has a close before it.
            If ```False```, the first True Range is ```high - low```, like
            TradingView. Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        percent (bool): Return as percent. Default: ```False```
        presma (bool): Start with the average of the first ```length``` True
            Ranges, for ```"rma"``` and ```"ema"```. Default: ```True```
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 14)
    _length = length + 1
    high = v_series(high, _length)
    low = v_series(low, _length)
    close = v_series(close, _length)

    if high is None or low is None or close is None:
        return

    mamode = v_mamode(mamode, "rma")
    mode_tal = v_talib(talib)
    prenan = v_bool(prenan, True)
    presma = v_bool(kwargs.pop("presma", None), True)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, high, low, close) and mamode == "rma" and drift == 1 \
        and prenan and presma:
        from talib import ATR
        atr = ATR(high, low, close, length)
    else:
        tr = true_range(
            high=high, low=low, close=close,
            talib=mode_tal, prenan=prenan, drift=drift
        )
        if tr is None:
            return  # Not enough data
        atr = ma(mamode, tr, length=length, talib=mode_tal, presma=presma)

    if atr is None or all(isnan(atr)):
        return  # Emergency Break

    percent = kwargs.pop("percent", False)
    if percent:
        atr *= 100 / close

    # Offset
    if offset != 0:
        atr = atr.shift(offset)

    # Fill
    if "fillna" in kwargs:
        atr.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    atr.name = f"ATR{mamode[0]}{'p' if percent else ''}_{length}"
    atr.category = "volatility"

    return atr
