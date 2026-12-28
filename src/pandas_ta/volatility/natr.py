# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import (
    v_bool,
    v_drift,
    v_mamode,
    v_offset,
    v_pos_default,
    v_scalar,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import has_talib
from pandas_ta.volatility import atr



def natr(
    high: Series, low: Series, close: Series,
    length: Int = None, scalar: IntFloat = None, mamode: str = None,
    talib: bool = None, prenan: bool = None, drift: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Normalized Average True Range

    This indicator applies a normalizer to Average True Range.

    Sources:
        * [tradingtechnologies](https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/normalized-average-true-range-natr/)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```14```
        scalar (float): Scalar. Default: ```100```
        mamode (str): See ```help(ta.ma)```. Default: ```"rma"```
        talib (bool): If installed, use TA Lib. Default: ```True```
        prenan (bool): Start with the first bar that has a close before it.
            If ```False```, the first True Range is ```high - low```.
            Default: ```True```
        drift (int): Difference amount. Default: ```1```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        presma (bool): See ```atr```. Default: ```True```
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

    scalar = v_scalar(scalar, 100)
    mamode = v_mamode(mamode, "rma")
    mode_tal = v_talib(talib)
    prenan = v_bool(prenan, True)
    drift = v_drift(drift)
    offset = v_offset(offset)

    # Calculate
    if has_talib(mode_tal, high, low, close, period=length) \
        and mamode == "rma" and drift == 1 and prenan \
        and v_bool(kwargs.get("presma"), True):
        from talib import NATR
        natr = 0.01 * scalar * NATR(high, low, close, length)
        natr = natr.where(close != 0)  # It is 0 there, as without any range
    else:
        # offset and fillna are applied below, not in atr, and it is a
        # percentage anyway
        atr_kwargs = {
            k: v for k, v in kwargs.items() if k not in ["fillna", "percent"]
        }
        atr_ = atr(
            high=high, low=low, close=close, length=length,
            mamode=mamode, drift=drift, talib=mode_tal,
            prenan=prenan, **atr_kwargs
        )
        if atr_ is None:
            return  # Not enough data
        natr = scalar * atr_ / close.where(close != 0)

    # Offset
    if offset != 0:
        natr = natr.shift(offset)

    # Fill
    if "fillna" in kwargs:
        natr.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    natr.name = f"NATR_{length}"
    natr.category = "volatility"

    return natr
