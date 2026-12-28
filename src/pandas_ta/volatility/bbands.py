# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.ma import ma
from pandas_ta.statistics import stdev
from pandas_ta.utils import (
    has_tal_ma,
    tal_ma,
    v_lowerbound,
    v_mamode,
    v_offset,
    v_pos_default,
    v_series,
    v_talib
)
from pandas_ta.utils._inputs import has_talib



def bbands(
    close: Series, length: Int = None,
    lower_std: IntFloat = None, upper_std: IntFloat = None,
    ddof: Int = None, mamode: str = None, talib: bool = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Bollinger Bands

    This indicator, by John Bollinger, attempts to quantify volatility by
    creating lower and upper bands centered around a moving average.

    Sources:
        * [tradingview](https://www.tradingview.com/wiki/Bollinger_Bands_(BB))

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```5```
        lower_std (float): Lower standard deviation. Default: ```2.0```
        upper_std (float): Upper standard deviation. Default: ```2.0```
        ddof (int): Degrees of Freedom to use. Default: ```0```
        mamode (str): See ```help(ta.ma)```. Default: ```"sma"```
        talib (bool): If installed, use TA Lib for the moving average.
            Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 5 columns: lower, middle and upper band, their distance
            in percent of the middle, and the position of ```close``` from
            ```0``` at the lower to ```1``` at the upper band. The position is
            in the middle if all prices are equal

    Note:
        * TA Lib always uses ```ddof=0```.
        * The divisor used in calculations is: ```N - ddof```, where ```N```
          is the number of elements.
    """
    # Validate
    length = v_pos_default(length, 5)
    close = v_series(close, length)

    if close is None:
        return

    lower_std = v_pos_default(lower_std, 2.0)
    upper_std = v_pos_default(upper_std, 2.0)
    ddof = v_lowerbound(ddof, 0, 0, strict=False)
    ddof = int(ddof) if ddof < length else 0
    mamode = v_mamode(mamode, "sma")
    mode_tal = v_talib(talib)
    offset = v_offset(offset)

    # fillna is only applied to the final result
    _kwargs = {k: v for k, v in kwargs.items() if k not in ["fillna", "length"]}

    # Calculate
    if has_talib(mode_tal, close) and length > 1 and has_tal_ma(mamode):
        from talib import MA
        mid = MA(close, length, tal_ma(mamode))
    else:
        mid = ma(mamode, close, length=length, talib=mode_tal, **_kwargs)
        if mid is None:
            return  # Not enough data

    std_dev = stdev(close=close, length=length, ddof=ddof)
    lower = mid - lower_std * std_dev
    upper = mid + upper_std * std_dev

    ulr = (lower_std + upper_std) * std_dev
    ulr = ulr.where(mid.notna())
    bandwidth = 100 * ulr / mid
    percent = ((close - lower) / ulr).mask(
        ulr == 0, lower_std / (lower_std + upper_std)
    )

    # Offset
    if offset != 0:
        lower = lower.shift(offset)
        mid = mid.shift(offset)
        upper = upper.shift(offset)
        bandwidth = bandwidth.shift(offset)
        percent = percent.shift(offset)

    # Fill
    if "fillna" in kwargs:
        lower.fillna(kwargs["fillna"], inplace=True)
        mid.fillna(kwargs["fillna"], inplace=True)
        upper.fillna(kwargs["fillna"], inplace=True)
        bandwidth.fillna(kwargs["fillna"], inplace=True)
        percent.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    _props = f"_{length}_{lower_std}_{upper_std}"
    lower.name = f"BBL{_props}"
    mid.name = f"BBM{_props}"
    upper.name = f"BBU{_props}"
    bandwidth.name = f"BBB{_props}"
    percent.name = f"BBP{_props}"
    upper.category = lower.category = "volatility"
    mid.category = bandwidth.category = upper.category

    data = {
        lower.name: lower,
        mid.name: mid,
        upper.name: upper,
        bandwidth.name: bandwidth,
        percent.name: percent
    }
    df = DataFrame(data, index=close.index)
    df.name = f"BBANDS{_props}"
    df.category = mid.category

    return df
