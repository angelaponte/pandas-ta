# -*- coding: utf-8 -*-
from numba import njit
from numpy import full, nan
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.overlap import hl2
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.volatility import atr
from pandas_ta.utils._windows import v_sizes


@njit(cache=True)
def nb_supertrend(close, lower, upper):
    """The bands ```lower``` and ```upper``` are modified"""
    m = close.size
    direction, trend = full(m, 1.0), full(m, nan)
    long, short = full(m, nan), full(m, nan)
    for i in range(1, m):
        if close[i] > upper[i - 1]:
            direction[i] = 1
        elif close[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
            if direction[i] > 0 and lower[i] < lower[i - 1]:
                lower[i] = lower[i - 1]
            if direction[i] < 0 and upper[i] > upper[i - 1]:
                upper[i] = upper[i - 1]

        if direction[i] > 0:
            trend[i] = long[i] = lower[i]
        else:
            trend[i] = short[i] = upper[i]
    return trend, direction, long, short


@skip_missing
def supertrend(
    high: Series, low: Series, close: Series,
    length: Int = None, atr_length: Int = None,
    multiplier: IntFloat = None,
    atr_mamode : str = None,
    offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Supertrend

    This indicator attempts to identify trend direction as well as support and
    resistance levels.

    Sources:
        * [freebsensetips](http://www.freebsensetips.com/blog/detail/7/What-is-supertrend-indicator-its-calculation)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```7```
        atr_length (int): ATR period. Default: ```length```
        multiplier (float): Coefficient for upper and lower band distance to
            midrange. Default: ```3.0```
        atr_mamode (str): MA type to be used for ATR calculation.
            See ```help(ta.ma)```. Default: ```"rma"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 4 columns
    """
    # Validate
    length = v_pos_default(length, 7)
    atr_length = v_pos_default(atr_length, length)
    high = v_series(high, length + 1)
    low = v_series(low, length + 1)
    close = v_series(close, length + 1)

    if high is None or low is None or close is None:
        return

    multiplier = v_pos_default(multiplier, 3.0)
    atr_mamode = v_mamode(atr_mamode, "rma")
    offset = v_offset(offset)

    # Calculate
    hl2_ = hl2(high, low)
    atr_ = atr(high, low, close, atr_length, mamode=atr_mamode)
    if atr_ is None:
        return  # Not enough data
    matr = multiplier * atr_
    np_close = close.to_numpy()
    lower = (hl2_ - matr).to_numpy(copy=True)
    upper = (hl2_ + matr).to_numpy(copy=True)
    v_sizes(np_close, lower, upper)
    trend, dir_, long, short = nb_supertrend(np_close, lower, upper)
    dir_[:length] = nan

    _props = f"_{length}_{multiplier}"
    data = {
        f"SUPERT{_props}": trend,
        f"SUPERTd{_props}": dir_,
        f"SUPERTl{_props}": long,
        f"SUPERTs{_props}": short
    }
    df = DataFrame(data, index=close.index)

    df.name = f"SUPERT{_props}"
    df.category = "overlap"

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    return df
