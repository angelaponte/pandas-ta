# -*- coding: utf-8 -*-
from numpy import arange, array, polyfit, std
from pandas import DataFrame, Series
from pandas.api.types import is_numeric_dtype
from pandas_ta._typing import DictLike, Int, List
from pandas_ta.utils import v_bool, v_list, v_lowerbound, v_offset, v_series
from pandas_ta.utils._arrays import deviation, divide, sma
from pandas_ta.utils._windows import nb_rolling_products



def tos_stdevall(
    close: Series, length: Int = None,
    stds: List = None, ddof: Int = None,
    offset: Int = None, *, lookahead: bool = None, **kwargs: DictLike
) -> DataFrame:
    """TD Ameritrade's Think or Swim Standard Deviation All

    A linear regression channel of all the bars or of the last ```n```
    (length) bars, with lines at some standard deviations.

    By default, each bar has the end of the channel of the bars until then,
    which is what the platform showed on that day. The last bar is the same
    with ```lookahead=True```, which returns the lines of the last channel.

    Sources:
        * [thinkorswim](https://tlc.thinkorswim.com/center/reference/thinkScript/Functions/Statistical/StDevAll)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Bars since the current bar. Default: ```None```, all
        stds (list): List of standard deviations in increasing order from the
            central Linear Regression line. Default: ```[1,2,3]```
        ddof (int): Delta Degrees of Freedom. Default: ```1```
        offset (int): Post shift. Default: ```0```
        lookahead (bool): Return the channel of the last bar, a straight line
            for all of it's bars. Default: ```False```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 7+ columns

    Note:
        * TA Lib does not have a ```ddof``` parameter.
        * The divisor used in calculations is: ```N - ddof```, where ```N```
            is the number of elements.

    Danger: Possible Data Leak
        With ```lookahead=True``` every value depends on all the bars. It is
        useful for charts. Do not use it in a backtest.
    """
    # Validate
    lookahead = v_bool(lookahead, False)
    close = v_series(close, 2)
    if close is None:
        return

    _props = f"TOS_STDEVALL"
    min_periods = 2 if length is None else None  # Or else: length
    if length is None:
        length = close.size
    else:
        length = v_lowerbound(length, 2, 30)
        close = v_series(close, length)
        if close is None:
            return
        if lookahead:
            close = close.iloc[-length:]
        _props = f"{_props}_{length}"

    stds = v_list(stds, [1, 2, 3])
    if min(stds) <= 0:
        return

    if not all(i < j for i, j in zip(stds, stds[1:])):
        stds = stds[::-1]

    ddof = v_lowerbound(ddof, 0, 1, strict=False)
    ddof = int(ddof) if ddof < length else 1
    offset = v_offset(offset)

    # Calculate
    src_index = close.index
    X = src_index.to_numpy(dtype=float) if is_numeric_dtype(src_index) \
        else arange(close.size, dtype=float)
    if lookahead:
        close = array(close)
        m, b = polyfit(X, close, 1)
        lr = Series(m * X + b, index=src_index)
        stdev = std(close, ddof=ddof)
    else:
        # The regression line at the last bar of each window
        X = Series(X, index=src_index).where(close.notna())
        X -= X.min()
        if min_periods is None:
            x, y = X.to_numpy(), close.to_numpy()
            m = divide(
                nb_rolling_products(x, y, length),
                nb_rolling_products(x, x, length)
            )
            lr = sma(y, length) + m * (x - sma(x, length))
            stdev = deviation(y, length, ddof)
        else:  # All of the values until each bar
            x = X.rolling(length, min_periods=min_periods)
            y = close.rolling(length, min_periods=min_periods)
            m = x.cov(close) / x.var()
            lr = y.mean() + m * (X - x.mean())
            stdev = y.std(ddof=ddof)

    # Name and Category
    df = DataFrame({f"{_props}_LR": lr}, index=src_index)
    for i in stds:
        df[f"{_props}_L_{i}"] = lr - i * stdev
        df[f"{_props}_U_{i}"] = lr + i * stdev
        df[f"{_props}_L_{i}"].name = df[f"{_props}_U_{i}"].name = f"{_props}"
        df[f"{_props}_L_{i}"].category = df[f"{_props}_U_{i}"].category = "statistics"

    # Offset
    if offset != 0:
        df = df.shift(offset)

    # Fill
    if "fillna" in kwargs:
        df.fillna(kwargs["fillna"], inplace=True)

    df.name = f"{_props}"
    df.category = "statistics"

    return df
