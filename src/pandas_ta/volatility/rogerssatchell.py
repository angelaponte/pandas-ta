# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._arrays import log_ratio
from pandas_ta.utils._windows import rolling_sum



def rogerssatchell(
    open_: Series, high: Series, low: Series, close: Series,
    length: Int = None, annualization: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Rogers-Satchell Volatility

    The annualized volatility estimated from the _ohlc_ prices of each bar. It is
    correct also when the price has a trend.

    Sources:
        * L. C. G. Rogers and S. E. Satchell, "Estimating Variance from High, Low and Closing Prices", 1991
        * [TA Lib](https://ta-lib.org)

    Parameters:
        open_ (pd.Series): ```open``` Series
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```10```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 10)
    open_ = v_series(open_, length)
    high = v_series(high, length)
    low = v_series(low, length)
    close = v_series(close, length)

    if open_ is None or high is None or low is None or close is None:
        return

    annualization = v_pos_default(annualization, 252)
    offset = v_offset(offset)

    # Calculate
    o, h, l, c = [x.to_numpy() for x in (open_, high, low, close)]
    variance = log_ratio(h, c) * log_ratio(h, o) \
        + log_ratio(l, c) * log_ratio(l, o)
    variance = Series(variance, index=close.index)
    average = (rolling_sum(variance, length) / length).clip(lower=0)
    rs = sqrt(annualization * average)

    # Offset
    if offset != 0:
        rs = rs.shift(offset)

    # Fill
    if "fillna" in kwargs:
        rs.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    rs.name = f"RS_{length}" if annualization == 252 else f"RS_{length}_{annualization}"
    rs.category = "volatility"

    return rs
