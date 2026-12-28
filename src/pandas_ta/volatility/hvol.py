# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.performance import log_return
from pandas_ta.statistics import stdev
from pandas_ta.utils import v_lowerbound, v_offset, v_pos_default, v_series



def hvol(
    close: Series,
    length: Int = None, annualization: IntFloat = None, offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Historical Volatility

    The annualized sample standard deviation of the log returns, as a percentage.

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        annualization (float): Bars per year. Default: ```252```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    close = v_series(close, length + 1)

    if close is None:
        return

    annualization = v_pos_default(annualization, 252)
    offset = v_offset(offset)

    # Calculate
    returns = log_return(close)
    hvol = 100 * stdev(returns, length=length) * sqrt(annualization)

    # Offset
    if offset != 0:
        hvol = hvol.shift(offset)

    # Fill
    if "fillna" in kwargs:
        hvol.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    hvol.name = f"HVOL_{length}" if annualization == 252 else f"HVOL_{length}_{annualization}"
    hvol.category = "volatility"

    return hvol
