# -*- coding: utf-8 -*-
from numpy import sqrt
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.performance import log_return
from pandas_ta.statistics import stdev
from pandas_ta.utils import v_offset, v_pos_default, v_series



def avolume(
    close: Series,
    length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Annualized Volatility

    The annualized population standard deviation of the log returns, as a
    fraction. See also ```hvol```.

    Sources:
        * [tulipindicators](https://tulipindicators.org/volatility)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_pos_default(length, 20)
    close = v_series(close, length + 1)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    returns = log_return(close)
    avolume = stdev(returns, length=length, ddof=0) * sqrt(252)

    # Offset
    if offset != 0:
        avolume = avolume.shift(offset)

    # Fill
    if "fillna" in kwargs:
        avolume.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    avolume.name = f"AVOLUME_{length}"
    avolume.category = "volatility"

    return avolume
