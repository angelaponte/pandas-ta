# -*- coding: utf-8 -*-
from pandas import DataFrame, Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_series
from pandas_ta.utils._arrays import divide, log_ratio



def drawdown(
    close: Series, offset: Int = None, **kwargs: DictLike
) -> DataFrame:
    """Drawdown

    This indicator traces the peak-to-trough decline over a specific period.
    Commonly quoted as the percentage between the peak and the subsequent
    trough.

    Sources:
        * [investopedia](https://www.investopedia.com/terms/d/drawdown.asp)

    Parameters:
        close (pd.Series): ```close``` Series.
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 3 columns
    """
    # Validate
    close = v_series(close)

    if close is None:
        return

    offset = v_offset(offset)

    # Calculate
    max_close = close.cummax()
    dd = max_close - close
    np_close, np_max = close.to_numpy(), max_close.to_numpy()
    dd_pct = Series(1 - divide(np_close, np_max), index=close.index)
    dd_log = Series(-log_ratio(np_close, np_max), index=close.index)

    # Offset
    if offset != 0:
        dd = dd.shift(offset)
        dd_pct = dd_pct.shift(offset)
        dd_log = dd_log.shift(offset)

    # Fill
    if "fillna" in kwargs:
        dd.fillna(kwargs["fillna"], inplace=True)
        dd_pct.fillna(kwargs["fillna"], inplace=True)
        dd_log.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    dd.name = "DD"
    dd_pct.name = f"{dd.name}_PCT"
    dd_log.name = f"{dd.name}_LOG"
    dd.category = dd_pct.category = dd_log.category = "performance"

    data = {dd.name: dd, dd_pct.name: dd_pct, dd_log.name: dd_log}
    df = DataFrame(data, index=close.index)
    df.name = dd.name
    df.category = dd.category

    return df
