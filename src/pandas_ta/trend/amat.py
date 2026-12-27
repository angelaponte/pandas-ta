# -*- coding: utf-8 -*-
from pandas import DataFrame, Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.ma import ma
from pandas_ta.utils import v_mamode, v_offset, v_pos_default, v_series
from pandas_ta.utils._result import finish

from .long_run import long_run
from .short_run import short_run


def amat(
    close: Series,
    fast: Int = None,
    slow: Int = None,
    lookback: Int = None,
    mamode: str = None,
    offset: Int = None,
    **kwargs: DictLike
) -> DataFrame:
    """Archer Moving Averages Trends

    This indicator, by Kevin Johnson, attempts to identify both long run
    and short run trends.

    Sources:
        * Kevin Johnson

    Parameters:
        close (pd.Series): ```close``` Series
        fast (int): Fast MA period. Default: ```8```
        slow (int): Slow MA period. Default: ```21```
        lookback (int): Lookback period for ```long_run``` and ```short_run```.
            Default: ```2```
        mamode (str): See ```help(ta.ma)```. Default: ```"ema"```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.DataFrame): 2 columns

    Note:
        Both the long run and short run values are integers, where ```1```
        is a trend and ```0``` is not a trend.
    """
    fast = v_pos_default(fast, 8)
    slow = v_pos_default(slow, 21)
    lookback = v_pos_default(lookback, 2)
    mamode = v_mamode(mamode, "ema")
    close = v_series(close, max(fast, slow, lookback))
    if close is None:
        return None

    ma_options = {
        key: value for key, value in kwargs.items()
        if key not in ("fillna", "length")
    }
    averages = [
        ma(mamode, close, length=period, **ma_options)
        for period in (fast, slow)
    ]
    if any(average is None for average in averages):
        return None

    longs = long_run(*averages, length=lookback)
    shorts = short_run(*averages, length=lookback)
    if longs is None or shorts is None:
        return None

    label = f"AMAT{mamode[0]}"
    periods = f"_{fast}_{slow}_{lookback}"
    columns = {
        f"{label}_LR{periods}": longs,
        f"{label}_SR{periods}": shorts,
    }
    return finish(
        columns, f"{label}{periods}", "trend", close.index,
        v_offset(offset), kwargs
    )
