# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.cycle._ehlers import filtered, nb_high_pass, smoother
from pandas_ta.utils import v_lowerbound, v_series
from pandas_ta.utils._result import finish



def usf(
    close: Series, length: Int = None, offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ultimate Smoother

    This moving average, by John Ehlers, is the price without its fast part,
    which a high pass filter selects. It has almost no lag, and is less smooth
    than ```ssf``` with the same period.

    Sources:
        * John F Ehlers, "The Ultimate Smoother", Technical Analysis of
            Stocks & Commodities, April 2024
        * [TA Lib](https://ta-lib.org/functions/usf)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): Shorter cycles are removed. Default: ```20```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    length = v_lowerbound(length, 1, 20)
    start = max(length - 1, 3)
    close = v_series(close, start + 1)

    if close is None:
        return

    # Calculate
    c2, c3 = smoother(length)
    c1 = (1 + c2 - c3) / 4
    result = filtered(
        close, lambda x: x - nb_high_pass(x, c1, c2, c3, 3), start
    )

    # Offset, Fill, Name and Category
    return finish(result, f"USF_{length}", "overlap", close.index, offset, kwargs)
