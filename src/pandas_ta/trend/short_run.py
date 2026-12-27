# -*- coding: utf-8 -*-
from pandas import Series

from pandas_ta._typing import DictLike, Int
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._result import finish

from .decreasing import decreasing
from .increasing import increasing


def short_run(
    fast: Series,
    slow: Series,
    length: Int = None,
    offset: Int = None,
    **kwargs: DictLike
) -> Series:
    """Short Run

    This indicator, by Kevin Johnson, attempts to identify short runs.

    Sources:
        * Kevin Johnson

    Parameters:
        fast (pd.Series): ```fast``` Series.
        slow (pd.Series): ```slow``` Series.
        length (int): The ```decreasing``` and ```increasing``` period.
            Default: ```2```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    length = v_pos_default(length, 2)
    fast = v_series(fast, length)
    slow = v_series(slow, length)
    if fast is None or slow is None:
        return None

    fast_down = decreasing(fast, length)
    slow_down = decreasing(slow, length)
    slow_up = increasing(slow, length)
    if fast_down is None or slow_down is None or slow_up is None:
        return None

    # Up and down exclude each other, so their sum marks "the slow line moved"
    slow_moved = (slow_down + slow_up) > 0
    run = ((fast_down > 0) & slow_moved).astype("int64")

    return finish(
        run, f"SR_{length}", "trend", fast.index, v_offset(offset), kwargs
    )
