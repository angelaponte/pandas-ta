# -*- coding: utf-8 -*-
from pandas import Series
from pandas_ta._typing import DictLike, Int
from pandas_ta.momentum.ao import ao
from pandas_ta.overlap import sma
from pandas_ta.utils import v_offset, v_pos_default, v_series



def ac(
    high: Series, low: Series,
    fast: Int = None, slow: Int = None, signal: Int = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Accelerator Oscillator

    Bill Williams's indicator of the acceleration of the driving force: the
    Awesome Oscillator less its own moving average.

    Sources:
        * Bill Williams's "New Trading Dimensions" Book
        * [TA Lib](https://ta-lib.org)

    Parameters:
        high (pd.Series): ```high``` Series
        low (pd.Series): ```low``` Series
        fast (int): Fast period of ```ao```. Default: ```5```
        slow (int): Slow period of ```ao```. Default: ```34```
        signal (int): Period of the average. Default: ```5```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column
    """
    # Validate
    fast = v_pos_default(fast, 5)
    slow = v_pos_default(slow, 34)
    if slow < fast:
        fast, slow = slow, fast
    signal = v_pos_default(signal, 5)
    _length = slow + signal - 1
    high = v_series(high, _length)
    low = v_series(low, _length)

    if high is None or low is None:
        return

    offset = v_offset(offset)

    # Calculate
    ao_ = ao(high, low, fast, slow)
    ac = ao_ - sma(ao_, signal)

    # Offset
    if offset != 0:
        ac = ac.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ac.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    ac.name = f"AC_{fast}_{slow}_{signal}"
    ac.category = "momentum"

    return ac
