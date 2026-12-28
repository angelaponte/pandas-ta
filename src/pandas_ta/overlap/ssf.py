# -*- coding: utf-8 -*-
from math import cos, exp, sqrt

import numpy as np
from pandas import Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._result import finish

from .ssf3 import all_pole, three_poles


def two_poles(prices, length, pi, sqrt2, average):
    """The two pole filter of an array of prices"""
    decay = pi * sqrt2 / length
    radius = exp(-decay)
    feedback = np.array([2 * radius * cos(decay), -radius * radius])

    drive = prices.copy()
    if average:
        drive[1:] = 0.5 * (prices[1:] + prices[:-1])
    return all_pole((1 - feedback.sum()) * drive, prices, feedback)


@skip_missing
def ssf(
    close: Series, length: Int = None, everget: bool = None,
    pi: IntFloat = None, sqrt2: IntFloat = None,
    offset: Int = None, *, poles: Int = None, average: bool = None,
    **kwargs: DictLike
) -> Series:
    """Ehlers's Super Smoother Filter

    This indicator, by John F. Ehlers's © 2013, is a (Recursive) Digital
    Filter that attempts to reduce lag and remove aliases. This version
    has two poles.

    Sources:
        * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures", 2004,
            chapter 13
        * [traders.com](http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        everget (bool): Only adds an ```e``` to the name of the result, which
            is the same. Default: ```False```
        pi (float): The default is Ehlers's truncated value: ```3.14159```.
            Default: ```3.14159```
        sqrt2 (float): The default is Ehlers's truncated value: ```1.414```.
            Default: ```1.414```
        poles (int): ```2``` or ```3```. The filter with three poles is
            smoother and has more lag, see also ```ssf3```. Default: ```2```
        average (bool): Filter the average of the last two prices, like
            Ehlers, or if ```False``` the last price. It applies to two poles.
            Default: ```True```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * For the exact constants use ```pi=np.pi``` and
            ```sqrt2=np.sqrt(2)```
    """
    length = v_pos_default(length, 20)
    close = v_series(close, length)
    if close is None:
        return None

    everget = v_bool(everget, False)
    pi = v_pos_default(pi, 3.14159)
    sqrt2 = v_pos_default(sqrt2, 1.414)
    poles = 3 if poles == 3 else 2
    average = v_bool(average, True)
    offset = v_offset(offset)

    prices = close.to_numpy()
    smooth = np.full(prices.size, np.nan)
    present = np.flatnonzero(~np.isnan(prices))
    if present.size:
        begin = present[0]
        # A copy, so that numba always gets a contiguous and writable array
        known = prices[begin:].copy()
        if poles == 3:
            smooth[begin:] = three_poles(known, length, pi, sqrt(3))
        else:
            smooth[begin:] = two_poles(known, length, pi, sqrt2, average)

    if poles == 3 or not average:
        name = f"SSF_{length}_{poles}"
    else:
        name = f"SSF{'e' if everget else ''}_{length}"
    return finish(smooth, name, "overlap", close.index, offset, kwargs)
