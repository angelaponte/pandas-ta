# -*- coding: utf-8 -*-
from math import cos, exp

import numpy as np
from numba import njit
from pandas import Series

from pandas_ta._typing import DictLike, Int, IntFloat
from pandas_ta.utils import v_offset, v_pos_default, v_series
from pandas_ta.utils._inputs import skip_missing
from pandas_ta.utils._result import finish


@njit(cache=True)
def all_pole(drive, seed, feedback):
    """Recursive filter without zeros: the output is ```drive``` plus the
    previous outputs weighted with ```feedback``` (the most recent first). The
    outputs that lack a complete history are copied from ```seed```."""
    order = feedback.size
    out = seed.copy()
    for t in range(order, out.size):
        total = drive[t]
        for lag in range(order):
            total += feedback[lag] * out[t - 1 - lag]
        out[t] = total
    return out


def three_poles(prices, length, pi, sqrt3):
    """The three pole filter of an array of prices"""
    radius = exp(-pi / length)
    pair = 2 * radius * cos(pi * sqrt3 / length)
    real = radius * radius

    # (1 - real z)(1 - pair z + real z^2), solved for the current output
    feedback = np.array([pair + real, -real * (1 + pair), real * real])
    gain = (1 - real) * (1 - pair + real)
    return all_pole(gain * prices, prices, feedback)


@skip_missing
def ssf3(
    close: Series, length: Int = None,
    pi: IntFloat = None, sqrt3: IntFloat = None,
    offset: Int = None, **kwargs: DictLike
) -> Series:
    """Ehlers's 3 Pole Super Smoother Filter

    This indicator, by John F. Ehlers's © 2013, is a (Recursive) Digital
    Filter that attempts to reduce lag and remove aliases. This version
    has three poles.

    Sources:
        * John F. Ehlers, "Cybernetic Analysis for Stocks and Futures", 2004,
            chapter 13

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        pi (float): The value of ```PI```. The default is Ehler's truncated
            value: ```3.14159```. Default: ```3.14159```
        sqrt3 (float): The value of ```sqrt(3)``` to use. The default is
            Ehler's truncated value: ```1.732```. Default: ```1.732```
        offset (int): Post shift. Default: ```0```

    Other Parameters:
        fillna (value): ```pd.DataFrame.fillna(value)```

    Returns:
        (pd.Series): 1 column

    Note:
        * For the exact constants use ```pi=np.pi``` and
            ```sqrt3=np.sqrt(3)```
    """
    length = v_pos_default(length, 20)
    close = v_series(close, length)
    if close is None:
        return None

    pi = v_pos_default(pi, 3.14159)
    sqrt3 = v_pos_default(sqrt3, 1.732)
    offset = v_offset(offset)

    smooth = three_poles(close.to_numpy(), length, pi, sqrt3)
    return finish(
        smooth, f"SSF3_{length}", "overlap", close.index, offset, kwargs
    )
