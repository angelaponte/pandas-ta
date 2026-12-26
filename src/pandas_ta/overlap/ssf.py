# -*- coding: utf-8 -*-
from numpy import concatenate, copy, cos, exp, full, nan, sqrt
from numba import njit
from pandas import Series
from pandas_ta._typing import Array, DictLike, Int, IntFloat
from pandas_ta.utils import v_bool, v_offset, v_pos_default, v_series
from .ssf3 import nb_ssf3



# Ehlers's Super Smoother Filter
# http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html
@njit(cache=True)
def nb_ssf(x, n, pi, sqrt2, average=True):
    m, ratio, result = x.size, sqrt2 / n, copy(x)
    a = exp(-pi * ratio)
    b = 2 * a * cos(pi * ratio)  # Ehlers's 180 is in degrees
    c = a * a - b + 1

    # result[:2] = x[:2]
    for i in range(2, m):
        price = 0.5 * (x[i] + x[i - 1]) if average else x[i]
        result[i] = c * price + b * result[i - 1] - a * a * result[i - 2]

    return result


# John F. Ehlers's Super Smoother Filter by Everget (2 poles), Tradingview
# https://www.tradingview.com/script/VdJy0yBJ-Ehlers-Super-Smoother-Filter/
@njit(cache=True)
def nb_ssf_everget(x, n, pi, sqrt2):
    m, arg, result = x.size, pi * sqrt2 / n, copy(x)
    a = exp(-arg)
    b = 2 * a * cos(arg)

    # result[:2] = x[:2]
    for i in range(2, m):
        result[i] = 0.5 * (a * a - b + 1) * (x[i] + x[i - 1]) \
            + b * result[i - 1] - a * a * result[i - 2]

    return result


def ssf(
    close: Series,
    length: Int = None, everget: bool = None, pi: IntFloat = None,
    sqrt2: IntFloat = None, offset: Int = None, poles: Int = None,
    average: bool = None, **kwargs: DictLike
) -> Series:
    """Ehlers's Super Smoother Filter

    This indicator, by John F. Ehlers's © 2013, is a (Recursive) Digital
    Filter that attempts to reduce lag and remove aliases. This version
    has two poles.

    Sources:
        * [mql5](https://www.mql5.com/en/code/588)
        * [traders.com](http://traders.com/documentation/feedbk_docs/2014/01/traderstips.html)
        * [tradingview](https://www.tradingview.com/script/VdJy0yBJ-Ehlers-Super-Smoother-Filter/)

    Parameters:
        close (pd.Series): ```close``` Series
        length (int): The period. Default: ```20```
        everget (bool): Everget's implementation of ssf. The same as the
            default when ```pi``` and ```sqrt2``` are the same.
            Default: ```False```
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
        * Everget's calculation on TradingView:
            ```pi=np.pi```, ```sqrt2=np.sqrt(2)```

    Danger:
        Possible Data Leak
    """
    # Validate
    length = v_pos_default(length, 20)
    close = v_series(close, length)

    if close is None:
        return

    pi = v_pos_default(pi, 3.14159)
    sqrt2 = v_pos_default(sqrt2, 1.414)
    everget = v_bool(everget, False)
    average = v_bool(average, True)
    if poles != 3:
        poles = 2
    offset = v_offset(offset)

    # Calculate
    # Starts at the first valid value
    first = int(close.notna().to_numpy().argmax())
    np_close = close.to_numpy()[first:]
    if poles == 3:
        ssf = nb_ssf3(np_close, length, pi, sqrt(3))
    elif everget and average:
        ssf = nb_ssf_everget(np_close, length, pi, sqrt2)
    else:
        ssf = nb_ssf(np_close, length, pi, sqrt2, average)
    ssf = Series(concatenate((full(first, nan), ssf)), index=close.index)

    # Offset
    if offset != 0:
        ssf = ssf.shift(offset)

    # Fill
    if "fillna" in kwargs:
        ssf.fillna(kwargs["fillna"], inplace=True)

    # Name and Category
    ssf.name = f"SSF{'e' if everget else ''}_{length}"
    if poles == 3 or not average:
        ssf.name = f"SSF_{length}_{poles}"
    ssf.category = "overlap"

    return ssf
